import argparse
import contextlib
import json
import logging
import math
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

EDGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EDGE_ROOT.parent
for candidate in (str(EDGE_ROOT), str(PROJECT_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

DEFAULT_GROUND_TRUTH = EDGE_ROOT / "data" / "real_videos" / "ground_truth.json"
DEFAULT_OUTPUT = EDGE_ROOT / "reports" / "real_eval.json"

BEHAVIOR_TYPES = ("drowsiness", "yawning", "head_turned", "phone_usage", "smoking", "hands_off_wheel", "drinking")
ALL_TYPES = BEHAVIOR_TYPES + ("no_face",)
TYPE_LABELS = {
    "drowsiness": "Buồn ngủ",
    "yawning": "Ngáp",
    "head_turned": "Quay mặt",
    "phone_usage": "Điện thoại",
    "smoking": "Hút thuốc",
    "hands_off_wheel": "Rời tay vô lăng",
    "drinking": "Ăn uống",
    "no_face": "Không thấy mặt",
}
SPLIT_ORDER = ("val", "dev", "test")

RECALL_BEFORE_SECONDS = 1.0
RECALL_AFTER_SECONDS = 3.0
OUTSIDE_FALSE_MIN_SECONDS = 2.0
EVENT_INSIDE_MIN_FRACTION = 0.5
MIN_NO_FACE_SECONDS = 1.0
TELEMETRY_MATCH_SLACK_SECONDS = 0.05
LEFTOVER_CHAIN_GAP_SECONDS = 10.0
WILSON_Z = 1.96
EPSILON = 1e-6

RULES_TEXT = {
    "phat_hien": f"Đoạn nhãn loại X (không đánh dấu ignore) được PHÁT HIỆN nếu có cảnh báo tại chỗ (một lần mức tăng) loại X tại thời điểm t ∈ [start − {RECALL_BEFORE_SECONDS:g} ; end + {RECALL_AFTER_SECONDS:g}] giây (cửa sổ recall).",
    "do_tre": "Độ trễ = thời điểm cảnh báo đầu tiên trong cửa sổ trên − start (có thể âm tới −1 giây).",
    "dot_canh_bao": "Các lần mức tăng M1→M2→M3 của cùng một đợt được gộp thành một ĐỢT CẢNH BÁO: khoảng liên tục loại X nằm trong telemetry active_alerts; lần mức tăng không thuộc khoảng nào được nối chuỗi khi mức tăng dần và cách nhau ≤ 10 giây.",
    "dot_dung": "Đợt loại X là ĐÚNG nếu ít nhất một lần mức tăng của đợt nằm trong cửa sổ recall của một đoạn nhãn loại X (nên đợt đúng luôn làm đoạn đó được phát hiện). Nếu các lần mức tăng chỉ rơi vào cửa sổ của đoạn ignore thì đợt được bỏ qua (không đúng, không giả). Còn lại là đợt GIẢ.",
    "phan_ngoai_nhan": f"Với đợt đúng hoặc bỏ qua, mỗi khoảng liên tục của đợt nằm ngoài mọi cửa sổ recall loại X (kể cả ignore) dài ≥ {OUTSIDE_FALSE_MIN_SECONDS:g} giây được đếm thêm là một cảnh báo giả (mức = mức đang bật ở cuối khoảng).",
    "precision": "Precision = đợt đúng / (đợt đúng + đợt giả + phần ngoài nhãn bị đếm giả). Giả/phút = (đợt giả + phần ngoài nhãn bị đếm giả) / tổng thời lượng video (phút). Giây giả/phút = tổng thời gian cảnh báo đang bật nằm ngoài cửa sổ recall cùng loại / số phút video. Khoảng tin cậy 95% của recall và precision theo Wilson.",
    "no_face": f"Nhãn no_face = các khoảng ngoài face_visible dài ≥ {MIN_NO_FACE_SECONDS:g} giây; chấm riêng, không cộng vào tổng hành vi.",
    "su_kien": f"Sự kiện gửi trung tâm được ghi (loại, mức, started_at mô phỏng, duration) và đánh dấu đúng nếu ≥ {EVENT_INSIDE_MIN_FRACTION * 100:g}% khoảng [started_at ; started_at + duration] nằm trong cửa sổ recall của đoạn nhãn cùng loại (sự kiện thời lượng 0 thì thời điểm phải nằm trong cửa sổ); nằm trong cửa sổ đoạn ignore thì bỏ qua.",
    "tap_con": "test_group_disjoint: clip test có nhóm người không xuất hiện ở val/dev. driver_only: clip có subject = driver (mặc định).",
}


def vn(value, digits=2):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def vn_percent(value):
    if value is None:
        return "—"
    return f"{value * 100:.1f}%".replace(".", ",")


def field_of(item, name, default=None):
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def wilson_interval(successes, total, z=WILSON_Z):
    if not total:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)) / denominator
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def merge_intervals(intervals):
    ordered = sorted((float(start), float(end)) for start, end in intervals if float(end) > float(start))
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + EPSILON:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def subtract_intervals(start, end, covers):
    parts = []
    cursor = start
    for cover_start, cover_end in merge_intervals(covers):
        if cover_end <= cursor or cover_start >= end:
            continue
        if cover_start > cursor:
            parts.append((cursor, min(cover_start, end)))
        cursor = max(cursor, cover_end)
        if cursor >= end:
            break
    if cursor < end:
        parts.append((cursor, end))
    return [(round(a, 4), round(b, 4)) for a, b in parts if b - a > EPSILON]


def overlap_seconds(start, end, covers):
    total = 0.0
    for cover_start, cover_end in merge_intervals(covers):
        total += max(0.0, min(end, cover_end) - max(start, cover_start))
    return total


def no_face_segments(clip, min_seconds=MIN_NO_FACE_SECONDS):
    duration = float(clip["duration"])
    visible = clip.get("face_visible")
    if visible is None:
        visible = [[0.0, duration]]
    gaps = []
    cursor = 0.0
    for start, end in merge_intervals(visible):
        if start - cursor >= min_seconds - EPSILON:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= min_seconds - EPSILON:
        gaps.append((cursor, duration))
    return [{"type": "no_face", "start": round(start, 3), "end": round(end, 3), "ignore": False, "note": "Suy ra từ face_visible"} for start, end in gaps]


def label_segments(clip):
    segments = []
    for segment in clip.get("segments", []):
        if segment.get("type") not in BEHAVIOR_TYPES:
            continue
        segments.append({"type": segment["type"], "start": float(segment["start"]), "end": float(segment["end"]), "ignore": bool(segment.get("ignore", False)), "note": segment.get("note", "")})
    segments.extend(no_face_segments(clip))
    return sorted(segments, key=lambda item: (item["start"], item["type"]))


def recall_window(segment):
    return (segment["start"] - RECALL_BEFORE_SECONDS, segment["end"] + RECALL_AFTER_SECONDS)


def build_alert_episodes(alerts, active_intervals):
    alerts_by_type = {}
    for alert in alerts:
        alerts_by_type.setdefault(alert["event_type"], []).append(alert)
    intervals_by_type = {}
    for interval in active_intervals or []:
        intervals_by_type.setdefault(interval["event_type"], []).append(interval)
    episodes = []
    for event_type in sorted(set(alerts_by_type) | set(intervals_by_type)):
        pending = sorted(alerts_by_type.get(event_type, []), key=lambda item: item["t"])
        used = set()
        for interval in sorted(intervals_by_type.get(event_type, []), key=lambda item: item["start"]):
            members = [
                index
                for index, alert in enumerate(pending)
                if index not in used and interval["start"] - TELEMETRY_MATCH_SLACK_SECONDS <= alert["t"] <= interval["end"] + TELEMETRY_MATCH_SLACK_SECONDS
            ]
            used.update(members)
            first_t = min((pending[index]["t"] for index in members), default=interval["start"])
            levels = [{"t": pending[index]["t"], "level": pending[index]["level"]} for index in members]
            max_level = max([int(interval.get("max_level", 0))] + [item["level"] for item in levels])
            episodes.append(
                {
                    "event_type": event_type,
                    "start": round(first_t, 4),
                    "end": round(max(interval["end"], first_t), 4),
                    "max_level": max_level,
                    "levels": levels,
                    "source": "telemetry",
                }
            )
        current = None
        for index, alert in enumerate(pending):
            if index in used:
                continue
            if current is not None and alert["level"] > current["levels"][-1]["level"] and alert["t"] - current["end"] <= LEFTOVER_CHAIN_GAP_SECONDS + EPSILON:
                current["levels"].append({"t": alert["t"], "level": alert["level"]})
                current["end"] = alert["t"]
                current["max_level"] = max(current["max_level"], alert["level"])
                continue
            current = {
                "event_type": event_type,
                "start": alert["t"],
                "end": alert["t"],
                "max_level": alert["level"],
                "levels": [{"t": alert["t"], "level": alert["level"]}],
                "source": "alerts",
            }
            episodes.append(current)
    return sorted(episodes, key=lambda item: (item["start"], item["event_type"]))


def empty_type_counts():
    return {
        "segments": 0,
        "detected": 0,
        "ignored_segments": 0,
        "latencies": [],
        "alerts": 0,
        "alerts_correct": 0,
        "alerts_false": 0,
        "alerts_ignored": 0,
        "false_outside_parts": 0,
        "false_seconds": 0.0,
        "raw_alerts": 0,
        "raw_alerts_false": 0,
        "events": 0,
        "events_false": 0,
        "events_ignored": 0,
    }


def windows_of(event_type, segments, ignored):
    return [recall_window(segment) for segment in segments if segment["type"] == event_type and segment["ignore"] == ignored]


def in_windows(t, windows):
    return any(start - EPSILON <= t <= end + EPSILON for start, end in windows)


def level_at(levels, t, default):
    level = None
    for item in sorted(levels, key=lambda entry: entry["t"]):
        if item["t"] <= t + EPSILON:
            level = item["level"] if level is None else max(level, item["level"])
    if level is None:
        level = min((item["level"] for item in levels), default=default)
    return int(level)


def classify_episode(episode, segments):
    event_type = episode["event_type"]
    scored = windows_of(event_type, segments, False)
    ignored = windows_of(event_type, segments, True)
    times = [item["t"] for item in episode.get("levels") or []] or [episode["start"]]
    if any(in_windows(t, scored) for t in times):
        status = "correct"
    elif any(in_windows(t, ignored) for t in times):
        status = "ignored"
    else:
        status = "false"
    outside = subtract_intervals(episode["start"], episode["end"], scored + ignored)
    false_parts = []
    if status != "false":
        for start, end in outside:
            if end - start >= OUTSIDE_FALSE_MIN_SECONDS - EPSILON:
                false_parts.append({"start": start, "end": end, "level": level_at(episode.get("levels") or [], end, episode["max_level"])})
    return status, outside, false_parts


def score_clip(clip, alerts, active_intervals=None, events=None, duration=None):
    duration = float(duration if duration is not None else clip["duration"])
    segments = label_segments(clip)
    episodes = build_alert_episodes(alerts, active_intervals)
    counts = {event_type: empty_type_counts() for event_type in ALL_TYPES}
    segment_rows = []
    for segment in segments:
        window_start, window_end = recall_window(segment)
        matching = sorted(
            (alert for alert in alerts if alert["event_type"] == segment["type"] and window_start - EPSILON <= alert["t"] <= window_end + EPSILON),
            key=lambda item: item["t"],
        )
        row = dict(segment)
        row["detected"] = bool(matching)
        row["first_alert_t"] = matching[0]["t"] if matching else None
        row["latency_seconds"] = round(matching[0]["t"] - segment["start"], 3) if matching else None
        row["max_level"] = max((alert["level"] for alert in matching), default=0)
        segment_rows.append(row)
        bucket = counts[segment["type"]]
        if segment["ignore"]:
            bucket["ignored_segments"] += 1
            continue
        bucket["segments"] += 1
        if matching:
            bucket["detected"] += 1
            bucket["latencies"].append(row["latency_seconds"])
    episode_rows = []
    false_units = []
    for episode in episodes:
        event_type = episode["event_type"]
        bucket = counts.setdefault(event_type, empty_type_counts())
        status, outside, false_parts = classify_episode(episode, segments)
        outside_seconds = round(sum(end - start for start, end in outside), 3)
        episode_rows.append(dict(episode, status=status, correct=status == "correct", outside_seconds=outside_seconds, false_parts=false_parts))
        bucket["false_seconds"] += outside_seconds
        if status == "ignored":
            bucket["alerts_ignored"] += 1
        else:
            bucket["alerts"] += 1
            bucket["alerts_correct" if status == "correct" else "alerts_false"] += 1
        if status == "false":
            false_units.append({"event_type": event_type, "kind": "episode", "start": episode["start"], "end": episode["end"], "level": int(episode["max_level"])})
        for part in false_parts:
            bucket["false_outside_parts"] += 1
            false_units.append({"event_type": event_type, "kind": "outside_part", "start": part["start"], "end": part["end"], "level": part["level"]})
    alert_rows = []
    for alert in alerts:
        bucket = counts.setdefault(alert["event_type"], empty_type_counts())
        scored = windows_of(alert["event_type"], segments, False)
        ignored = windows_of(alert["event_type"], segments, True)
        status = "correct" if in_windows(alert["t"], scored) else ("ignored" if in_windows(alert["t"], ignored) else "false")
        alert_rows.append(dict(alert, status=status, correct=status == "correct"))
        if status == "ignored":
            continue
        bucket["raw_alerts"] += 1
        if status == "false":
            bucket["raw_alerts_false"] += 1
    event_rows = []
    for event in events or []:
        bucket = counts.setdefault(event["event_type"], empty_type_counts())
        start = float(event["started_t"])
        end = start + float(event.get("duration_seconds") or 0.0)
        scored = windows_of(event["event_type"], segments, False)
        ignored = windows_of(event["event_type"], segments, True)
        if end - start <= EPSILON:
            inside_scored = 1.0 if in_windows(start, scored) else 0.0
            inside_any = 1.0 if in_windows(start, scored + ignored) else 0.0
        else:
            inside_scored = overlap_seconds(start, end, scored) / (end - start)
            inside_any = overlap_seconds(start, end, scored + ignored) / (end - start)
        if inside_scored >= EVENT_INSIDE_MIN_FRACTION - EPSILON:
            status = "correct"
        elif inside_any >= EVENT_INSIDE_MIN_FRACTION - EPSILON:
            status = "ignored"
        else:
            status = "false"
        event_rows.append(dict(event, status=status, correct=status == "correct", inside_fraction=round(inside_scored, 3)))
        if status == "ignored":
            bucket["events_ignored"] += 1
            continue
        bucket["events"] += 1
        if status == "false":
            bucket["events_false"] += 1
    return {
        "duration_seconds": round(duration, 3),
        "segments": segment_rows,
        "alert_episodes": episode_rows,
        "false_units": false_units,
        "alerts": alert_rows,
        "events": event_rows,
        "counts": counts,
    }


def finalize_counts(counts, duration_seconds):
    minutes = duration_seconds / 60.0 if duration_seconds > 0 else None
    latencies = counts["latencies"]
    false_total = counts["alerts_false"] + counts["false_outside_parts"]
    precision_total = counts["alerts_correct"] + false_total
    return {
        "segments": counts["segments"],
        "detected": counts["detected"],
        "ignored_segments": counts["ignored_segments"],
        "recall": round(counts["detected"] / counts["segments"], 4) if counts["segments"] else None,
        "recall_ci95": wilson_interval(counts["detected"], counts["segments"]),
        "latency_mean_seconds": round(statistics.mean(latencies), 3) if latencies else None,
        "latency_median_seconds": round(statistics.median(latencies), 3) if latencies else None,
        "alerts": counts["alerts"],
        "alerts_correct": counts["alerts_correct"],
        "alerts_false": counts["alerts_false"],
        "alerts_ignored": counts["alerts_ignored"],
        "false_outside_parts": counts["false_outside_parts"],
        "false_total": false_total,
        "precision": round(counts["alerts_correct"] / precision_total, 4) if precision_total else None,
        "precision_ci95": wilson_interval(counts["alerts_correct"], precision_total),
        "false_alerts_per_minute": round(false_total / minutes, 3) if minutes else None,
        "false_seconds": round(counts["false_seconds"], 2),
        "false_seconds_per_minute": round(counts["false_seconds"] / minutes, 3) if minutes else None,
        "raw_alerts": counts["raw_alerts"],
        "raw_alerts_false": counts["raw_alerts_false"],
        "events": counts["events"],
        "events_false": counts["events_false"],
        "events_ignored": counts["events_ignored"],
    }


def merge_counts(target, source):
    for key, value in source.items():
        if key == "latencies":
            target[key].extend(value)
        else:
            target[key] = target.get(key, 0) + value


def aggregate(clip_scores):
    by_type = {event_type: empty_type_counts() for event_type in ALL_TYPES}
    duration = 0.0
    false_by_level = {1: 0, 2: 0, 3: 0}
    for score in clip_scores:
        duration += score["duration_seconds"]
        for event_type, counts in score["counts"].items():
            merge_counts(by_type.setdefault(event_type, empty_type_counts()), counts)
        for unit in score.get("false_units", []):
            if unit["event_type"] in BEHAVIOR_TYPES:
                false_by_level[max(1, min(3, int(unit["level"])))] += 1
    behavior_total = empty_type_counts()
    for event_type in BEHAVIOR_TYPES:
        merge_counts(behavior_total, by_type[event_type])
    return {
        "clips": len(clip_scores),
        "duration_seconds": round(duration, 3),
        "by_type": {event_type: finalize_counts(counts, duration) for event_type, counts in by_type.items()},
        "behavior_total": finalize_counts(behavior_total, duration),
        "behavior_false_by_level": false_by_level,
    }


def parse_settings_override(value):
    if not value:
        return {}
    text = str(value).strip()
    candidate = Path(text)
    if not text.startswith("{") and candidate.is_file():
        text = candidate.read_text(encoding="utf-8")
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("settings"), dict):
        data = data["settings"]
    if not isinstance(data, dict):
        raise ValueError("--settings-json phải là đối tượng JSON {tên_ngưỡng: giá_trị}")
    return {key: float(number) for key, number in data.items() if number is not None}


def event_record(event, emitted_t):
    return {
        "event_type": field_of(event, "event_type"),
        "level": int(field_of(event, "level", 0) or 0),
        "confidence": round(float(field_of(event, "confidence", 0.0) or 0.0), 4),
        "started_t": round(float(field_of(event, "started_at", emitted_t) or 0.0), 4),
        "emitted_t": round(float(emitted_t), 4),
        "duration_seconds": round(float(field_of(event, "duration_seconds", 0.0) or 0.0), 3),
    }


class ClipRecorder:
    def __init__(self, timeline_step=0.5):
        self.timeline_step = timeline_step
        self.alerts = []
        self.events = []
        self.intervals = []
        self.timeline = []
        self.frames = 0
        self.face_frames = 0
        self.has_telemetry = False
        self.first_t = None
        self.last_t = None
        self.wall_started = None
        self.wall_finished = None
        self.settings = None
        self._open = {}
        self._next_sample = 0.0

    def on_result(self, result, analyzer=None):
        now = time.perf_counter()
        if self.wall_started is None:
            self.wall_started = now
        self.wall_finished = now
        timestamp = float(field_of(result, "timestamp", self.last_t if self.last_t is not None else 0.0))
        if self.first_t is None:
            self.first_t = timestamp
        self.last_t = timestamp
        self.frames += 1
        if analyzer is not None and self.settings is None and isinstance(getattr(analyzer, "settings", None), dict):
            self.settings = dict(analyzer.settings)
        for alert in field_of(result, "alerts", None) or []:
            self.alerts.append({"event_type": field_of(alert, "event_type"), "level": int(field_of(alert, "level", 0) or 0), "t": round(timestamp, 4)})
        for event in field_of(result, "events", None) or []:
            self.events.append(event_record(event, timestamp))
        telemetry = field_of(result, "telemetry", None) or {}
        if telemetry.get("face_detected"):
            self.face_frames += 1
        active = telemetry.get("active_alerts")
        if active is not None:
            self.has_telemetry = True
            self._update_intervals(timestamp, active)
        if self.timeline_step and timestamp + EPSILON >= self._next_sample:
            self._next_sample = timestamp + self.timeline_step
            smoothed = field_of(result, "smoothed", None) or {}
            conditions = field_of(result, "conditions", None) or {}
            self.timeline.append(
                {
                    "t": round(timestamp, 3),
                    "face": bool(telemetry.get("face_detected")),
                    "yaw": telemetry.get("yaw"),
                    "pitch": telemetry.get("pitch"),
                    "state": telemetry.get("state"),
                    "active": {field_of(item, "event_type"): field_of(item, "level") for item in (active or [])},
                    "smoothed": {key: round(float(value), 3) for key, value in smoothed.items() if isinstance(value, (int, float))},
                    "conditions": [key for key, value in conditions.items() if value is True],
                    "eye_ignored": field_of(result, "eye_ignored", None),
                }
            )

    def _update_intervals(self, timestamp, active):
        levels = {}
        for item in active:
            event_type = field_of(item, "event_type")
            level = int(field_of(item, "level", 0) or 0)
            if event_type and level >= 1:
                levels[event_type] = max(levels.get(event_type, 0), level)
        for event_type in list(self._open):
            if event_type not in levels:
                self.intervals.append(self._open.pop(event_type))
        for event_type, level in levels.items():
            interval = self._open.get(event_type)
            if interval is None:
                interval = {"event_type": event_type, "start": round(timestamp, 4), "end": round(timestamp, 4), "max_level": level}
                self._open[event_type] = interval
            interval["end"] = round(timestamp, 4)
            interval["max_level"] = max(interval["max_level"], level)

    def on_flush(self, events, timestamp):
        stamp = timestamp if timestamp is not None else (self.last_t or 0.0)
        for event in events or []:
            self.events.append(event_record(event, stamp))

    def finish(self):
        for event_type in list(self._open):
            self.intervals.append(self._open.pop(event_type))
        self.intervals.sort(key=lambda item: item["start"])

    @property
    def wall_seconds(self):
        if self.wall_started is None:
            return 0.0
        return self.wall_finished - self.wall_started


@contextlib.contextmanager
def instrument_edge(recorder_ref, settings_override, captured):
    from edge_client import analyzer as analyzer_module

    analyzer_class = analyzer_module.TemporalAnalyzer
    original_init = analyzer_class.__init__
    original_update = analyzer_class.update
    original_flush = analyzer_class.flush

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if settings_override and hasattr(self, "update_settings"):
            self.update_settings(settings_override)

    def patched_update(self, *args, **kwargs):
        result = original_update(self, *args, **kwargs)
        recorder = recorder_ref.get("recorder")
        if recorder is not None and result is not None:
            recorder.on_result(result, self)
        return result

    def patched_flush(self, *args, **kwargs):
        events = original_flush(self, *args, **kwargs)
        recorder = recorder_ref.get("recorder")
        if recorder is not None:
            timestamp = args[0] if args else kwargs.get("timestamp")
            recorder.on_flush(events, float(timestamp) if timestamp is not None else None)
        return events

    model_bank_patch = None
    try:
        from edge_client import models as models_module

        bank_class = models_module.ModelBank
        original_bank_init = bank_class.__init__

        def patched_bank_init(self, *args, **kwargs):
            original_bank_init(self, *args, **kwargs)
            captured["model_bank"] = self

        bank_class.__init__ = patched_bank_init
        model_bank_patch = (bank_class, original_bank_init)
    except (ImportError, AttributeError):
        model_bank_patch = None

    analyzer_class.__init__ = patched_init
    analyzer_class.update = patched_update
    analyzer_class.flush = patched_flush
    try:
        yield
    finally:
        analyzer_class.__init__ = original_init
        analyzer_class.update = original_update
        analyzer_class.flush = original_flush
        if model_bank_patch is not None:
            model_bank_patch[0].__init__ = model_bank_patch[1]


def run_clip_main(video_path, models_dir, precision, outbox_dir, extra_args=()):
    from edge_client import main as edge_main
    from edge_client.config import parse_config

    argv = [
        "--source",
        str(video_path),
        "--no-show",
        "--mute",
        "--no-backend",
        "--precision",
        precision,
        "--models-dir",
        str(models_dir),
        "--log-interval",
        "100000",
        "--outbox-dir",
        str(outbox_dir),
        *extra_args,
    ]
    config = parse_config(argv)
    code = edge_main.run(config)
    if code not in (0, None):
        raise RuntimeError(f"edge_client.main.run trả mã {code} cho {video_path}")


def run_clip_direct(video_path, models_dir, precision):
    from edge_client.analyzer import TemporalAnalyzer
    from edge_client.camera import VideoFileSource
    from edge_client.config import DEFAULT_DISABLED_MODELS, _parse_names
    from edge_client.models import ModelBank
    from edge_client.pipeline import Pipeline

    source = VideoFileSource(video_path)
    bank = ModelBank(models_dir, precision, disabled_models=_parse_names(DEFAULT_DISABLED_MODELS))
    analyzer = TemporalAnalyzer()
    pipeline = Pipeline(bank, settings=analyzer.settings)
    last_timestamp = None
    try:
        while True:
            packet = source.read()
            if packet is None:
                break
            result = pipeline.process(packet)
            analyzer.update(packet.timestamp, result.face_detected, result.features, result.probabilities, snapshot=None)
            last_timestamp = packet.timestamp
        if last_timestamp is not None:
            analyzer.flush(last_timestamp)
    finally:
        pipeline.close()
        source.close()


def model_info(bank):
    if bank is None:
        return None
    info = {}
    for name, runner in (getattr(bank, "runners", None) or {}).items():
        info[name] = {
            "file": Path(str(getattr(runner, "path", ""))).name,
            "precision_used": getattr(runner, "precision", None),
            "version": getattr(runner, "version", None),
            "input_crop": getattr(runner, "input_crop", None),
        }
    return info


def evaluate_clip(clip, video_path, args, settings_override, outbox_dir):
    recorder = ClipRecorder(timeline_step=args.timeline_step)
    recorder_ref = {"recorder": recorder}
    captured = {}
    mode_used = args.mode
    edge_logger = logging.getLogger("edge_client")
    previous_level = edge_logger.level
    edge_logger.setLevel(logging.ERROR)
    extra_args = tuple(args.edge_args.split()) if args.edge_args else ()
    try:
        with instrument_edge(recorder_ref, settings_override, captured):
            if args.mode in ("main", "auto"):
                try:
                    run_clip_main(video_path, args.models_dir, args.precision, outbox_dir, extra_args)
                    mode_used = "main"
                except (ImportError, AttributeError, TypeError, SystemExit) as exc:
                    if args.mode == "main" or recorder.frames > 0:
                        raise
                    print(f"  Không chạy được edge_client.main.run ({exc}); chuyển sang chế độ direct", flush=True)
                    recorder = ClipRecorder(timeline_step=args.timeline_step)
                    recorder_ref["recorder"] = recorder
                    run_clip_direct(video_path, args.models_dir, args.precision)
                    mode_used = "direct"
            else:
                run_clip_direct(video_path, args.models_dir, args.precision)
                mode_used = "direct"
    finally:
        edge_logger.setLevel(previous_level)
    recorder.finish()
    if recorder.frames == 0:
        raise RuntimeError(f"Không xử lý được khung nào từ {video_path}")
    duration = float(clip.get("duration") or 0.0) or (recorder.last_t or 0.0)
    score = score_clip(clip, recorder.alerts, recorder.intervals if recorder.has_telemetry else None, recorder.events, duration)
    score.update(clip_metadata(clip))
    score.update(
        {
            "mode": mode_used,
            "frames": recorder.frames,
            "face_detection_rate": round(recorder.face_frames / recorder.frames, 4),
            "wall_seconds": round(recorder.wall_seconds, 3),
            "processing_fps": round(recorder.frames / recorder.wall_seconds, 2) if recorder.wall_seconds > 0 else None,
            "active_intervals": recorder.intervals,
            "timeline": recorder.timeline,
        }
    )
    return score, captured.get("model_bank"), recorder.settings


def clip_metadata(clip):
    return {
        "file": clip["file"],
        "split": clip.get("split"),
        "group": clip.get("group"),
        "subject": clip.get("subject", "driver"),
        "camera_view": clip.get("camera_view"),
    }


def rescore_clip(clip, old):
    alerts = [{"event_type": row["event_type"], "level": int(row["level"]), "t": float(row["t"])} for row in old.get("alerts", [])]
    events = [{key: row[key] for key in ("event_type", "level", "confidence", "started_t", "emitted_t", "duration_seconds") if key in row} for row in old.get("events", [])]
    intervals = old.get("active_intervals")
    score = score_clip(clip, alerts, intervals if intervals else None, events, float(clip.get("duration") or old.get("duration_seconds") or 0.0))
    score.update(clip_metadata(clip))
    for key in ("mode", "frames", "face_detection_rate", "wall_seconds", "processing_fps", "active_intervals", "timeline"):
        if key in old:
            score[key] = old[key]
    return score


def split_names(requested):
    if requested in (None, "", "all"):
        return SPLIT_ORDER
    return tuple(item.strip() for item in requested.split(",") if item.strip())


def group_disjoint_files(ground_truth):
    development_groups = {clip.get("group") for clip in ground_truth["clips"] if clip.get("split") in ("val", "dev")}
    return {clip["file"] for clip in ground_truth["clips"] if clip.get("split") == "test" and clip.get("group") not in development_groups}


def print_type_table(title, summary):
    print(f"\n== {title}: {summary['clips']} clip, {vn(summary['duration_seconds'] / 60.0, 2)} phút ==", flush=True)
    header = f"{'Loại':<16}{'Đoạn':>6}{'Bắt':>6}{'Recall':>9}{'Trễ TB':>9}{'Đợt CB':>8}{'Đúng':>6}{'Giả':>6}{'+Ngoài':>7}{'Precision':>11}{'Giả/phút':>10}{'Giây giả/ph':>12}{'Sự kiện':>9}{'SK giả':>8}"
    print(header, flush=True)
    rows = [(TYPE_LABELS[event_type], summary["by_type"][event_type]) for event_type in BEHAVIOR_TYPES]
    rows.append(("Tổng hành vi", summary["behavior_total"]))
    rows.append((TYPE_LABELS["no_face"], summary["by_type"]["no_face"]))
    for label, row in rows:
        print(
            f"{label:<16}{row['segments']:>6}{row['detected']:>6}{vn_percent(row['recall']):>9}{vn(row['latency_mean_seconds'], 2):>9}"
            f"{row['alerts']:>8}{row['alerts_correct']:>6}{row['alerts_false']:>6}{row['false_outside_parts']:>7}{vn_percent(row['precision']):>11}{vn(row['false_alerts_per_minute'], 2):>10}{vn(row['false_seconds_per_minute'], 2):>12}"
            f"{row['events']:>9}{row['events_false']:>8}",
            flush=True,
        )
    total = summary["behavior_total"]
    ci_recall = total["recall_ci95"]
    ci_precision = total["precision_ci95"]
    print(
        f"Khoảng tin cậy 95% (Wilson) tổng hành vi: recall {vn_percent(ci_recall[0]) if ci_recall else '—'}–{vn_percent(ci_recall[1]) if ci_recall else '—'}, precision {vn_percent(ci_precision[0]) if ci_precision else '—'}–{vn_percent(ci_precision[1]) if ci_precision else '—'}; cảnh báo giả theo mức {summary['behavior_false_by_level']}",
        flush=True,
    )


def print_clip_line(score):
    detected = sum(1 for row in score["segments"] if row["detected"] and row["type"] != "no_face" and not row.get("ignore"))
    total = sum(1 for row in score["segments"] if row["type"] != "no_face" and not row.get("ignore"))
    false_text = ", ".join(f"{unit['event_type']}@{vn(unit['start'], 1)}–{vn(unit['end'], 1)}s{'(ngoài nhãn)' if unit['kind'] == 'outside_part' else ''}" for unit in score["false_units"]) or "không"
    missed = ", ".join(f"{row['type']}[{vn(row['start'], 1)}–{vn(row['end'], 1)}]" for row in score["segments"] if not row["detected"] and not row.get("ignore")) or "không"
    fps = score.get("processing_fps")
    rate = score.get("face_detection_rate")
    print(
        f"  {score['file']:<22} {score['split']:<5} bắt {detected}/{total} · mặt {vn_percent(rate)} · {vn(fps, 1)} khung/giây · bỏ sót: {missed} · cảnh báo giả: {false_text}",
        flush=True,
    )


def build_summaries(scores, wanted_splits, ground_truth):
    summaries = {}
    for split in wanted_splits:
        chosen = [score for score in scores if score["split"] == split]
        if not chosen:
            continue
        summary = aggregate(chosen)
        summary["files"] = [score["file"] for score in chosen]
        fps_values = [score["processing_fps"] for score in chosen if score.get("processing_fps")]
        summary["processing_fps_mean"] = round(statistics.mean(fps_values), 2) if fps_values else None
        summaries[split] = summary
    test_scores = [score for score in scores if score["split"] == "test"]
    if test_scores:
        disjoint = group_disjoint_files(ground_truth)
        subset = [score for score in test_scores if score["file"] in disjoint]
        if subset:
            summaries["test_group_disjoint"] = dict(aggregate(subset), files=[score["file"] for score in subset])
        drivers = [score for score in test_scores if score.get("subject", "driver") == "driver"]
        if drivers:
            summaries["test_driver_only"] = dict(aggregate(drivers), files=[score["file"] for score in drivers])
    if len([split for split in wanted_splits if split in summaries]) > 1:
        summaries["all"] = dict(aggregate(scores), files=[score["file"] for score in scores])
    return summaries


SUMMARY_TITLES = {
    "val": "Split val",
    "dev": "Split dev (dữ liệu phát triển, không phải test)",
    "test": "Split test",
    "test_group_disjoint": "Test — chỉ clip có nhóm người không có ở val/dev",
    "test_driver_only": "Test — chỉ clip tài xế",
    "all": "Toàn bộ các split đã chấm",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Chấm edge client trên bộ video thật có nhãn (recall, precision, cảnh báo giả/phút theo loại hành vi)")
    parser.add_argument("--ground-truth", default=str(DEFAULT_GROUND_TRUTH), help="Tệp ground_truth.json")
    parser.add_argument("--videos-dir", default=None, help="Thư mục chứa video (mặc định cùng thư mục ground_truth.json)")
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--models-dir", default=None, help="Thư mục đặc tả + ONNX (mặc định ai-model/models)")
    parser.add_argument("--split", default="all", help="val, dev, test, danh sách phân tách dấu phẩy, hoặc all")
    parser.add_argument("--clips", default=None, help="Danh sách tên file cách nhau dấu phẩy")
    parser.add_argument("--settings-json", default=None, help="Đường dẫn JSON hoặc chuỗi JSON ghi đè ngưỡng bộ phân tích")
    parser.add_argument("--edge-args", default=None, help="Tham số dòng lệnh thêm cho edge_client.main (vd \"--disable-models none\")")
    parser.add_argument("--mode", choices=("auto", "main", "direct"), default="auto", help="main: chạy edge_client.main.run; direct: tự ghép Pipeline + TemporalAnalyzer")
    parser.add_argument("--timeline-step", type=float, default=0.5, help="Chu kỳ lưu dòng thời gian chẩn đoán (giây, 0 = không lưu)")
    parser.add_argument("--rescore", default=None, help="Chấm lại một báo cáo JSON cũ (dùng cảnh báo/đợt/sự kiện đã ghi) theo nhãn và luật chấm hiện tại, không chạy mô hình")
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT), help="Tệp JSON kết quả")
    return parser.parse_args(argv)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args(argv)
    if args.models_dir is None:
        args.models_dir = str(PROJECT_ROOT / "ai-model" / "models")
    ground_truth_path = Path(args.ground_truth).resolve()
    videos_dir = Path(args.videos_dir).resolve() if args.videos_dir else ground_truth_path.parent
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    settings_override = parse_settings_override(args.settings_json)
    wanted_splits = split_names(args.split)
    wanted_clips = {item.strip() for item in args.clips.split(",")} if args.clips else None
    clips = [clip for clip in ground_truth["clips"] if clip.get("split") in wanted_splits and (wanted_clips is None or clip["file"] in wanted_clips)]
    if not clips:
        print("Không có clip nào khớp điều kiện lọc", flush=True)
        return 1
    scores = []
    model_bank = None
    settings_effective = None
    started = time.perf_counter()
    old_report = None
    if args.rescore:
        old_report = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        print(f"Chấm lại {args.rescore} theo nhãn {ground_truth_path.name} (bản {ground_truth.get('version')}) và luật chấm hiện tại", flush=True)
        for clip in clips:
            old = old_report["clips"].get(clip["file"])
            if old is None:
                print(f"  BỎ QUA {clip['file']}: báo cáo cũ không có clip này", flush=True)
                continue
            score = rescore_clip(clip, old)
            scores.append(score)
            print_clip_line(score)
    else:
        print(f"Chấm {len(clips)} clip · {args.precision.upper()} · mô hình {args.models_dir} · ghi đè {len(settings_override)} ngưỡng · tham số edge thêm: {args.edge_args or 'không'}", flush=True)
        outbox_dir = Path(tempfile.mkdtemp(prefix="dg_eval_outbox_"))
        for index, clip in enumerate(clips, start=1):
            video_path = videos_dir / clip["file"]
            if not video_path.is_file():
                print(f"[{index}/{len(clips)}] BỎ QUA {clip['file']}: không thấy video", flush=True)
                continue
            print(f"[{index}/{len(clips)}] {clip['file']} ({clip.get('split')}, {vn(float(clip.get('duration') or 0), 1)} giây)", flush=True)
            score, bank, settings = evaluate_clip(clip, video_path, args, settings_override, outbox_dir)
            model_bank = model_bank or bank
            settings_effective = settings_effective or settings
            scores.append(score)
            print_clip_line(score)
    report = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "ground_truth": str(ground_truth_path),
        "ground_truth_version": ground_truth.get("version"),
        "videos_dir": str(videos_dir),
        "edge_root": str(EDGE_ROOT),
        "precision": old_report.get("precision") if old_report else args.precision,
        "models_dir": old_report.get("models_dir") if old_report else str(Path(args.models_dir).resolve()),
        "models": old_report.get("models") if old_report else model_info(model_bank),
        "edge_args": None if old_report else args.edge_args,
        "settings_override": old_report.get("settings_override") if old_report else settings_override,
        "settings_effective": old_report.get("settings_effective") if old_report else settings_effective,
        "rescored_from": str(Path(args.rescore).resolve()) if args.rescore else None,
        "rules": RULES_TEXT,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "splits": {},
        "clips": {},
    }
    summaries = build_summaries(scores, wanted_splits, ground_truth)
    for name, summary in summaries.items():
        report["splits"][name] = summary
        print_type_table(SUMMARY_TITLES.get(name, name), summary)
    for score in scores:
        score["counts"] = {event_type: finalize_counts(counts, score["duration_seconds"]) for event_type, counts in score["counts"].items()}
        report["clips"][score["file"]] = score
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã ghi {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
