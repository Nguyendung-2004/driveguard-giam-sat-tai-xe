import importlib.util
import json
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parent.parent / "tools" / "eval_real_videos.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("eval_real_videos_under_test", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_clip(**overrides):
    clip = {
        "file": "clip.mp4",
        "split": "test",
        "duration": 60.0,
        "face_visible": [[0.0, 60.0]],
        "segments": [],
    }
    clip.update(overrides)
    return clip


def alert(event_type, t, level=1):
    return {"event_type": event_type, "t": t, "level": level}


def test_no_face_segments_are_complement_of_face_visible(tool):
    clip = make_clip(duration=30.0, face_visible=[[0.0, 10.0], [10.5, 20.0], [25.0, 28.0]])
    segments = tool.no_face_segments(clip)
    assert [(item["start"], item["end"]) for item in segments] == [(20.0, 25.0), (28.0, 30.0)]


def test_missing_face_visible_means_face_whole_clip(tool):
    clip = make_clip(duration=12.0)
    del clip["face_visible"]
    assert tool.no_face_segments(clip) == []


def test_recall_window_boundaries_and_latency(tool):
    clip = make_clip(segments=[{"type": "phone_usage", "start": 10.0, "end": 14.0}, {"type": "smoking", "start": 30.0, "end": 32.0}])
    alerts = [alert("phone_usage", 9.0, 2), alert("smoking", 35.2, 1)]
    score = tool.score_clip(clip, alerts)
    rows = {row["type"]: row for row in score["segments"]}
    assert rows["phone_usage"]["detected"] is True
    assert rows["phone_usage"]["latency_seconds"] == -1.0
    assert rows["smoking"]["detected"] is False
    assert score["counts"]["smoking"]["alerts_false"] == 1


def test_detection_at_end_plus_three_seconds(tool):
    clip = make_clip(segments=[{"type": "yawning", "start": 5.0, "end": 7.0}])
    score = tool.score_clip(clip, [alert("yawning", 10.0, 1)])
    assert score["segments"][0]["detected"] is True
    assert score["segments"][0]["latency_seconds"] == 5.0
    assert score["counts"]["yawning"]["alerts_false"] == 0
    assert score["counts"]["yawning"]["alerts_correct"] == 1


def test_level_ups_of_one_episode_count_as_one_alert(tool):
    clip = make_clip(segments=[{"type": "head_turned", "start": 20.0, "end": 27.0}])
    alerts = [alert("head_turned", 22.0, 1), alert("head_turned", 24.0, 2), alert("head_turned", 26.0, 3)]
    intervals = [{"event_type": "head_turned", "start": 22.0, "end": 27.5, "max_level": 3}]
    score = tool.score_clip(clip, alerts, intervals)
    counts = tool.finalize_counts(score["counts"]["head_turned"], score["duration_seconds"])
    assert counts["alerts"] == 1
    assert counts["alerts_correct"] == 1
    assert counts["precision"] == 1.0
    assert counts["raw_alerts"] == 3
    assert score["alert_episodes"][0]["max_level"] == 3


def test_leftover_alerts_chain_without_telemetry(tool):
    alerts = [alert("drowsiness", 2.0, 2), alert("drowsiness", 3.5, 3), alert("drowsiness", 30.0, 2)]
    episodes = tool.build_alert_episodes(alerts, None)
    assert [(item["start"], item["end"], item["max_level"]) for item in episodes] == [(2.0, 3.5, 3), (30.0, 30.0, 2)]


def test_long_episode_touching_label_without_level_up_in_window_is_false(tool):
    clip = make_clip(segments=[{"type": "head_turned", "start": 40.0, "end": 42.0}])
    intervals = [{"event_type": "head_turned", "start": 30.0, "end": 39.5, "max_level": 3}]
    score = tool.score_clip(clip, [alert("head_turned", 30.0, 1)], intervals)
    assert score["alert_episodes"][0]["correct"] is False
    assert score["alert_episodes"][0]["status"] == "false"
    assert score["segments"][0]["detected"] is False
    counts = tool.finalize_counts(score["counts"]["head_turned"], score["duration_seconds"])
    assert counts["alerts_false"] == 1 and counts["precision"] == 0.0


def test_correct_episode_with_long_part_outside_label_counts_extra_false(tool):
    clip = make_clip(segments=[{"type": "drowsiness", "start": 53.0, "end": 54.5}])
    alerts = [alert("drowsiness", 38.44, 1), alert("drowsiness", 45.2, 2), alert("drowsiness", 53.5, 3)]
    intervals = [{"event_type": "drowsiness", "start": 38.44, "end": 58.16, "max_level": 3}]
    score = tool.score_clip(clip, alerts, intervals)
    episode = score["alert_episodes"][0]
    assert episode["correct"] is True
    assert score["segments"][0]["detected"] is True
    assert episode["false_parts"] == [{"start": 38.44, "end": 52.0, "level": 2}]
    assert episode["outside_seconds"] == pytest.approx(13.56 + 0.66, abs=1e-3)
    counts = tool.finalize_counts(score["counts"]["drowsiness"], score["duration_seconds"])
    assert counts["alerts_correct"] == 1 and counts["false_outside_parts"] == 1 and counts["false_total"] == 1
    assert counts["precision"] == 0.5
    assert counts["false_seconds_per_minute"] == pytest.approx(14.22, abs=1e-2)
    assert [unit["kind"] for unit in score["false_units"]] == ["outside_part"]


def test_short_outside_part_is_not_counted_false(tool):
    clip = make_clip(segments=[{"type": "phone_usage", "start": 10.0, "end": 20.0}])
    intervals = [{"event_type": "phone_usage", "start": 10.5, "end": 24.5, "max_level": 3}]
    score = tool.score_clip(clip, [alert("phone_usage", 10.5, 2), alert("phone_usage", 13.0, 3)], intervals)
    assert score["alert_episodes"][0]["false_parts"] == []
    assert score["alert_episodes"][0]["outside_seconds"] == pytest.approx(1.5)
    assert score["false_units"] == []


def test_ignored_segment_excluded_from_recall_and_precision(tool):
    clip = make_clip(segments=[{"type": "phone_usage", "start": 0.0, "end": 20.0, "ignore": True}, {"type": "phone_usage", "start": 40.0, "end": 45.0}])
    alerts = [alert("phone_usage", 5.0, 2), alert("phone_usage", 41.0, 2)]
    events = [{"event_type": "phone_usage", "level": 2, "started_t": 4.0, "duration_seconds": 6.0}]
    score = tool.score_clip(clip, alerts, None, events)
    counts = tool.finalize_counts(score["counts"]["phone_usage"], score["duration_seconds"])
    assert counts["segments"] == 1 and counts["ignored_segments"] == 1 and counts["recall"] == 1.0
    assert counts["alerts"] == 1 and counts["alerts_ignored"] == 1 and counts["precision"] == 1.0
    assert counts["raw_alerts"] == 1
    assert counts["events"] == 0 and counts["events_ignored"] == 1
    assert [row["status"] for row in score["alert_episodes"]] == ["ignored", "correct"]


def test_wilson_interval(tool):
    assert tool.wilson_interval(0, 0) is None
    low, high = tool.wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    assert tool.wilson_interval(10, 10)[1] == 1.0


def test_false_alerts_per_minute_and_behavior_total(tool):
    clip_a = make_clip(file="a.mp4", duration=30.0, segments=[{"type": "smoking", "start": 5.0, "end": 10.0}])
    clip_b = make_clip(file="b.mp4", duration=30.0, face_visible=[[0.0, 20.0]])
    score_a = tool.score_clip(clip_a, [alert("smoking", 7.0, 1), alert("drowsiness", 20.0, 2)])
    score_b = tool.score_clip(clip_b, [alert("phone_usage", 3.0, 2), alert("no_face", 25.0, 1)])
    summary = tool.aggregate([score_a, score_b])
    assert summary["duration_seconds"] == 60.0
    assert summary["by_type"]["smoking"]["recall"] == 1.0
    assert summary["behavior_total"]["alerts"] == 3
    assert summary["behavior_total"]["alerts_false"] == 2
    assert summary["behavior_total"]["false_alerts_per_minute"] == 2.0
    assert summary["by_type"]["no_face"]["segments"] == 1
    assert summary["by_type"]["no_face"]["detected"] == 1
    assert summary["behavior_total"]["segments"] == 1


def test_events_marked_against_labels(tool):
    clip = make_clip(segments=[{"type": "phone_usage", "start": 10.0, "end": 20.0}])
    events = [
        {"event_type": "phone_usage", "level": 3, "started_t": 11.0, "duration_seconds": 5.0},
        {"event_type": "phone_usage", "level": 2, "started_t": 40.0, "duration_seconds": 2.0},
    ]
    score = tool.score_clip(clip, [], None, events)
    assert [row["correct"] for row in score["events"]] == [True, False]
    assert score["counts"]["phone_usage"]["events_false"] == 1


def test_settings_override_inline_and_file(tool, tmp_path):
    assert tool.parse_settings_override('{"phone_prob_threshold": 0.7}') == {"phone_prob_threshold": 0.7}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"settings": {"calibration_seconds": 5}}), encoding="utf-8")
    assert tool.parse_settings_override(str(path)) == {"calibration_seconds": 5.0}
    assert tool.parse_settings_override(None) == {}


class FakeResult:
    def __init__(self, timestamp, alerts=None, events=None, active=None, face=True):
        self.timestamp = timestamp
        self.alerts = alerts or []
        self.events = events or []
        self.telemetry = {"face_detected": face, "active_alerts": active or [], "yaw": 1.0, "pitch": 2.0, "state": "normal"}
        self.smoothed = {"phone_usage": 0.8}
        self.conditions = {"phone_usage": True, "no_face": False}


class FakeEvent:
    event_type = "phone_usage"
    level = 3
    confidence = 0.9
    started_at = 1.0
    duration_seconds = 4.0


def test_recorder_builds_intervals_from_telemetry(tool):
    recorder = tool.ClipRecorder(timeline_step=0.5)
    recorder.on_result(FakeResult(0.0))
    recorder.on_result(FakeResult(1.0, alerts=[{"event_type": "phone_usage", "level": 2}], active=[{"event_type": "phone_usage", "level": 2}]))
    recorder.on_result(FakeResult(2.0, alerts=[{"event_type": "phone_usage", "level": 3}], active=[{"event_type": "phone_usage", "level": 3}]))
    recorder.on_result(FakeResult(3.0, events=[FakeEvent()]))
    recorder.on_flush([], 3.0)
    recorder.finish()
    assert recorder.intervals == [{"event_type": "phone_usage", "start": 1.0, "end": 2.0, "max_level": 3}]
    assert [item["level"] for item in recorder.alerts] == [2, 3]
    assert recorder.events[0]["started_t"] == 1.0
    assert recorder.frames == 4
    assert len(recorder.timeline) == 4
