import argparse
import json
import os
import sys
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

import numpy as np

from dgcore.constants import EVENT_TYPES
from edge_client.config import DEFAULT_MODELS_DIR

MATCH_TOLERANCE_SECONDS = 2.0
SIGNAL_KEYS = ("eye_closed", "yawn", "phone_usage", "drinking", "hands_off_wheel", "smoking")
CONDITION_KEYS = ("eye_closed", "yawn_open", "head_turned", "no_face", "phone_usage", "drinking", "hands_off_wheel", "smoking")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Đo độ trễ cảnh báo tại chỗ trên video kịch bản có mốc thời gian đã biết")
    parser.add_argument("--scenario", default=str(EDGE_ROOT / "data" / "demo" / "scenario.json"))
    parser.add_argument("--video", default=None)
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--precisions", default="fp32,int8")
    parser.add_argument("--realtime", action="store_true", help="Phát khung theo đúng tốc độ video để đo thời gian thực")
    parser.add_argument("--output", default=str(EDGE_ROOT / "reports" / "alert_latency.json"))
    return parser.parse_args(argv)


def percentile(values, q):
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 3)


def run_scenario(video, models_dir, precision, realtime):
    from edge_client.analyzer import TemporalAnalyzer
    from edge_client.camera import VideoFileSource
    from edge_client.models import ModelBank
    from edge_client.pipeline import Pipeline

    source = VideoFileSource(video)
    bank = ModelBank(models_dir, precision)
    pipeline = Pipeline(bank)
    analyzer = TemporalAnalyzer()
    frames = []
    alerts = []
    events = []
    capture_wall = []
    processing_ms = []
    fps = source.fps
    started = time.perf_counter()
    last_timestamp = 0.0
    try:
        while True:
            if realtime:
                wait = started + len(capture_wall) / fps - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            packet = source.read()
            if packet is None:
                break
            captured = time.perf_counter()
            capture_wall.append(captured - started)
            result = pipeline.process(packet)
            analysis = analyzer.update(packet.timestamp, result.face_detected, result.features, result.probabilities)
            finished = time.perf_counter()
            elapsed_ms = (finished - captured) * 1000.0
            processing_ms.append(elapsed_ms)
            last_timestamp = packet.timestamp
            frames.append(
                {
                    "t": packet.timestamp,
                    "face": result.face_detected,
                    "smoothed": {key: analysis.smoothed.get(key) for key in SIGNAL_KEYS},
                    "conditions": {key: analysis.conditions.get(key, False) for key in CONDITION_KEYS},
                    "yaw": result.features["yaw"] if result.features else None,
                    "pitch": result.features["pitch"] if result.features else None,
                }
            )
            for alert in analysis.alerts:
                alerts.append(
                    {
                        "event_type": alert["event_type"],
                        "level": alert["level"],
                        "t": round(packet.timestamp, 4),
                        "frame": packet.index,
                        "wall_seconds": round(finished - started, 4),
                        "frame_processing_ms": round(elapsed_ms, 2),
                    }
                )
            for event in analysis.events:
                events.append(event_record(event, packet.timestamp))
        for event in analyzer.flush(last_timestamp):
            events.append(event_record(event, last_timestamp))
    finally:
        pipeline.close()
        source.close()
    return {
        "precision": precision,
        "models": {name: {"file": Path(runner.path).name, "precision_used": runner.precision} for name, runner in bank.runners.items()},
        "fps_source": fps,
        "frames": frames,
        "alerts": alerts,
        "events": events,
        "capture_wall": capture_wall,
        "processing_ms": processing_ms,
        "neutral": {"yaw": round(analyzer.neutral_yaw, 2), "pitch": round(analyzer.neutral_pitch, 2)},
        "wall_seconds": time.perf_counter() - started,
    }


def event_record(event, emitted_t):
    return {
        "event_type": event.event_type,
        "level": event.level,
        "confidence": round(event.confidence, 4),
        "started_t": round(event.started_at, 4),
        "emitted_t": round(emitted_t, 4),
        "duration_seconds": round(event.duration_seconds, 3),
    }


def segment_of(scenario, timestamp):
    for segment in scenario["segments"]:
        if segment["start_seconds"] - 1e-6 <= timestamp < segment["end_seconds"] - 1e-6:
            return segment["name"]
    return scenario["segments"][-1]["name"]


def design_expected_seconds(behavior, design, gap_tolerance, frame_period):
    if behavior["event_type"] == "yawning":
        yawns = behavior.get("yawns") or []
        if len(yawns) >= 2:
            return round(yawns[1]["end_seconds"] - frame_period + gap_tolerance - behavior["start_seconds"], 3)
    return design[behavior["event_type"]]["seconds"]


def segment_diagnostics(scenario, run):
    rows = []
    for segment in scenario["segments"]:
        chosen = [frame for frame in run["frames"] if segment["start_seconds"] - 1e-6 <= frame["t"] < segment["end_seconds"] - 1e-6]
        if not chosen:
            continue
        signals = {}
        for key in SIGNAL_KEYS:
            values = [frame["smoothed"][key] for frame in chosen if frame["smoothed"][key] is not None]
            signals[key] = round(float(np.mean(values)), 3) if values else None
        conditions = {key: round(sum(1 for frame in chosen if frame["conditions"][key]) / len(chosen), 3) for key in CONDITION_KEYS}
        yaws = [frame["yaw"] for frame in chosen if frame["yaw"] is not None]
        pitches = [frame["pitch"] for frame in chosen if frame["pitch"] is not None]
        rows.append(
            {
                "segment": segment["name"],
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
                "expected_event": segment["expected_event"],
                "face_detection_rate": round(sum(1 for frame in chosen if frame["face"]) / len(chosen), 3),
                "mean_smoothed_probability": signals,
                "condition_active_ratio": conditions,
                "yaw_median": round(float(np.median(yaws)), 2) if yaws else None,
                "pitch_median": round(float(np.median(pitches)), 2) if pitches else None,
            }
        )
    return rows


def evaluate(scenario, run, settings):
    design = scenario["design_minimum_latency"]
    frame_period = 1.0 / scenario["fps"]
    gap_tolerance = settings["episode_gap_tolerance_seconds"]
    matched_alerts = set()
    matched_events = set()
    behaviors = []
    for behavior in scenario["behaviors"]:
        start = behavior["start_seconds"]
        end = behavior["end_seconds"]
        window_end = end + MATCH_TOLERANCE_SECONDS
        in_window = [
            (index, alert)
            for index, alert in enumerate(run["alerts"])
            if alert["event_type"] == behavior["event_type"] and start - 1e-6 <= alert["t"] <= window_end
        ]
        window_events = [
            (index, event)
            for index, event in enumerate(run["events"])
            if event["event_type"] == behavior["event_type"] and start - 1e-6 <= event["started_t"] <= window_end
        ]
        matched_alerts.update(index for index, _ in in_window)
        matched_events.update(index for index, _ in window_events)
        expected = design_expected_seconds(behavior, design, gap_tolerance, frame_period)
        entry = {
            "name": behavior["name"],
            "event_type": behavior["event_type"],
            "event_label": EVENT_TYPES[behavior["event_type"]],
            "start_seconds": start,
            "end_seconds": end,
            "behavior_duration_seconds": round(end - start, 3),
            "expected_max_level": behavior["expected_max_level"],
            "design_first_level": design[behavior["event_type"]]["level"],
            "design_minimum_latency_seconds": expected,
            "design_rule": design[behavior["event_type"]]["rule"],
            "detected": bool(in_window),
        }
        if in_window:
            first = in_window[0][1]
            start_frame = int(round(start * scenario["fps"]))
            capture_start = run["capture_wall"][start_frame] if start_frame < len(run["capture_wall"]) else None
            entry.update(
                {
                    "first_alert_level": first["level"],
                    "first_alert_t": first["t"],
                    "latency_simulated_seconds": round(first["t"] - start, 3),
                    "latency_over_design_seconds": round(first["t"] - start - expected, 3),
                    "latency_wall_seconds": round(first["wall_seconds"] - capture_start, 3) if capture_start is not None else None,
                    "alert_frame_processing_ms": first["frame_processing_ms"],
                    "max_alert_level": max(alert["level"] for _, alert in in_window),
                    "alert_levels_timeline": [{"level": alert["level"], "t": alert["t"], "latency_simulated_seconds": round(alert["t"] - start, 3)} for _, alert in in_window],
                }
            )
            entry["reached_expected_level"] = entry["max_alert_level"] >= behavior["expected_max_level"]
        else:
            entry.update({"first_alert_level": None, "latency_simulated_seconds": None, "latency_wall_seconds": None, "max_alert_level": 0, "reached_expected_level": False})
        entry["events"] = [event for _, event in window_events]
        behaviors.append(entry)
    unexpected_alerts = []
    for index, alert in enumerate(run["alerts"]):
        if index in matched_alerts:
            continue
        unexpected_alerts.append(dict(alert, segment=segment_of(scenario, alert["t"])))
    unexpected_events = []
    for index, event in enumerate(run["events"]):
        if index in matched_events:
            continue
        unexpected_events.append(dict(event, segment=segment_of(scenario, event["started_t"])))
    return behaviors, unexpected_alerts, unexpected_events


def summarize_run(scenario, run, settings):
    behaviors, unexpected_alerts, unexpected_events = evaluate(scenario, run, settings)
    detected = [item for item in behaviors if item["detected"]]
    return {
        "precision": run["precision"],
        "models": run["models"],
        "realtime_pacing": None,
        "frames": len(run["frames"]),
        "wall_seconds": round(run["wall_seconds"], 3),
        "neutral_pose": run["neutral"],
        "frame_processing_ms": {
            "mean": round(float(np.mean(run["processing_ms"])), 3) if run["processing_ms"] else None,
            "p50": percentile(run["processing_ms"], 50),
            "p95": percentile(run["processing_ms"], 95),
            "max": round(float(np.max(run["processing_ms"])), 3) if run["processing_ms"] else None,
        },
        "summary": {
            "behaviors_total": len(behaviors),
            "behaviors_detected": len(detected),
            "behaviors_reached_expected_level": sum(1 for item in behaviors if item["reached_expected_level"]),
            "unexpected_alerts": len(unexpected_alerts),
            "unexpected_events": len(unexpected_events),
        },
        "behaviors": behaviors,
        "unexpected_alerts": unexpected_alerts,
        "unexpected_events": unexpected_events,
        "segments": segment_diagnostics(scenario, run),
    }


def main(argv=None):
    from dgcore.constants import default_settings_values

    from edge_client.main import setup_logging

    args = parse_args(argv)
    setup_logging()
    scenario_path = Path(args.scenario)
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    video = Path(args.video) if args.video else PROJECT_ROOT / scenario["video"]
    settings = default_settings_values()
    report = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "scenario": str(scenario_path.resolve().relative_to(PROJECT_ROOT).as_posix()) if scenario_path.resolve().is_relative_to(PROJECT_ROOT) else str(scenario_path),
        "video": str(video),
        "method": (
            "Chạy đúng Pipeline (FaceLandmarker chế độ video → ModelBank ONNX) và TemporalAnalyzer của edge client trên scenario.mp4 với ngưỡng mặc định "
            "dgcore.constants.DEFAULT_SETTINGS. Độ trễ mô phỏng = thời điểm (giây mô phỏng = khung/15) của cảnh báo tại chỗ đầu tiên cùng loại trong cửa sổ "
            f"[bắt đầu hành vi, kết thúc + {MATCH_TOLERANCE_SECONDS} giây] trừ mốc bắt đầu trong scenario.json. Độ trễ thực = đồng hồ perf_counter lúc bộ phân tích "
            "phát cảnh báo trừ lúc đọc khung đầu tiên của hành vi, khi phát khung đúng 15 khung/giây như camera thật (--realtime)."
        ),
        "design_note": (
            "Độ trễ tối thiểu theo thiết kế bằng ngưỡng thời gian cấu hình của mức cảnh báo đầu tiên (ví dụ nhắm mắt 1,5 giây mới cảnh báo mức 2); "
            "cộng thêm độ trễ làm mượt xác suất (cửa sổ 1 giây, trung bình phải vượt ngưỡng) và run_every_n_frames của mô hình. "
            "Với ngáp, lần ngáp chỉ được đếm khi đợt há miệng kết thúc quá episode_gap_tolerance_seconds, nên mốc sớm nhất = kết thúc lần ngáp thứ 2 + 0,7 giây."
        ),
        "settings_used": {key: settings[key] for key in sorted(settings)},
        "limitations": scenario.get("limitations", []),
        "runs": {},
    }
    for precision in [item.strip() for item in args.precisions.split(",") if item.strip() in ("fp32", "int8")]:
        run = run_scenario(video, args.models_dir, precision, args.realtime)
        summary = summarize_run(scenario, run, settings)
        summary["realtime_pacing"] = bool(args.realtime)
        report["runs"][precision] = summary
        print(f"[{precision}] {summary['summary']} khung {summary['frames']} trong {summary['wall_seconds']} giây", flush=True)
        for item in summary["behaviors"]:
            print(
                f"  {item['name']:<16} phát hiện={item['detected']} mức đầu={item['first_alert_level']} trễ mô phỏng={item['latency_simulated_seconds']} "
                f"(thiết kế {item['design_minimum_latency_seconds']}) trễ thực={item['latency_wall_seconds']} mức tối đa={item['max_alert_level']}/{item['expected_max_level']}",
                flush=True,
            )
        for alert in summary["unexpected_alerts"]:
            print(f"  NGOÀI KỊCH BẢN: {alert['event_type']} M{alert['level']} t={alert['t']} đoạn {alert['segment']}", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
