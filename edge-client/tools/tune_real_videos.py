import argparse
import copy
import importlib.util
import itertools
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EDGE_ROOT.parent
for candidate in (str(EDGE_ROOT), str(PROJECT_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import numpy as np

from dgcore.constants import default_settings_values
from dgcore.detection import NEAR_FACE_REGION, box_in_regions, near_face_signal, signal_region_boxes
from dgcore.face_geometry import face_box
from edge_client import analyzer as analyzer_module
from edge_client.analyzer import TemporalAnalyzer

DEFAULT_GROUND_TRUTH = EDGE_ROOT / "data" / "real_videos" / "ground_truth.json"
DEFAULT_OUTPUT = EDGE_ROOT / "reports" / "real_eval_tuning.json"
EVAL_TOOL_PATH = Path(__file__).resolve().parent / "eval_real_videos.py"

FALSE_WEIGHT_BY_LEVEL = {1: 0.5, 2: 1.0, 3: 1.0}
FALSE_ALERT_PENALTY = 0.10
NO_FACE_RECALL_WEIGHT = 0.05
MIN_IMPROVEMENT = 0.005
DETECTOR_CLASS_TO_SIGNAL = {"phone": "phone_usage", "cigarette": "smoking", "drink": "drinking"}
REGION_NAMES = ("face", "face_wide", "driver_zone")
BEHAVIOR_SIGNAL_SETS = {"all": None, "hands_off_only": ("hands_off_wheel",), "no_phone": ("hands_off_wheel", "drinking")}
BEHAVIOR_MODEL_SIGNALS = {"hands_off_only": "behavior=hands_off_wheel", "no_phone": "behavior=hands_off_wheel,drinking"}
FACE_CROP_SLOTS = ("smoking", "eye_state", "yawn")


def objective_text(penalty):
    return (
        f"J = recall tổng hành vi − {penalty:g} × cảnh báo giả có trọng số/phút + {NO_FACE_RECALL_WEIGHT:g} × recall no_face; "
        "cảnh báo giả = đơn vị false_units của eval_real_videos.py (đợt giả + phần ngoài nhãn ≥ 2 giây), trọng số mức 1 = 0,5, mức 2–3 = 1 (tính cả no_face). "
        f"Dò tọa độ: chỉ đổi giá trị khi J tăng ≥ {MIN_IMPROVEMENT:g}, nếu bằng nhau giữ giá trị hiện tại."
    )


def load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_real_videos_for_tuning", EVAL_TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_payload(payload):
    for frame in payload["frames"]:
        points = frame.get("points")
        if points is None:
            frame["regions"] = None
            frame["face_size"] = None
        else:
            points = np.asarray(points, dtype=np.float32)
            frame["regions"] = {name: signal_region_boxes(points, name) for name in REGION_NAMES}
            frame["face_size"] = float(face_box(points, 1.0)[2])
        frame.pop("points", None)
    return payload


def load_caches(cache_dir, clips):
    payloads = {}
    for clip in clips:
        path = Path(cache_dir) / f"{Path(clip['file']).stem}.pkl"
        with open(path, "rb") as handle:
            payloads[clip["file"]] = prepare_payload(pickle.load(handle))
    return payloads


def base_config():
    return {
        "precision": "fp32",
        "eye_state": "v2",
        "yawn": "v2",
        "behavior": "off",
        "smoking": False,
        "detector": True,
        "crop_source": "small",
        "detector_conf": 0.25,
        "detector_every_n": 4,
        "region_phone": "any",
        "region_cigarette": "face_wide",
        "region_drink": "any",
        "no_face_phone": "skip",
        "no_face_cigarette": "skip",
        "no_face_drink": "skip",
        "near_face_block": False,
        "max_box_face_ratio": {},
        "require_driver": False,
        "pose_ignore_max": None,
        "settings": {},
    }


def model_keys(config):
    precision = config["precision"]
    suffix = ":full" if config.get("crop_source") == "full" else ""
    keys = {}
    if config["eye_state"]:
        keys["eye_state"] = f"eye_state_{config['eye_state']}:{precision}{suffix}"
    if config["yawn"]:
        keys["yawn"] = f"yawn_{config['yawn']}:{precision}{suffix}"
    if config["behavior"] != "off":
        keys["behavior"] = f"behavior:{precision}"
    if config["smoking"]:
        keys["smoking"] = f"smoking:{precision}{suffix}"
    if config["detector"]:
        keys["dms_objects"] = f"dms_objects:{precision}"
    return keys


def detector_probabilities(held, frame, config):
    conf = float(config["detector_conf"])
    signals = {signal: 0.0 for signal in DETECTOR_CLASS_TO_SIGNAL.values()}
    near = {near_face_signal(signal): 0.0 for signal in DETECTOR_CLASS_TO_SIGNAL.values()}
    regions = frame["regions"]
    for class_name, confidence, box in held:
        if confidence < conf:
            continue
        signal = DETECTOR_CLASS_TO_SIGNAL[class_name]
        size_limit = config.get("max_box_face_ratio", {}).get(class_name)
        face_size = frame.get("face_size")
        if size_limit and face_size and max(box[2] - box[0], box[3] - box[1]) / max(face_size, 1e-6) > float(size_limit):
            continue
        region = config[f"region_{class_name}"]
        accepted = region == "any"
        if not accepted:
            if regions is None:
                accepted = config[f"no_face_{class_name}"] == "any"
            else:
                accepted = box_in_regions(box, regions[region])
        if accepted:
            signals[signal] = max(signals[signal], confidence)
        if regions is not None and box_in_regions(box, regions[NEAR_FACE_REGION]):
            key = near_face_signal(signal)
            near[key] = max(near[key], confidence)
    if config.get("near_face_block"):
        signals.update(near)
    return signals


def replay_clip(clip, payload, config, eval_module):
    keys = model_keys(config)
    settings = default_settings_values()
    settings.update(config["settings"])
    previous_limit = analyzer_module.EYE_POSE_IGNORE_MAX_SECONDS
    analyzer_module.EYE_POSE_IGNORE_MAX_SECONDS = config.get("pose_ignore_max")
    try:
        analyzer = TemporalAnalyzer(settings=settings, require_driver_for_objects=bool(config.get("require_driver")))
        recorder = eval_module.ClipRecorder(timeline_step=0)
        frames = payload["frames"]
        behavior_allowed = BEHAVIOR_SIGNAL_SETS.get(config["behavior"])
        detector_key = keys.get("dms_objects")
        every_n = int(config["detector_every_n"])
        classification_slots = [(slot, keys[slot]) for slot in ("behavior", "smoking", "eye_state", "yawn") if slot in keys]
        last_t = None
        for index, frame in enumerate(frames):
            probabilities = {}
            models = frame["models"]
            for slot, key in classification_slots:
                signals = models.get(key)
                if not signals:
                    continue
                for signal, value in signals.items():
                    if slot == "behavior" and behavior_allowed is not None and signal not in behavior_allowed:
                        continue
                    if value > probabilities.get(signal, -1.0):
                        probabilities[signal] = value
            if detector_key:
                held = frames[index - index % every_n]["models"][detector_key]
                for signal, value in detector_probabilities(held, frame, config).items():
                    probabilities[signal] = max(probabilities.get(signal, 0.0), value)
            result = analyzer.update(frame["t"], frame["face"], frame["features"], probabilities, snapshot=None)
            recorder.on_result(result, analyzer)
            last_t = frame["t"]
        if last_t is not None:
            recorder.on_flush(analyzer.flush(last_t), last_t)
        recorder.finish()
    finally:
        analyzer_module.EYE_POSE_IGNORE_MAX_SECONDS = previous_limit
    return eval_module.score_clip(clip, recorder.alerts, recorder.intervals if recorder.has_telemetry else None, recorder.events, float(clip["duration"]))


def estimated_model_ms(config, payloads):
    keys = model_keys(config)
    total = 0.0
    count = 0
    for payload in payloads.values():
        frames = len(payload["frames"])
        face_ratio = sum(1 for frame in payload["frames"] if frame["face"]) / max(1, frames)
        clip_ms = 0.0
        for slot, key in keys.items():
            timing = payload["timing_ms"].get(key) or 0.0
            every = payload["run_every_n"].get(key, 1)
            if slot == "dms_objects":
                clip_ms += timing / int(config["detector_every_n"])
            else:
                clip_ms += timing / every * (1.0 if slot == "behavior" else face_ratio)
        total += clip_ms * frames
        count += frames
    return round(total / max(1, count), 2)


def summarize_scores(scores, eval_module, penalty):
    summary = eval_module.aggregate(scores)
    minutes = summary["duration_seconds"] / 60.0
    weighted_false = 0.0
    false_by_level = {1: 0, 2: 0, 3: 0}
    for score in scores:
        for unit in score["false_units"]:
            level = max(1, min(3, int(unit["level"])))
            false_by_level[level] += 1
            weighted_false += FALSE_WEIGHT_BY_LEVEL[level]
    behavior = summary["behavior_total"]
    no_face = summary["by_type"]["no_face"]
    objective = (behavior["recall"] or 0.0) - penalty * weighted_false / minutes + NO_FACE_RECALL_WEIGHT * (no_face["recall"] or 0.0)
    compact_types = {
        event_type: {key: row[key] for key in ("segments", "detected", "recall", "latency_mean_seconds", "alerts", "alerts_false", "false_outside_parts", "precision", "false_alerts_per_minute", "false_seconds_per_minute")}
        for event_type, row in summary["by_type"].items()
    }
    return {
        "objective": round(objective, 4),
        "behavior_recall": behavior["recall"],
        "behavior_recall_ci95": behavior["recall_ci95"],
        "behavior_precision": behavior["precision"],
        "behavior_precision_ci95": behavior["precision_ci95"],
        "behavior_false_per_minute": behavior["false_alerts_per_minute"],
        "behavior_false_seconds_per_minute": behavior["false_seconds_per_minute"],
        "weighted_false_per_minute": round(weighted_false / minutes, 3),
        "false_units_by_level": false_by_level,
        "no_face_recall": no_face["recall"],
        "no_face_false": no_face["false_total"],
        "by_type": compact_types,
        "behavior_total": {key: behavior[key] for key in ("segments", "detected", "recall", "alerts", "alerts_correct", "alerts_false", "false_outside_parts", "precision", "false_alerts_per_minute", "false_seconds_per_minute", "latency_mean_seconds")},
    }


def evaluate(config, clips, payloads, eval_module, penalty=None):
    penalty = FALSE_ALERT_PENALTY if penalty is None else penalty
    scores = [replay_clip(clip, payloads[clip["file"]], config, eval_module) for clip in clips]
    metrics = summarize_scores(scores, eval_module, penalty)
    metrics["estimated_model_ms_per_frame"] = estimated_model_ms(config, {clip["file"]: payloads[clip["file"]] for clip in clips})
    return metrics


MODEL_GRID = {
    "precision": ["fp32", "int8"],
    "eye_state": ["v2", "v1"],
    "yawn": ["v2", "v1"],
    "behavior": ["off", "all", "hands_off_only", "no_phone"],
    "smoking": [False, True],
    "detector": [True, False],
    "crop_source": ["small", "full"],
}

PARAMETER_GRID = {
    "detector_conf": [0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
    "detector_every_n": [2, 4],
    "region_phone": ["any", "face_wide", "driver_zone"],
    "region_cigarette": ["face_wide", "face", "driver_zone", "any"],
    "region_drink": ["any", "face_wide", "driver_zone"],
    "no_face_phone": ["skip", "any"],
    "no_face_cigarette": ["skip", "any"],
    "no_face_drink": ["skip", "any"],
    "near_face_block": [False, True],
    "pose_ignore_max": [None, 2.0, 3.0, 5.0],
    "settings.smoothing_window_seconds": [0.5, 1.0, 1.5, 2.0],
    "settings.episode_gap_tolerance_seconds": [0.7, 1.0, 1.5, 2.0],
    "settings.eye_closed_prob_threshold": [0.5, 0.6, 0.7, 0.8, 0.9],
    "settings.eye_closed_seconds_level2": [1.0, 1.5, 2.0],
    "settings.eye_closed_seconds_level3": [2.5, 3.0, 4.0],
    "settings.perclos_level1": [0.15, 0.2, 0.25, 0.3],
    "settings.perclos_level2": [0.3, 0.4, 0.5],
    "settings.eye_closed_max_pitch_down_deg": [0.0, 8.0, 12.0, 15.0, 20.0],
    "settings.eye_closed_max_yaw_deg": [0.0, 20.0, 30.0, 40.0],
    "settings.yawn_prob_threshold": [0.6, 0.7, 0.8, 0.9],
    "settings.head_yaw_threshold_deg": [20.0, 25.0, 30.0, 35.0],
    "settings.head_pitch_threshold_deg": [15.0, 20.0, 25.0],
    "settings.head_turn_seconds_level1": [1.0, 1.5, 2.0, 3.0],
    "settings.calibration_max_abs_yaw_deg": [10.0, 15.0, 20.0],
    "settings.calibration_max_abs_pitch_deg": [10.0, 15.0, 20.0],
    "settings.phone_prob_threshold": [0.3, 0.4, 0.5, 0.6],
    "settings.phone_seconds_level2": [1.0, 1.5, 2.0, 3.0],
    "settings.smoking_prob_threshold": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    "settings.smoking_seconds_level1": [1.0, 2.0, 3.0],
    "settings.hands_off_prob_threshold": [0.5, 0.6, 0.7, 0.8, 0.9],
    "settings.hands_off_seconds_level2": [2.0, 3.0, 4.0],
    "settings.drinking_prob_threshold": [0.3, 0.4, 0.5, 0.6],
    "settings.drinking_seconds_level1": [1.0, 2.0, 3.0],
    "settings.no_face_seconds_level1": [2.0, 3.0, 5.0],
    "settings.no_face_seconds_level2": [6.0, 10.0],
}


def get_value(config, name):
    if name.startswith("settings."):
        key = name.split(".", 1)[1]
        return config["settings"].get(key, default_settings_values()[key])
    return config[name]


def set_value(config, name, value):
    updated = copy.deepcopy(config)
    if name.startswith("settings."):
        key = name.split(".", 1)[1]
        if value == default_settings_values()[key]:
            updated["settings"].pop(key, None)
        else:
            updated["settings"][key] = value
    else:
        updated[name] = value
    return updated


def run_search(clips, payloads, eval_module, max_passes, log, penalty):
    history = []
    cache = {}

    def trial(stage, config, note=""):
        signature = json.dumps(config, sort_keys=True)
        if signature not in cache:
            cache[signature] = evaluate(config, clips, payloads, eval_module, penalty)
            history.append({"index": len(history), "stage": stage, "note": note, "config": copy.deepcopy(config), "metrics": cache[signature]})
        return cache[signature]

    current = base_config()
    baseline = trial("0_mac_dinh_truoc_khi_do", current, "Mặc định hiện hành trước khi dò (cấu hình E) trên mã analyzer mới")
    log(f"Mặc định hiện tại: J={baseline['objective']} recall={baseline['behavior_recall']} precision={baseline['behavior_precision']} giả/phút={baseline['behavior_false_per_minute']}")
    names = list(MODEL_GRID)
    combos = []
    for values in itertools.product(*(MODEL_GRID[name] for name in names)):
        config = copy.deepcopy(current)
        config.update(dict(zip(names, values)))
        metrics = trial("1_to_hop_mo_hinh", config, "Tổ hợp bật/tắt mô hình với ngưỡng mặc định")
        combos.append((metrics["objective"], config))
    combos.sort(key=lambda item: -item[0])
    log("Top 5 tổ hợp mô hình: " + " | ".join(f"J={score} {json.dumps({name: config[name] for name in names}, ensure_ascii=False)}" for score, config in combos[:5]))
    current = copy.deepcopy(combos[0][1])
    current_score = trial("2_do_toa_do", current)["objective"]
    grid = dict(PARAMETER_GRID)
    grid.update(MODEL_GRID)
    for pass_index in range(max_passes):
        changed = False
        for name, values in grid.items():
            present = get_value(current, name)
            best_value, best_score = present, current_score
            for value in values:
                if value == present:
                    continue
                candidate = set_value(current, name, value)
                score = trial(f"2_do_toa_do_luot_{pass_index + 1}", candidate, f"{name} = {value}")["objective"]
                if score >= best_score + MIN_IMPROVEMENT - 1e-9:
                    best_value, best_score = value, score
            if best_value != present:
                log(f"  lượt {pass_index + 1}: {name} {present} → {best_value}, J {current_score} → {best_score}")
                current = set_value(current, name, best_value)
                current_score = best_score
                changed = True
        if not changed:
            break
    return history, current, baseline


def sensitivity(best, clips, payloads, eval_module, penalty):
    rows = []
    reference = evaluate(best, clips, payloads, eval_module, penalty)
    grid = dict(PARAMETER_GRID)
    grid.update(MODEL_GRID)
    for name, values in grid.items():
        present = get_value(best, name)
        for value in values:
            if value == present:
                continue
            metrics = evaluate(set_value(best, name, value), clips, payloads, eval_module, penalty)
            if abs(metrics["objective"] - reference["objective"]) >= MIN_IMPROVEMENT:
                rows.append({"parameter": name, "value": value, "objective": metrics["objective"], "delta": round(metrics["objective"] - reference["objective"], 4), "recall": metrics["behavior_recall"], "precision": metrics["behavior_precision"], "false_per_minute": metrics["behavior_false_per_minute"]})
    rows.sort(key=lambda item: item["delta"])
    return rows


def fold_worker(arguments):
    ground_truth_path, cache_dir, splits, held_group, max_passes, penalty = arguments
    ground_truth = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    clips = [clip for clip in ground_truth["clips"] if clip.get("split") in splits]
    eval_module = load_eval_module()
    payloads = load_caches(cache_dir, clips)
    train = [clip for clip in clips if clip.get("group") != held_group]
    held = [clip for clip in clips if clip.get("group") == held_group]
    _, best, baseline = run_search(train, payloads, eval_module, max_passes, lambda text: None, penalty)
    held_scores = [replay_clip(clip, payloads[clip["file"]], best, eval_module) for clip in held]
    baseline_scores = [replay_clip(clip, payloads[clip["file"]], base_config(), eval_module) for clip in held]
    return {"held_group": held_group, "held_clips": [clip["file"] for clip in held], "chosen_config": best, "held_scores": held_scores, "baseline_scores": baseline_scores}


def group_cross_validation(ground_truth_path, cache_dir, splits, clips, max_passes, penalty, workers, log):
    groups = sorted({clip.get("group") for clip in clips})
    arguments = [(str(ground_truth_path), str(cache_dir), tuple(splits), group, max_passes, penalty) for group in groups]
    folds = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fold in pool.map(fold_worker, arguments):
            log(f"  xong nhóm giữ lại {fold['held_group']} ({len(fold['held_clips'])} clip)")
            folds.append(fold)
    eval_module = load_eval_module()
    held_scores = [score for fold in folds for score in fold["held_scores"]]
    baseline_scores = [score for fold in folds for score in fold["baseline_scores"]]
    pooled = summarize_scores(held_scores, eval_module, penalty)
    pooled_baseline = summarize_scores(baseline_scores, eval_module, penalty)
    choice_counts = {}
    for fold in folds:
        for name in list(MODEL_GRID) + ["region_phone", "region_cigarette", "region_drink", "no_face_cigarette", "near_face_block", "pose_ignore_max"]:
            key = f"{name}={fold['chosen_config'][name]}"
            choice_counts[key] = choice_counts.get(key, 0) + 1
    return {
        "method": "Kiểm định chéo giữ lại một nhóm người: với mỗi nhóm, chạy lại TOÀN BỘ quy trình dò (tổ hợp mô hình + dò tọa độ) trên các nhóm còn lại, rồi chấm cấu hình chọn được trên nhóm bị giữ lại; gộp kết quả các nhóm giữ lại. Ước lượng này đo độ tổng quát của QUY TRÌNH dò chứ không phải của một cấu hình cố định.",
        "groups": groups,
        "pooled_held_out": pooled,
        "pooled_held_out_current_defaults": pooled_baseline,
        "choice_counts": dict(sorted(choice_counts.items())),
        "folds": [{"held_group": fold["held_group"], "held_clips": fold["held_clips"], "chosen_config": fold["chosen_config"], "held_metrics": summarize_scores(fold["held_scores"], eval_module, penalty)} for fold in folds],
    }


def edge_arguments(config):
    disabled = [name for name, enabled in (("behavior", config["behavior"] != "off"), ("smoking", config["smoking"]), ("dms_objects", config["detector"])) if not enabled]
    arguments = ["--precision", config["precision"], "--disable-models", ",".join(disabled) if disabled else "none"]
    if config["behavior"] in BEHAVIOR_MODEL_SIGNALS:
        arguments += ["--model-signals", BEHAVIOR_MODEL_SIGNALS[config["behavior"]]]
    arguments.append("--full-res-crops" if config["crop_source"] == "full" else "--no-full-res-crops")
    return arguments


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Dò tổ hợp mô hình và ngưỡng trên dữ liệu phát triển (val + dev) bằng cách phát lại đầu ra mô hình đã lưu qua TemporalAnalyzer thật; không bao giờ dùng test")
    parser.add_argument("--ground-truth", default=str(DEFAULT_GROUND_TRUTH))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--split", default="val,dev")
    parser.add_argument("--max-passes", type=int, default=3)
    parser.add_argument("--evaluate-json", default=None, help="Chỉ chấm một cấu hình (JSON) thay vì dò")
    parser.add_argument("--false-penalty", type=float, default=FALSE_ALERT_PENALTY, help="Hệ số phạt cảnh báo giả có trọng số mỗi phút trong hàm mục tiêu")
    parser.add_argument("--group-cv", action="store_true", help="Thêm kiểm định chéo giữ lại một nhóm người (chạy lại toàn bộ quy trình dò cho mỗi nhóm)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--round-name", default="vong_1")
    parser.add_argument("--round-note", default="")
    parser.add_argument("--append", action="store_true", help="Ghi nối vòng vào tệp lịch sử có sẵn")
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    splits = tuple(item.strip() for item in args.split.split(",") if item.strip())
    if "test" in splits:
        print("Từ chối: không được dò trên split test", flush=True)
        return 2
    ground_truth_path = Path(args.ground_truth).resolve()
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    clips = [clip for clip in ground_truth["clips"] if clip.get("split") in splits]
    eval_module = load_eval_module()
    started = time.perf_counter()
    payloads = load_caches(args.cache_dir, clips)
    print(f"Đã nạp đầu ra lưu sẵn của {len(payloads)} clip ({time.perf_counter() - started:.1f} giây)", flush=True)
    penalty = float(args.false_penalty)
    if args.evaluate_json:
        config = base_config()
        override = json.loads(Path(args.evaluate_json).read_text(encoding="utf-8")) if Path(args.evaluate_json).is_file() else json.loads(args.evaluate_json)
        settings = override.pop("settings", {})
        config.update(override)
        config["settings"].update(settings)
        print(json.dumps(evaluate(config, clips, payloads, eval_module, penalty), ensure_ascii=False, indent=1), flush=True)
        return 0
    log = lambda text: print(text, flush=True)
    history, best, baseline = run_search(clips, payloads, eval_module, args.max_passes, log, penalty)
    best_metrics = evaluate(best, clips, payloads, eval_module, penalty)
    log(f"Tốt nhất: J={best_metrics['objective']} recall={best_metrics['behavior_recall']} precision={best_metrics['behavior_precision']} giả/phút={best_metrics['behavior_false_per_minute']}")
    log(json.dumps(best, ensure_ascii=False))
    per_split = {split: evaluate(best, [clip for clip in clips if clip.get("split") == split], payloads, eval_module, penalty) for split in splits}
    baseline_per_split = {split: evaluate(base_config(), [clip for clip in clips if clip.get("split") == split], payloads, eval_module, penalty) for split in splits}
    log("Độ nhạy quanh cấu hình tốt nhất...")
    sensitivity_rows = sensitivity(best, clips, payloads, eval_module, penalty)
    round_report = {
        "round": args.round_name,
        "note": args.round_note,
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "false_alert_penalty": penalty,
        "splits": list(splits),
        "clips": [clip["file"] for clip in clips],
        "method": "Chạy Face Mesh + mọi biến thể mô hình (behavior, smoking, eye_state v1/v2, yawn v1/v2 với vùng cắt từ khung thu nhỏ và từ khung gốc, dms_objects mỗi khung; FP32 và INT8) MỘT lần trên từng clip bằng tools/cache_real_video_outputs.py; mỗi cấu hình được phát lại qua đúng edge_client.analyzer.TemporalAnalyzer và chấm bằng score_clip/aggregate của tools/eval_real_videos.py. Vùng tín hiệu và vùng gần mặt tính bằng dgcore.detection.signal_region_boxes / box_in_regions như khi chạy thật.",
        "objective": objective_text(penalty),
        "trials": len(history),
        "baseline_current_defaults": {"config": base_config(), "metrics": baseline, "per_split": baseline_per_split},
        "best": {"config": best, "metrics": best_metrics, "per_split": per_split, "edge_arguments": edge_arguments(best)},
        "sensitivity": sensitivity_rows,
        "history": history,
    }
    if args.group_cv:
        log(f"Kiểm định chéo theo nhóm ({args.workers} tiến trình)...")
        round_report["group_cv"] = group_cross_validation(ground_truth_path, args.cache_dir, splits, clips, args.max_passes, penalty, args.workers, log)
        pooled = round_report["group_cv"]["pooled_held_out"]
        log(f"Gộp nhóm giữ lại: recall={pooled['behavior_recall']} precision={pooled['behavior_precision']} giả/phút={pooled['behavior_false_per_minute']}")
    round_report["wall_seconds"] = round(time.perf_counter() - started, 1)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"description": "Lịch sử dò tổ hợp mô hình và ngưỡng edge client trên dữ liệu phát triển của bộ video thật (không dùng test)", "rounds": []}
    if args.append and output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        report.setdefault("rounds", [])
    report["rounds"] = [item for item in report["rounds"] if item.get("round") != args.round_name] + [round_report]
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Đã ghi {output} ({len(history)} thử nghiệm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
