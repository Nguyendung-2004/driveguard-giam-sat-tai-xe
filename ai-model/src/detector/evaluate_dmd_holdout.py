import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import onnxruntime as ort

from common import METRICS_DIR, MODELS_DIR, PROJECT_ROOT, RAW, load_json, read_image, save_json

sys.path.insert(0, str(PROJECT_ROOT))

from dgcore.detection import decode_yolov8, prepare_detection_input

HOLDOUT_CSV = RAW / "det_dmd" / "holdout_frames.csv"
SIGNAL_THRESHOLDS = {"phone": 0.4, "drink": 0.4, "cigarette": 0.6}


def detect(session, spec, image):
    tensor, info = prepare_detection_input(image, spec)
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    return decode_yolov8(output, spec, info, image.shape)


def evaluate(model_path, spec, rows):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    per_action = defaultdict(lambda: {"frames": 0, "hit": 0, "false_object": 0})
    for row in rows:
        detections = detect(session, spec, read_image(RAW / row["path"]))
        best = defaultdict(float)
        for detection in detections:
            best[detection["class_name"]] = max(best[detection["class_name"]], detection["confidence"])
        fired = {name for name, value in best.items() if value >= SIGNAL_THRESHOLDS.get(name, 0.5)}
        entry = per_action[row["action"]]
        entry["frames"] += 1
        expected = row["expected"]
        if expected and expected in fired:
            entry["hit"] += 1
        if fired - ({expected} if expected else set()):
            entry["false_object"] += 1
    output = {}
    for action, entry in sorted(per_action.items()):
        output[action] = {**entry, "hit_rate": round(entry["hit"] / entry["frames"], 4), "false_object_rate": round(entry["false_object"] / entry["frames"], 4)}
    groups = {
        "phonecall": [a for a in output if "phonecall" in a],
        "texting": [a for a in output if "texting" in a],
        "drinking": [a for a in output if a.endswith("drinking")],
        "negatives": [a for a in output if not any(k in a for k in ("phonecall", "texting", "drinking"))],
    }
    summary = {}
    for name, actions in groups.items():
        frames = sum(output[a]["frames"] for a in actions)
        summary[name] = {
            "frames": frames,
            "hit_rate": round(sum(output[a]["hit"] for a in actions) / max(1, frames), 4) if name != "negatives" else None,
            "false_object_rate": round(sum(output[a]["false_object"] for a in actions) / max(1, frames), 4),
        }
    return {"by_action": output, "summary": summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="nhan=duong_dan.onnx")
    parser.add_argument("--out", default=str(METRICS_DIR / "dms_objects_dmd_holdout.json"))
    args = parser.parse_args()
    spec = load_json(MODELS_DIR / "dms_objects.json")
    rows = list(csv.DictReader(open(HOLDOUT_CSV, encoding="utf-8")))
    split = load_json(RAW / "det_dmd" / "subject_split.json")
    result = {
        "dataset": "DMD Distraction, camera mặt, tài xế giữ riêng (không có trong train/val/test của detector)",
        "holdout_subjects": split["holdout"],
        "labels": "nhãn hành động người gán của DMD (không phải box): khung gọi điện/nhắn tin mong đợi phone, uống nước mong đợi drink; các hành động còn lại là mẫu âm",
        "signal_thresholds": SIGNAL_THRESHOLDS,
        "models": {},
    }
    for item in args.models:
        name, path = item.split("=", 1)
        result["models"][name] = evaluate(Path(path), spec, rows)
        print(name, result["models"][name]["summary"], flush=True)
    save_json(Path(args.out), result)


if __name__ == "__main__":
    main()
