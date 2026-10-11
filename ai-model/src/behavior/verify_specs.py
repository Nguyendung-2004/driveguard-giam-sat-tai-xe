import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np
import onnxruntime as ort

AI_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = AI_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dgcore.face_geometry import FaceLandmarker, crop_regions
from dgcore.preprocess import load_model_specs, prepare_batch, signal_probabilities, softmax

MODELS_DIR = AI_ROOT / "models"
METRICS_DIR = AI_ROOT / "reports" / "metrics"
PROCESSED_DIR = AI_ROOT / "data" / "processed"
RAW_ROOTS = {
    "behavior": AI_ROOT / "data" / "raw" / "statefarm",
    "smoking": AI_ROOT / "data" / "raw",
}
TOLERANCE = 0.0015
BATCH = 64


def read_frame(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def make_session(path):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 6
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def evaluate(spec, limit=None):
    import json

    name = spec["name"]
    meta = json.loads((PROCESSED_DIR / name / "split_meta.json").read_text(encoding="utf-8"))
    paths = meta["paths"]["test"]
    labels = np.load(PROCESSED_DIR / name / "test_labels.npy")
    if limit:
        paths, labels = paths[:limit], labels[:limit]
    sessions = {"fp32": make_session(Path(spec["_dir"]) / spec["onnx_fp32"])}
    if spec.get("onnx_int8"):
        sessions["int8"] = make_session(Path(spec["_dir"]) / spec["onnx_int8"])
    needs_face = spec["input_crop"] != "full_frame"
    landmarker = FaceLandmarker(static_image_mode=True) if needs_face else None
    predictions = {key: [] for key in sessions}
    kept_labels = []
    skipped = 0
    pending_arrays, pending_counts = [], []
    signal_example = None

    def flush():
        nonlocal signal_example
        if not pending_arrays:
            return
        batch = np.concatenate(pending_arrays, axis=0)
        for key, session in sessions.items():
            logits = session.run([spec["output_name"]], {spec["input_name"]: batch})[0]
            probabilities = softmax(logits)
            offset = 0
            for count in pending_counts:
                averaged = probabilities[offset:offset + count].mean(axis=0)
                offset += count
                predictions[key].append(int(np.argmax(averaged)))
                if signal_example is None:
                    signal_example = signal_probabilities(averaged, spec)
        pending_arrays.clear()
        pending_counts.clear()

    for relative, label in zip(paths, labels):
        frame = read_frame(RAW_ROOTS[name] / relative)
        observation = landmarker.detect(frame) if needs_face else None
        crops = crop_regions(frame, observation, spec["input_crop"])
        if not crops:
            skipped += 1
            continue
        pending_arrays.append(prepare_batch(crops, spec))
        pending_counts.append(len(crops))
        kept_labels.append(int(label))
        if sum(pending_counts) >= BATCH:
            flush()
    flush()
    if landmarker:
        landmarker.close()
    kept_labels = np.asarray(kept_labels)
    accuracies = {key: float((np.asarray(values) == kept_labels).mean()) for key, values in predictions.items()}
    return accuracies, len(kept_labels), skipped, signal_example


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=["behavior", "smoking"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import json

    specs = load_model_specs(MODELS_DIR)
    all_ok = True
    for name in args.names:
        if name not in specs:
            print(f"[{name}] KHÔNG tìm thấy đặc tả trong {MODELS_DIR}")
            all_ok = False
            continue
        spec = specs[name]
        metrics = json.loads((METRICS_DIR / f"{name}.json").read_text(encoding="utf-8"))
        accuracies, evaluated, skipped, signal_example = evaluate(spec, args.limit)
        expected = {"fp32": metrics["test"]["accuracy"]}
        if spec.get("onnx_int8") and metrics.get("test_int8"):
            expected["int8"] = metrics["test_int8"]["accuracy"]
        print(f"[{name}] input_crop={spec['input_crop']} kiến trúc={spec['architecture']} ảnh test đánh giá={evaluated} bị loại (không thấy khuôn mặt)={skipped}")
        print(f"[{name}] ví dụ xác suất tín hiệu: {signal_example}")
        for key, accuracy in accuracies.items():
            reference = expected.get(key)
            if args.limit or reference is None:
                print(f"[{name}] {key}: accuracy={accuracy:.4f}")
                continue
            matched = abs(accuracy - reference) <= TOLERANCE
            all_ok = all_ok and matched
            print(f"[{name}] {key}: accuracy pipeline dgcore={accuracy:.4f} | metrics={reference:.4f} -> {'KHỚP' if matched else 'LỆCH'}")
    print("KẾT QUẢ: " + ("TẤT CẢ KHỚP" if all_ok else "CÓ SAI LỆCH"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
