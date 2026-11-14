import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

from common import read_json, write_json
from eye_v2_common import SOURCES, V2_DIR
from paths import AI_MODEL_DIR, METRICS_DIR, MODELS_DIR


def verify_crops(spec, sessions, frame, grayscale, reported, limit):
    from dgcore.preprocess import prepare_batch, signal_probabilities, softmax

    if limit:
        frame = frame.iloc[:limit]
    correct = {key: 0 for key in sessions}
    closed_signal = {key: 0 for key in sessions}
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    started = time.time()
    for row in frame.itertuples(index=False):
        image = cv2.imread(str(AI_MODEL_DIR / row.path), flag)
        batch = prepare_batch([image], spec)
        for key, session in sessions.items():
            probabilities = softmax(session.run([spec["output_name"]], {spec["input_name"]: batch})[0]).mean(axis=0)
            signals = signal_probabilities(probabilities, spec)
            predicted = int(np.argmax(probabilities))
            correct[key] += int(predicted == int(row.label_index))
            closed_signal[key] += int((signals["eye_closed"] > 0.5) == (predicted == 0))
    evaluated = len(frame)
    accuracy = {key: round(correct[key] / max(1, evaluated), 6) for key in sessions}
    return {
        "evaluated": int(evaluated),
        "accuracy": accuracy,
        "signal_consistency": {key: round(closed_signal[key] / max(1, evaluated), 6) for key in sessions},
        "reported_accuracy_fp32": reported["fp32"],
        "reported_accuracy_int8": reported.get("int8"),
        "difference_fp32_points": round((accuracy["fp32"] - reported["fp32"]) * 100, 4),
        "difference_int8_points": round((accuracy["int8"] - reported["int8"]) * 100, 4) if "int8" in accuracy and reported.get("int8") is not None else None,
        "seconds": round(time.time() - started, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    from dgcore.face_geometry import FaceLandmarker
    from dgcore.preprocess import load_model_specs
    from verify_specs import verify

    specs = load_model_specs(MODELS_DIR)
    spec = specs["eye_state"]
    print("Đặc tả nạp được:", ", ".join(sorted(specs)), "| eye_state version", spec["version"], flush=True)
    directory = Path(spec["_dir"])
    sessions = {"fp32": ort.InferenceSession(str(directory / spec["onnx_fp32"]), providers=["CPUExecutionProvider"])}
    if spec.get("onnx_int8"):
        sessions["int8"] = ort.InferenceSession(str(directory / spec["onnx_int8"]), providers=["CPUExecutionProvider"])
    metrics = read_json(METRICS_DIR / "eye_state.json")
    with FaceLandmarker(static_image_mode=True) as landmarker:
        coe = verify("eye_state", spec, landmarker, args.limit)
    result = {
        "name": "eye_state",
        "version": spec["version"],
        "spec_loaded_with": "dgcore.preprocess.load_model_specs(ai-model/models)",
        "closed_open_eyes": coe,
    }
    mrl = pd.read_csv(V2_DIR / "manifest_mrl.csv")
    ezra = pd.read_csv(V2_DIR / "manifest_ezra.csv")
    for source, frame, grayscale in (("mrl", mrl, True), ("ezra", ezra, False)):
        test = frame[frame["split"] == "test"].reset_index(drop=True)
        reported = {"fp32": metrics["test_by_source_fp32"][source]["accuracy"]}
        if "int8" in sessions:
            reported["int8"] = metrics["test_by_source_int8"][source]["accuracy"]
        entry = verify_crops(spec, sessions, test, grayscale, reported, args.limit)
        entry["pipeline"] = "đọc ảnh vùng mắt gốc → dgcore.preprocess.prepare_batch → onnxruntime → softmax → signal_probabilities (không FaceMesh vì ảnh đã là vùng mắt)"
        result[source] = entry
        print(f"[{source}] {entry['evaluated']} ảnh | " + " | ".join(f"{k}: {v:.4f}" for k, v in entry["accuracy"].items()) + f" | báo cáo fp32 {reported['fp32']:.4f}", flush=True)
    if not args.limit:
        write_json(METRICS_DIR / "eye_state_verify.json", result)


if __name__ == "__main__":
    main()
