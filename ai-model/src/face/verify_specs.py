import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

from common import manifest_path, read_json, resolve, write_json
from paths import METRICS_DIR, MODELS_DIR


def open_session(directory, filename):
    if not filename:
        return None
    return ort.InferenceSession(str(directory / filename), providers=["CPUExecutionProvider"])


def verify(name, spec, landmarker, limit):
    from dgcore.face_geometry import crop_regions
    from dgcore.preprocess import prepare_batch, signal_probabilities, softmax

    directory = Path(spec["_dir"])
    sessions = {"fp32": open_session(directory, spec["onnx_fp32"]), "int8": open_session(directory, spec.get("onnx_int8"))}
    sessions = {key: value for key, value in sessions.items() if value is not None}
    manifest = pd.read_csv(manifest_path(name))
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if limit:
        test = test.iloc[:limit]
    classes = spec["classes"]
    correct = {key: 0 for key in sessions}
    signal_agreement = {key: 0 for key in sessions}
    evaluated = 0
    no_face = []
    started = time.time()
    for row in test.itertuples(index=False):
        frame = cv2.imread(str(resolve(row.raw_path)), cv2.IMREAD_COLOR)
        observation = landmarker.detect(frame)
        crops = crop_regions(frame, observation, spec["input_crop"])
        if not crops:
            no_face.append(row.uid)
            continue
        batch = prepare_batch(crops, spec)
        evaluated += 1
        for key, session in sessions.items():
            logits = session.run([spec["output_name"]], {spec["input_name"]: batch})[0]
            probabilities = softmax(logits).mean(axis=0)
            signals = signal_probabilities(probabilities, spec)
            predicted = int(np.argmax(probabilities))
            correct[key] += int(predicted == int(row.label_index))
            signal_name = next(iter(spec["class_to_signal"].values()))
            positive = classes[predicted] in spec["class_to_signal"]
            signal_agreement[key] += int((signals[signal_name] > 0.5) == positive or abs(signals[signal_name] - 0.5) < 1e-9)
    reported = read_json(METRICS_DIR / f"{name}.json")
    reference = reported.get("verify_reference", {"accuracy": reported["accuracy"], "int8_accuracy": reported["int8_test_metrics"]["accuracy"]})
    accuracy = {key: round(correct[key] / max(1, evaluated), 6) for key in sessions}
    result = {
        "name": name,
        "pipeline": "FaceLandmarker(static_image_mode=True) → crop_regions → prepare_batch → onnxruntime → softmax → trung bình vùng cắt → signal_probabilities",
        "spec": {key: spec[key] for key in ("architecture", "input_crop", "input_size", "color", "onnx_fp32", "onnx_int8", "classes", "class_to_signal")},
        "test_images_in_manifest": int(len(test)),
        "evaluated": evaluated,
        "no_face_now": len(no_face),
        "no_face_uids": no_face[:50],
        "accuracy": accuracy,
        "signal_consistency": {key: round(signal_agreement[key] / max(1, evaluated), 6) for key in sessions},
        "reported_accuracy_fp32": reference["accuracy"],
        "reported_accuracy_int8": reference["int8_accuracy"],
        "reported_source": reference.get("source", "metrics chính"),
        "difference_fp32_points": round((accuracy.get("fp32", 0.0) - reference["accuracy"]) * 100, 4),
        "difference_int8_points": round((accuracy["int8"] - reference["int8_accuracy"]) * 100, 4) if "int8" in accuracy else None,
        "seconds": round(time.time() - started, 1),
    }
    if not limit:
        write_json(METRICS_DIR / f"{name}_verify.json", result)
    print(
        f"[{name}] ảnh test {len(test)}, đánh giá {evaluated}, không thấy mặt {len(no_face)} | "
        + " | ".join(f"{key}: acc {value:.4f}" for key, value in accuracy.items())
        + f" | báo cáo fp32 {reference['accuracy']:.4f}, int8 {reference['int8_accuracy']:.4f}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=["eye_state", "yawn"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    from dgcore.face_geometry import FaceLandmarker
    from dgcore.preprocess import load_model_specs

    specs = load_model_specs(MODELS_DIR)
    print("Đặc tả nạp được:", ", ".join(sorted(specs)))
    with FaceLandmarker(static_image_mode=True) as landmarker:
        for name in args.names:
            if name not in specs:
                print(f"Không tìm thấy đặc tả {name}")
                continue
            verify(name, specs[name], landmarker, args.limit)


if __name__ == "__main__":
    main()
