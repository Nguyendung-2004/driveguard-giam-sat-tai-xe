import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from common import classification_metrics, read_json, runs_dir, write_json
from models import ARCHITECTURES
from onnx_tools import make_session, run_session
from paths import METRICS_DIR, MODELS_DIR, MRL_RAW_DIR, SEED

SENSORS = {"01": "RealSense SR300 640x480", "02": "IDS Imaging 1280x1024", "03": "Aptina 752x480"}


def parse_name(path):
    parts = path.stem.split("_")
    return {"subject": parts[0], "glasses": int(parts[3]), "eye_state": int(parts[4]), "reflections": int(parts[5]), "lighting": int(parts[6]), "sensor": parts[7]}


def softmax_np(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def load_arrays(spec, max_images):
    from dgcore.preprocess import prepare_array

    cache = MRL_RAW_DIR / f"cache_{spec['input_size'][0]}x{spec['input_size'][1]}_{max_images}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        return {key: data[key] for key in data.files}
    files = sorted((MRL_RAW_DIR / "images").rglob("*.png"))
    if max_images and len(files) > max_images:
        rng = np.random.default_rng(SEED)
        files = [files[i] for i in np.sort(rng.choice(len(files), size=max_images, replace=False))]
    arrays, labels, subjects, glasses, sensors = [], [], [], [], []
    for path in files:
        info = parse_name(path)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        arrays.append(prepare_array(image, spec["input_size"], spec["color"], spec["mean"], spec["std"]))
        labels.append(0 if info["eye_state"] == 0 else 1)
        subjects.append(info["subject"])
        glasses.append(info["glasses"])
        sensors.append(info["sensor"])
    payload = {
        "x": np.stack(arrays).astype(np.float32),
        "labels": np.asarray(labels),
        "subjects": np.asarray(subjects),
        "glasses": np.asarray(glasses),
        "sensors": np.asarray(sensors),
    }
    np.savez(cache, **payload)
    return payload


def summarize(labels, probabilities, classes):
    metrics = classification_metrics(labels, probabilities.argmax(axis=1), classes, probabilities)
    metrics.pop("confusion_matrix_labels", None)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()
    spec = read_json(MODELS_DIR / "eye_state.json")
    classes = spec["classes"]
    data = load_arrays(spec, args.max_images)
    labels = data["labels"]
    results = []
    crop = spec["input_crop"]
    for arch in ARCHITECTURES:
        run = runs_dir("eye_state", crop) / arch
        fp32_path = run / f"eye_state_{arch}_fp32.onnx"
        if not fp32_path.exists():
            continue
        entry = {"arch": arch, "selected": arch == spec["architecture"]}
        for precision in ("fp32", "int8"):
            path = run / f"eye_state_{arch}_{precision}.onnx"
            if not path.exists():
                continue
            probabilities = softmax_np(run_session(make_session(path, threads=6), data["x"], batch_size=512).astype(np.float64))
            entry[precision] = summarize(labels, probabilities, classes)
            if precision == "fp32" and entry["selected"]:
                entry["fp32_by_glasses"] = {str(value): summarize(labels[data["glasses"] == value], probabilities[data["glasses"] == value], classes)["accuracy"] for value in np.unique(data["glasses"])}
                entry["fp32_by_sensor"] = {SENSORS.get(str(value), str(value)): summarize(labels[data["sensors"] == value], probabilities[data["sensors"] == value], classes)["accuracy"] for value in np.unique(data["sensors"])}
        print(f"MRL {arch}: fp32 acc {entry['fp32']['accuracy']:.4f} f1 {entry['fp32']['f1_macro']:.4f}" + (f" | int8 acc {entry['int8']['accuracy']:.4f}" if "int8" in entry else ""), flush=True)
        results.append(entry)
    report = {
        "name": "eye_state",
        "external_dataset": "MRL Eye Dataset (mrlEyes_2018_01, http://mrl.cs.vsb.cz/eyedataset)",
        "images": int(len(labels)),
        "class_counts": {"closed": int((labels == 0).sum()), "open": int((labels == 1).sum())},
        "subjects": int(len(np.unique(data["subjects"]))),
        "protocol": "Kiểm thử chéo dataset, không huấn luyện/tinh chỉnh trên MRL. Ảnh MRL là vùng mắt hồng ngoại cắt sẵn (cắt sát mắt theo cách của tác giả dataset), KHÔNG cắt bằng dgcore.face_geometry.crop_regions vì không có ảnh khuôn mặt gốc; chỉ áp dụng prepare_array. Cách cắt, miền ảnh (IR, độ phân giải thấp) và từng mắt đơn lẻ khác với pipeline triển khai nên đây là đánh giá khả năng tổng quát hóa, không thay thế tập test chính.",
        "label_mapping": "eye_state 0 → closed, 1 → open (theo tên file)",
        "architectures": results,
    }
    write_json(METRICS_DIR / "eye_state_external_mrl.json", report)


if __name__ == "__main__":
    main()
