import json
from pathlib import Path

import cv2
import numpy as np


def prepare_array(crop_bgr, input_size, color, mean, std):
    width, height = int(input_size[0]), int(input_size[1])
    if color == "gray":
        image = crop_bgr if crop_bgr.ndim == 2 else cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        array = image.astype(np.float32)[None, :, :] / 255.0
    elif color == "rgb":
        image = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2RGB) if crop_bgr.ndim == 2 else cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        array = image.astype(np.float32).transpose(2, 0, 1) / 255.0
    else:
        raise ValueError(f"Hệ màu không hợp lệ: {color}")
    mean_array = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std_array = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    return (array - mean_array) / std_array


def prepare_batch(crops_bgr, spec):
    arrays = [prepare_array(crop, spec["input_size"], spec["color"], spec["mean"], spec["std"]) for crop in crops_bgr]
    return np.stack(arrays, axis=0).astype(np.float32)


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def signal_probabilities(probabilities, spec):
    result = {}
    for index, class_name in enumerate(spec["classes"]):
        signal = spec.get("class_to_signal", {}).get(class_name)
        if signal:
            result[signal] = result.get(signal, 0.0) + float(probabilities[index])
    return result


def load_model_specs(models_dir, tasks=("classification",)):
    specs = {}
    for path in sorted(Path(models_dir).glob("*.json")):
        if path.name.startswith("_"):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            spec = json.load(handle)
        if spec.get("task") not in tasks:
            continue
        spec["_dir"] = str(path.parent)
        specs[spec["name"]] = spec
    return specs
