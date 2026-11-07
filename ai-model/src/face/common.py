import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from paths import AI_MODEL_DIR, PROCESSED_DIR, TASKS


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def task_dir(task):
    return PROCESSED_DIR / task


def manifest_path(task):
    return task_dir(task) / "manifest.csv"


def runs_dir(task, crop):
    return task_dir(task) / "runs" / crop


def load_manifest(task, only_detected=True):
    frame = pd.read_csv(manifest_path(task))
    if only_detected:
        frame = frame[frame["face_detected"] == 1].reset_index(drop=True)
    return frame


def crop_spec(task, crop):
    return TASKS[task]["crops"][crop]


def crop_columns(task, crop):
    if crop == "eye":
        return ["crop_eye_left", "crop_eye_right"]
    return [f"crop_{crop}"]


def resolve(relative):
    return AI_MODEL_DIR / relative


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def classification_metrics(y_true, y_pred, classes, y_score=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    count = len(classes)
    matrix = np.zeros((count, count), dtype=int)
    for truth, prediction in zip(y_true, y_pred):
        matrix[truth, prediction] += 1
    total = matrix.sum()
    per_class = {}
    for index, name in enumerate(classes):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp
        tn = total - tp - fp - fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        per_class[name] = {
            "precision": round(float(precision), 6),
            "recall": round(float(recall), 6),
            "f1": round(float(f1), 6),
            "specificity": round(float(specificity), 6),
            "support": int(matrix[index, :].sum()),
        }
    result = {
        "accuracy": round(float(np.trace(matrix) / total), 6) if total else 0.0,
        "precision_macro": round(float(np.mean([per_class[c]["precision"] for c in classes])), 6),
        "recall_macro": round(float(np.mean([per_class[c]["recall"] for c in classes])), 6),
        "f1_macro": round(float(np.mean([per_class[c]["f1"] for c in classes])), 6),
        "specificity_macro": round(float(np.mean([per_class[c]["specificity"] for c in classes])), 6),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": {"rows": "thực tế", "columns": "dự đoán", "order": list(classes)},
        "samples": int(total),
    }
    if y_score is not None and count == 2 and len(set(y_true.tolist())) == 2:
        from sklearn.metrics import roc_auc_score

        result["roc_auc"] = round(float(roc_auc_score(y_true, np.asarray(y_score)[:, 1] if np.asarray(y_score).ndim == 2 else y_score)), 6)
    return result


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 150
    return plt


PALETTE = ["#1f5fae", "#d9822b", "#2e8b57", "#b03a48", "#6b5b95", "#5f6b73", "#8c6d31", "#2b8a9e"]
