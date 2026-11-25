import numpy as np

from common import PALETTE, classification_metrics, read_json, setup_matplotlib, write_json
from data_arrays import aggregate_probabilities
from export_eval import plot_confusion, softmax_np
from onnx_tools import make_session, run_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, PROCESSED_DIR

DMD_DIR = PROCESSED_DIR / "dmd"
CLASSES = ["closed", "open"]
CLASS_LABELS = {"closed": "Nhắm", "open": "Mở"}
EAR_THRESHOLD_KEY = "ear_closed_threshold"


def load_all():
    parts = {key: [] for key in ("x", "labels", "videos", "split")}
    offset = 0
    image_index = []
    for split in ("train", "val", "test"):
        data = np.load(DMD_DIR / "cache" / f"dmd_eye_{split}_64x64.npz", allow_pickle=True)
        parts["x"].append(data["x"])
        image_index.append(data["image_index"] + offset)
        offset += len(data["labels"])
        parts["labels"].append(data["labels"])
        parts["videos"].append(data["videos"])
        parts["split"].append(np.full(len(data["labels"]), split, dtype=object))
    return {
        "x": np.concatenate(parts["x"]).astype(np.float32),
        "image_index": np.concatenate(image_index),
        "labels": np.concatenate(parts["labels"]),
        "videos": np.concatenate(parts["videos"]),
        "split": np.concatenate(parts["split"]),
    }


def ear_baseline(threshold):
    labels, predicted = [], []
    meta = read_json(DMD_DIR / "sessions.json")
    for item in meta["sessions"]:
        data = np.load(DMD_DIR / f"{item['session']}.npz")
        keep = np.isin(data["eye"], (1, 2))
        labels.append(np.where(data["eye"][keep] == 2, 0, 1))
        predicted.append(np.where(data["ear"][keep] < threshold, 0, 1))
    return classification_metrics(np.concatenate(labels), np.concatenate(predicted), CLASSES)


def short(metrics):
    return {
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "closed_recall": metrics["per_class"]["closed"]["recall"],
        "closed_precision": metrics["per_class"]["closed"]["precision"],
        "open_recall": metrics["per_class"]["open"]["recall"],
        "samples": metrics["samples"],
    }


def main():
    from dgcore.constants import default_settings_values

    data = load_all()
    spec = read_json(MODELS_DIR / "eye_state.json")
    results = {}
    for precision in ("fp32", "int8"):
        name = spec.get(f"onnx_{precision}")
        if not name:
            continue
        session = make_session(MODELS_DIR / name, threads=4)
        probabilities = aggregate_probabilities(softmax_np(run_session(session, data["x"], batch_size=512).astype(np.float64)), data["image_index"], len(data["labels"]))
        predicted = probabilities.argmax(axis=1)
        results[precision] = {
            "all_subjects": classification_metrics(data["labels"], predicted, CLASSES, probabilities),
            "by_session": {
                video: short(classification_metrics(data["labels"][data["videos"] == video], predicted[data["videos"] == video], CLASSES))
                for video in sorted(set(data["videos"].tolist()))
            },
        }
        print(f"eye_state {spec['version']} {precision} trên DMD (13 tài xế): {short(results[precision]['all_subjects'])}", flush=True)
    threshold = float(default_settings_values()[EAR_THRESHOLD_KEY])
    baseline = ear_baseline(threshold)
    print(f"EAR < {threshold}: {short(baseline)}", flush=True)
    write_json(METRICS_DIR / "eye_state_external_dmd.json", {
        "name": "eye_state",
        "model_version": spec["version"],
        "dataset": "DMD Drowsiness (Vicomtech) camera rgb_face, 16 phiên, 13 tài xế thật; mô hình KHÔNG huấn luyện trên DMD nên mọi tài xế đều là người chưa thấy",
        "labels": "eyes_state/close → closed, eyes_state/open → open (bỏ opening/closing/undefined); 2 mắt cắt bằng dgcore crop_regions('eye') trên khung gốc, xác suất trung bình 2 mắt",
        "fp32": {"all_subjects": results["fp32"]["all_subjects"], "by_session": results["fp32"]["by_session"]},
        "int8": {"all_subjects": short(results["int8"]["all_subjects"])} if "int8" in results else None,
        "ear_baseline": {"threshold": threshold, **short(baseline)},
    })
    plt = setup_matplotlib()
    plot_confusion(plt, results["fp32"]["all_subjects"]["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn eye_state {spec['version']}\nDMD, 13 tài xế thật chưa thấy", FIGURES_DIR / "eye_state_confusion_dmd.png")


if __name__ == "__main__":
    main()
