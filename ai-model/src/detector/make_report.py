import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASS_LABELS_VI, CLASSES, FIGURES_DIR, METRICS_DIR, PROCESSED, load_json, save_json

RUNS_DIR = PROCESSED / "runs"
DATASET = PROCESSED / "dataset"
EVAL_FILE = {"path": METRICS_DIR / "dms_objects_eval_raw.json"}

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

ARCH_LABELS = {"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo11s": "YOLO11s"}
SOURCE_LABELS = {
    "kien": "DMS_dataset (người gán)",
    "kien_human": "DMS_dataset – chỉ nhãn người",
    "manuka_phone": "Manuka điện thoại (người gán)",
    "manuka_phone_human": "Manuka điện thoại – chỉ nhãn người",
    "anyway": "AnywayLabs (nhãn giả)",
    "vibrant": "vibrantturtle (nhãn giả)",
    "smoking_web": "Ảnh web hút thuốc (nhãn giả)",
    "manuka_neg": "Manuka mặt không vật thể",
    "kien_human_only": "DMS_dataset – chỉ nhãn người",
}


def style_axes(axis):
    axis.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color(AXIS)
    axis.tick_params(colors=INK_SECONDARY, labelsize=9)
    axis.yaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def base_figure(width, height, columns=1):
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    figure, axes = plt.subplots(1, columns, figsize=(width, height), dpi=150)
    figure.patch.set_facecolor(SURFACE)
    return figure, axes


def count_params(weights):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    return int(sum(p.numel() for p in model.model.parameters()))


def torch_cpu_ms(weights, runs=30):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(str(weights))
    image = np.full((640, 640, 3), 114, dtype=np.uint8)
    for _ in range(3):
        model.predict(image, imgsz=640, device="cpu", verbose=False)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(image, imgsz=640, device="cpu", verbose=False)
        times.append((time.perf_counter() - start) * 1000)
    return round(float(np.median(times)), 2)


def onnx_cpu_ms(runs, rounds=60):
    import shutil

    import onnxruntime as ort
    from ultralytics import YOLO

    onnx_dir = PROCESSED / "export" / "comparison_onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for run in runs:
        copied = onnx_dir / f"{run}.pt"
        shutil.copyfile(RUNS_DIR / run / "weights" / "best.pt", copied)
        paths[run] = Path(YOLO(str(copied)).export(format="onnx", opset=17, imgsz=640, dynamic=False, simplify=True, nms=False, device="cpu"))
    tensor = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    result = {run: {} for run in runs}
    for threads in [1, 4]:
        sessions = {}
        for run in runs:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            sessions[run] = ort.InferenceSession(str(paths[run]), options, providers=["CPUExecutionProvider"])
            for _ in range(5):
                sessions[run].run(None, {"images": tensor})
        times = {run: [] for run in runs}
        for _ in range(rounds):
            for run in runs:
                start = time.perf_counter()
                sessions[run].run(None, {"images": tensor})
                times[run].append((time.perf_counter() - start) * 1000)
        for run in runs:
            result[run][f"cpu_ms_onnxruntime_{threads}_thread"] = round(float(np.median(times[run])), 2)
    return result


def read_results(run):
    path = RUNS_DIR / run / "results.csv"
    rows = []
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({k.strip(): float(v) for k, v in row.items() if v not in ("", None)})
    restarts = [index for index, row in enumerate(rows) if int(row["epoch"]) == 1]
    return rows[restarts[-1]:] if restarts else rows


def comparison(runs, selected):
    eval_raw = load_json(EVAL_FILE["path"])
    onnx_timing = onnx_cpu_ms(runs)
    table = []
    for run in runs:
        weights = RUNS_DIR / run / "weights" / "best.pt"
        results = read_results(run)
        best_index = int(np.argmax([r["metrics/mAP50-95(B)"] for r in results]))
        done = load_json(RUNS_DIR / run / "_done.json")
        entry = {
            "architecture": run,
            "parameters": count_params(weights),
            "epochs_run": len(results),
            "best_epoch": int(results[best_index]["epoch"]),
            "train_seconds": done.get("seconds"),
            "val": eval_raw[run]["val_all"],
            "test": eval_raw[run].get("test_all"),
            "cpu_ms_pytorch_4_threads": torch_cpu_ms(weights),
        }
        entry.update(onnx_timing[run])
        table.append(entry)
    best_val = max(c["val"]["map50_95"] for c in table)
    tied = [c for c in table if best_val - c["val"]["map50_95"] <= 0.005]
    rule_choice = min(tied, key=lambda c: c["cpu_ms_onnxruntime_1_thread"])["architecture"]
    payload = {
        "selection_rule": "Chọn kiến trúc có mAP50-95 trên tập val (gộp mọi nguồn) cao nhất; nếu các kiến trúc cách mức cao nhất ≤ 0,005 thì chọn kiến trúc suy luận CPU nhanh nhất (ONNX Runtime 1 luồng — đường triển khai trên edge; PyTorch chỉ để tham khảo vì dao động mạnh khi máy bận)",
        "selected": selected,
        "rule_choice": rule_choice,
        "val_map50_95_best": best_val,
        "tied_within_0_005": [c["architecture"] for c in tied],
        "candidates": table,
        "note": "GPU dùng chung với tác vụ huấn luyện khác nên thời gian huấn luyện bị kéo dài; ms CPU đo trên ảnh 640×640 không gồm NMS: PyTorch 4 luồng qua model.predict và ONNX Runtime (opset 17, không NMS) 1/4 luồng, các mô hình chạy xen kẽ 60 vòng lấy trung vị. yolov8n có 4 dòng thừa đầu results.csv từ lần chạy cache=ram bị hủy, đã bỏ khi đọc",
    }
    save_json(METRICS_DIR / "dms_objects_comparison.json", payload)
    return payload


def plot_comparison(payload):
    figure, axes = base_figure(10, 4.2, columns=2)
    labels = [ARCH_LABELS.get(c["architecture"], c["architecture"]) for c in payload["candidates"]]
    x = np.arange(len(labels))
    width = 0.36
    for axis, split, title in [(axes[0], "val", "Tập val (dùng để chọn mô hình)"), (axes[1], "test", "Tập test (gộp mọi nguồn)")]:
        style_axes(axis)
        for index, (metric, name) in enumerate([("map50", "mAP50"), ("map50_95", "mAP50-95")]):
            values = [c[split][metric] if c.get(split) else 0 for c in payload["candidates"]]
            bars = axis.bar(x + (index - 0.5) * (width + 0.02), values, width, color=SERIES[index], label=name, edgecolor=SURFACE, linewidth=1)
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=8, color=INK_SECONDARY)
        axis.set_xticks(x, labels)
        axis.set_ylim(0, 1.0)
        axis.set_title(title, fontsize=11, color=INK, loc="left")
        axis.set_ylabel("Giá trị", color=INK_SECONDARY, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncols=2)
    figure.suptitle("So sánh kiến trúc detector dms_objects (imgsz 640)", fontsize=12, color=INK, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "dms_objects_comparison.png", facecolor=SURFACE)
    plt.close(figure)


PER_SOURCE_ORDER = [
    ("kien_human", "DMS_dataset\n(nhãn người)"),
    ("manuka_phone_human", "Manuka điện thoại\n(nhãn người)"),
    ("anyway", "AnywayLabs\n(nhãn giả)"),
    ("vibrant", "vibrantturtle\n(nhãn giả)"),
    ("smoking_web", "Ảnh web hút thuốc\n(nhãn giả)"),
]


def plot_per_source(selected_eval):
    available = selected_eval["test_per_source"]
    chosen = [(key, label) for key, label in PER_SOURCE_ORDER if key in available]
    sources = [key for key, _ in chosen]
    figure, axis = base_figure(10, 4.6)
    style_axes(axis)
    x = np.arange(len(sources))
    width = 0.26
    for index, name in enumerate(CLASSES):
        values = []
        for source in sources:
            entry = available[source]
            instances = entry.get("instances_per_class", {}).get(name)
            per_class = entry["per_class"]
            if instances == 0 or name not in per_class:
                values.append(np.nan)
            else:
                values.append(per_class[name]["map50"])
        positions = x + (index - 1) * (width + 0.02)
        bars = axis.bar(positions, np.nan_to_num(values), width, color=SERIES[index], label=CLASS_LABELS_VI[name], edgecolor=SURFACE, linewidth=1)
        for position, value in zip(positions, values):
            if np.isnan(value):
                axis.text(position, 0.01, "–", ha="center", va="bottom", fontsize=8, color=MUTED)
            else:
                axis.text(position, value + 0.01, f"{value:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7, color=INK_SECONDARY)
    axis.set_xticks(x, [label for _, label in chosen], fontsize=8)
    axis.set_ylim(0, 1.18)
    axis.set_yticks(np.arange(0, 1.01, 0.2))
    axis.set_ylabel("mAP50 trên test", color=INK_SECONDARY, fontsize=9)
    axis.set_title("mAP50 từng lớp theo nguồn dữ liệu (mô hình được chọn, “–” = nguồn không có lớp đó)", fontsize=11, color=INK, loc="left")
    axis.legend(frameon=False, fontsize=9, loc="upper center", ncols=3)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "dms_objects_per_source.png", facecolor=SURFACE)
    plt.close(figure)


def plot_curves(runs):
    figure, axes = base_figure(10, 4.0, columns=2)
    for axis in axes:
        style_axes(axis)
    for index, run in enumerate(runs):
        rows = read_results(run)
        epochs = [r["epoch"] for r in rows]
        label = ARCH_LABELS.get(run, run)
        axes[0].plot(epochs, [r["metrics/mAP50-95(B)"] for r in rows], color=SERIES[index], linewidth=2, label=label)
        axes[1].plot(epochs, [r["val/box_loss"] for r in rows], color=SERIES[index], linewidth=2, label=label)
    axes[0].set_title("mAP50-95 trên val theo epoch", fontsize=11, color=INK, loc="left")
    axes[1].set_title("Box loss trên val theo epoch", fontsize=11, color=INK, loc="left")
    for axis in axes:
        axis.set_xlabel("Epoch", color=INK_SECONDARY, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "dms_objects_training_curves.png", facecolor=SURFACE)
    plt.close(figure)


def final_metrics(selected, payload):
    eval_raw = load_json(EVAL_FILE["path"])[selected]
    split_summary = load_json(DATASET / "split_summary.json")
    report = {
        "name": "dms_objects",
        "architecture": selected,
        "classes": CLASSES,
        "val_all": eval_raw["val_all"],
        "test_all": eval_raw["test_all"],
        "test_per_source": eval_raw["test_per_source"],
        "test_region_image": eval_raw["test_region_image"],
        "test_negative_false_alarm": eval_raw["test_negative_false_alarm"],
        "val_region_image": eval_raw["val_region_image"],
        "dataset": split_summary,
        "comparison_file": "reports/metrics/dms_objects_comparison.json",
        "pseudo_label_quality": "reports/metrics/dms_objects_pseudo_quality.json",
        "pseudo_label_audit": "reports/metrics/dms_objects_pseudo_audit.json",
        "selection_rule": payload["selection_rule"],
    }
    save_json(METRICS_DIR / "dms_objects.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["yolov8n", "yolo11n", "yolo11s"])
    parser.add_argument("--selected", required=True)
    parser.add_argument("--eval-file", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    global FIGURES_DIR, METRICS_DIR
    if args.eval_file:
        EVAL_FILE["path"] = Path(args.eval_file).resolve()
    if args.smoke:
        FIGURES_DIR = PROCESSED / "export" / "smoke_report"
        METRICS_DIR = PROCESSED / "export" / "smoke_report"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = comparison(args.runs, args.selected)
    plot_comparison(payload)
    plot_curves(args.runs)
    selected_eval = load_json(EVAL_FILE["path"])[args.selected]
    plot_per_source(selected_eval)
    final_metrics(args.selected, payload)
    print("Hoàn tất báo cáo", flush=True)


if __name__ == "__main__":
    sys.exit(main())
