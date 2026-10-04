import argparse
import shutil
from datetime import datetime

import numpy as np
import torch

from common import (
    PALETTE,
    classification_metrics,
    crop_spec,
    read_json,
    runs_dir,
    setup_matplotlib,
    task_dir,
    write_json,
)
from data_arrays import aggregate_probabilities, class_names, load_split_arrays
from models import ARCHITECTURE_LABELS, ARCHITECTURES, build_model, count_parameters
from onnx_tools import QUANT_CONFIGS, benchmark, export_onnx, make_session, quantize_int8, run_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, SEED, TASKS

INT8_MAX_DROP = 0.02
SELECTION_TOLERANCE = 0.003
CROP_MARGIN = 0.01
CALIBRATION_SAMPLES = 1024
CROP_LABELS = {"eye": "vùng mắt", "mouth": "vùng miệng", "face": "toàn khuôn mặt"}


def softmax_np(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def image_metrics(logits, arrays, classes):
    probabilities = aggregate_probabilities(softmax_np(logits.astype(np.float64)), arrays["image_index"], len(arrays["labels"]))
    return classification_metrics(arrays["labels"], probabilities.argmax(axis=1), classes, probabilities), probabilities


def file_mb(path):
    return round(path.stat().st_size / (1024 * 1024), 4)


def evaluate_arch(task, crop, arch, val, test, crops_per_frame, force):
    classes = class_names(task)
    spec = crop_spec(task, crop)
    run = runs_dir(task, crop) / arch
    summary = read_json(run / "train_summary.json")
    cached = run / "eval_summary.json"
    if cached.exists() and not force:
        return read_json(cached)
    model = build_model(arch, len(classes), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    fp32_path = run / f"{task}_{arch}_fp32.onnx"
    export_onnx(model, 1, spec["input_size"], fp32_path)
    fp32 = make_session(fp32_path, threads=4)
    sample = test["x"][:64]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(sample)).numpy()
    onnx_logits = fp32.run(["logits"], {"input": sample})[0]
    max_abs_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    val_logits = run_session(fp32, val["x"])
    test_logits = run_session(fp32, test["x"])
    val_fp32, _ = image_metrics(val_logits, val, classes)
    test_fp32, test_probabilities = image_metrics(test_logits, test, classes)
    test_crop_fp32 = classification_metrics(test["labels"][test["image_index"]], test_logits.argmax(axis=1), classes)
    rng = np.random.default_rng(SEED)
    calibration_index = rng.choice(len(val["x"]), size=min(CALIBRATION_SAMPLES, len(val["x"])), replace=False)
    calibration_x = val["x"][np.sort(calibration_index)]
    attempts = []
    chosen = None
    for config in QUANT_CONFIGS:
        candidate = run / f"{task}_{arch}_int8_{config['name']}.onnx"
        excluded = quantize_int8(fp32_path, candidate, calibration_x, config)
        session = make_session(candidate, threads=4)
        val_int8, _ = image_metrics(run_session(session, val["x"]), val, classes)
        drop = val_fp32["accuracy"] - val_int8["accuracy"]
        attempts.append({"config": config["name"], "excluded_nodes": excluded, "val_accuracy": val_int8["accuracy"], "val_accuracy_drop": round(drop, 6), "path": candidate})
        if drop <= INT8_MAX_DROP:
            chosen = attempts[-1]
            break
    passed = chosen is not None
    if chosen is None:
        chosen = min(attempts, key=lambda item: item["val_accuracy_drop"])
    int8_path = run / f"{task}_{arch}_int8.onnx"
    shutil.copyfile(chosen["path"], int8_path)
    for attempt in attempts:
        if attempt["path"] != int8_path and attempt["path"].exists():
            attempt["path"].unlink()
        attempt["path"] = attempt["path"].name
    int8 = make_session(int8_path, threads=4)
    test_int8_logits = run_session(int8, test["x"])
    test_int8, test_int8_probabilities = image_metrics(test_int8_logits, test, classes)
    frame_sample = test["x"][:crops_per_frame]
    fp32_ms, fp32_ms_mean = benchmark(make_session(fp32_path, threads=1), frame_sample)
    int8_ms, int8_ms_mean = benchmark(make_session(int8_path, threads=1), frame_sample)
    np.savez(
        run / "onnx_predictions.npz",
        test_uids=test["uids"],
        test_labels=test["labels"],
        test_fp32=test_probabilities,
        test_int8=test_int8_probabilities,
        val_uids=val["uids"],
        val_labels=val["labels"],
        val_fp32=aggregate_probabilities(softmax_np(val_logits.astype(np.float64)), val["image_index"], len(val["labels"])),
    )
    result = {
        "task": task,
        "crop": crop,
        "arch": arch,
        "arch_label": ARCHITECTURE_LABELS[arch],
        "parameters": count_parameters(model),
        "best_epoch": summary["best_epoch"],
        "epochs_run": summary["epochs_run"],
        "train_seconds": summary["train_seconds"],
        "batch_size": summary["batch_size"],
        "learning_rate": summary["learning_rate"],
        "onnx_vs_torch_max_abs_diff": max_abs_diff,
        "val_fp32": val_fp32,
        "test_fp32": test_fp32,
        "test_fp32_per_crop": test_crop_fp32,
        "test_int8": test_int8,
        "int8_config": chosen["config"],
        "int8_meets_threshold_on_val": passed,
        "int8_attempts": attempts,
        "fp32_mb": file_mb(fp32_path),
        "int8_mb": file_mb(int8_path),
        "crops_per_frame": crops_per_frame,
        "cpu_threads": 1,
        "fp32_ms_per_frame_median": round(fp32_ms, 4),
        "fp32_ms_per_frame_mean": round(fp32_ms_mean, 4),
        "int8_ms_per_frame_median": round(int8_ms, 4),
        "int8_ms_per_frame_mean": round(int8_ms_mean, 4),
        "fp32_ms_per_crop_median": round(fp32_ms / crops_per_frame, 4),
        "int8_ms_per_crop_median": round(int8_ms / crops_per_frame, 4),
        "history": summary["history"],
    }
    write_json(cached, result)
    print(
        f"{task}/{crop}/{arch}: val_f1 {val_fp32['f1_macro']:.4f} test_acc fp32 {test_fp32['accuracy']:.4f} int8 {test_int8['accuracy']:.4f} "
        f"({chosen['config']}) diff {max_abs_diff:.2e} ms {fp32_ms:.3f}/{int8_ms:.3f}",
        flush=True,
    )
    return result


def deploy_ms(item):
    return item["int8_ms_per_frame_median"] if item["int8_meets_threshold_on_val"] else item["fp32_ms_per_frame_median"]


def select_best(results):
    best_f1 = max(item["val_fp32"]["f1_macro"] for item in results)
    contenders = [item for item in results if item["val_fp32"]["f1_macro"] >= best_f1 - SELECTION_TOLERANCE]
    return min(contenders, key=lambda item: (not item["int8_meets_threshold_on_val"], deploy_ms(item)))


def compact(item):
    return {
        "arch": item["arch"],
        "arch_label": item["arch_label"],
        "crop": item["crop"],
        "parameters": item["parameters"],
        "best_epoch": item["best_epoch"],
        "epochs_run": item["epochs_run"],
        "train_seconds": item["train_seconds"],
        "val": {key: item["val_fp32"][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "test_fp32": {key: item["test_fp32"][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "specificity_macro", "roc_auc") if key in item["test_fp32"]},
        "test_fp32_per_class": item["test_fp32"]["per_class"],
        "test_int8": {key: item["test_int8"][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "fp32_mb": item["fp32_mb"],
        "int8_mb": item["int8_mb"],
        "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"],
        "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
        "fp32_ms_per_crop_median": item["fp32_ms_per_crop_median"],
        "onnx_vs_torch_max_abs_diff": item["onnx_vs_torch_max_abs_diff"],
    }


def plot_confusion(plt, matrix, classes, labels, title, path):
    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    axis.imshow(matrix, cmap="Blues")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            share = matrix[row, column] / max(1, matrix[row].sum())
            color = "white" if matrix[row, column] > matrix.max() * 0.55 else "#1b1b1b"
            axis.text(column, row, f"{matrix[row, column]}\n({share:.1%})", ha="center", va="center", color=color, fontsize=10)
    axis.set_xticks(range(len(classes)), [labels[c] for c in classes])
    axis.set_yticks(range(len(classes)), [labels[c] for c in classes])
    axis.set_xlabel("Nhãn dự đoán")
    axis.set_ylabel("Nhãn thực tế")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_curves(plt, results, task, path):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for index, item in enumerate(results):
        history = item["history"]
        epochs = [record["epoch"] for record in history]
        color = PALETTE[index % len(PALETTE)]
        label = f"{item['arch_label']} ({CROP_LABELS[item['crop']]})"
        axes[0].plot(epochs, [record["train_loss"] for record in history], color=color, linestyle="--", linewidth=1.2)
        axes[0].plot(epochs, [record["val_loss"] for record in history], color=color, linewidth=1.6, label=label)
        axes[1].plot(epochs, [record["train_accuracy"] for record in history], color=color, linestyle="--", linewidth=1.2)
        axes[1].plot(epochs, [record["val_accuracy"] for record in history], color=color, linewidth=1.6, label=label)
        axes[2].plot(epochs, [record["val_f1_macro"] for record in history], color=color, linewidth=1.6, label=label)
        axes[2].axvline(item["best_epoch"], color=color, linewidth=0.8, linestyle=":")
    axes[0].set_title("Hàm mất mát (nét đứt: huấn luyện, nét liền: kiểm định)")
    axes[1].set_title("Độ chính xác (nét đứt: huấn luyện, nét liền: kiểm định)")
    axes[2].set_title("F1 macro trên tập kiểm định (chấm: epoch tốt nhất)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(color="#e3e3e3", linewidth=0.6)
    axes[2].legend(fontsize=8, loc="lower right")
    figure.suptitle(f"Đường cong huấn luyện mô hình {task}")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_comparison(plt, results, task, path):
    labels = [f"{item['arch_label']}\n{CROP_LABELS[item['crop']]}" for item in results]
    positions = np.arange(len(results))
    figure, axes = plt.subplots(1, 2, figsize=(max(10, 2.2 * len(results) + 4), 4.6))
    width = 0.27
    series = [
        ("Độ chính xác (test)", [item["test_fp32"]["accuracy"] for item in results]),
        ("F1 macro (test)", [item["test_fp32"]["f1_macro"] for item in results]),
        ("F1 macro (val)", [item["val_fp32"]["f1_macro"] for item in results]),
    ]
    for index, (name, values) in enumerate(series):
        bars = axes[0].bar(positions + (index - 1) * width, values, width, color=PALETTE[index], label=name)
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    low = min(min(values) for _, values in series)
    axes[0].set_ylim(max(0.0, low - 0.05), 1.02)
    axes[0].set_yticks([tick for tick in axes[0].get_yticks() if tick <= 1.0])
    axes[0].set_xticks(positions, labels, fontsize=8)
    axes[0].set_title("Độ đo phân loại trên tập kiểm thử / kiểm định")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    for index, item in enumerate(results):
        axes[1].scatter(item["fp32_ms_per_frame_median"], item["test_fp32"]["accuracy"], s=40 + item["parameters"] / 60000, color=PALETTE[index % len(PALETTE)], label=labels[index].replace("\n", " - "))
    axes[1].set_xlabel("Thời gian suy luận CPU ONNX FP32 (ms / khung hình, 1 luồng)")
    axes[1].set_ylabel("Độ chính xác trên tập kiểm thử")
    axes[1].set_title("Độ chính xác so với tốc độ (kích thước điểm ~ số tham số)")
    axes[1].legend(fontsize=7, loc="lower right")
    axes[1].grid(color="#e3e3e3", linewidth=0.6)
    figure.suptitle(f"So sánh kiến trúc mô hình {task}")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_quantization(plt, results, task, path):
    labels = [f"{item['arch_label']}\n{CROP_LABELS[item['crop']]}" for item in results]
    positions = np.arange(len(results))
    figure, axes = plt.subplots(1, 3, figsize=(max(12, 2.6 * len(results) + 5), 4.4))
    pairs = [
        ("Độ chính xác trên tập kiểm thử", "test_fp32", "test_int8", lambda item, key: item[key]["accuracy"]),
        ("Kích thước file (MB)", "fp32_mb", "int8_mb", lambda item, key: item[key]),
        ("Thời gian CPU (ms / khung hình)", "fp32_ms_per_frame_median", "int8_ms_per_frame_median", lambda item, key: item[key]),
    ]
    for axis, (title, fp32_key, int8_key, getter) in zip(axes, pairs):
        fp32_values = [getter(item, fp32_key) for item in results]
        int8_values = [getter(item, int8_key) for item in results]
        axis.bar(positions - 0.2, fp32_values, 0.4, color=PALETTE[0], label="FP32")
        axis.bar(positions + 0.2, int8_values, 0.4, color=PALETTE[1], label="INT8")
        axis.set_xticks(positions, labels, fontsize=7)
        axis.set_title(title)
        axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
        if "Độ chính xác" in title:
            low = min(fp32_values + int8_values)
            axis.set_ylim(max(0.0, low - 0.05), 1.01)
            axis.set_yticks([tick for tick in axis.get_yticks() if tick <= 1.0])
        axis.legend(fontsize=8)
    figure.suptitle(f"FP32 so với INT8 (onnxruntime, QDQ) - mô hình {task}")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--crops", nargs="+", required=True)
    parser.add_argument("--archs", nargs="+", default=ARCHITECTURES)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    task = args.task
    classes = class_names(task)
    config = TASKS[task]
    results_by_crop = {}
    for crop in args.crops:
        val = load_split_arrays(task, crop, "val")
        test = load_split_arrays(task, crop, "test")
        crops_per_frame = 2 if crop == "eye" else 1
        results_by_crop[crop] = [evaluate_arch(task, crop, arch, val, test, crops_per_frame, args.force) for arch in args.archs if (runs_dir(task, crop) / arch / "train_summary.json").exists()]
    best_by_crop = {crop: max(item["val_fp32"]["f1_macro"] for item in items) for crop, items in results_by_crop.items()}
    default_crop = config["default_crop"]
    chosen_crop = default_crop if default_crop in best_by_crop else args.crops[0]
    crop_reason = f"Chỉ huấn luyện với vùng cắt {chosen_crop}."
    if len(best_by_crop) > 1:
        alternatives = {crop: value for crop, value in best_by_crop.items() if crop != chosen_crop}
        better = [crop for crop, value in alternatives.items() if value > best_by_crop[chosen_crop] + CROP_MARGIN]
        if better:
            winner = max(better, key=lambda crop: best_by_crop[crop])
            crop_reason = (
                f"F1 macro tốt nhất trên val của vùng '{winner}' ({best_by_crop[winner]:.4f}) cao hơn vùng '{chosen_crop}' "
                f"({best_by_crop[chosen_crop]:.4f}) quá ngưỡng {CROP_MARGIN:.2f} nên chọn '{winner}'."
            )
            chosen_crop = winner
        else:
            crop_reason = (
                f"F1 macro tốt nhất trên val: " + ", ".join(f"'{crop}' {value:.4f}" for crop, value in best_by_crop.items())
                + f". Vùng khác không vượt '{chosen_crop}' quá {CROP_MARGIN:.2f} (không tốt hơn rõ rệt) nên giữ '{chosen_crop}' "
                "vì ảnh nhỏ hơn, ít phụ thuộc bối cảnh/tóc/nền và suy luận nhanh hơn."
            )
    candidates = results_by_crop[chosen_crop]
    best = select_best(candidates)
    selection_reason = (
        f"Chọn kiến trúc có F1 macro trên val cao nhất; các kiến trúc trong phạm vi {SELECTION_TOLERANCE} so với mức cao nhất "
        "được xem là tương đương, trong nhóm đó ưu tiên mô hình có INT8 giảm độ chính xác val <= 2 điểm % (triển khai được bản INT8), "
        "rồi đến thời gian suy luận CPU của bản triển khai (INT8 nếu đạt, ngược lại FP32) nhanh nhất. Chỉ dùng số đo val, không dùng test. "
        f"Kết quả: {best['arch']} (val F1 {best['val_fp32']['f1_macro']:.4f})."
    )
    spec_values = crop_spec(task, chosen_crop)
    run = runs_dir(task, chosen_crop) / best["arch"]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fp32_name = f"{task}_fp32.onnx"
    int8_name = f"{task}_int8.onnx"
    shutil.copyfile(run / f"{task}_{best['arch']}_fp32.onnx", MODELS_DIR / fp32_name)
    int8_ok = best["int8_meets_threshold_on_val"] and (best["test_fp32"]["accuracy"] - best["test_int8"]["accuracy"]) <= INT8_MAX_DROP
    if int8_ok:
        shutil.copyfile(run / f"{task}_{best['arch']}_int8.onnx", MODELS_DIR / int8_name)
    elif (MODELS_DIR / int8_name).exists():
        (MODELS_DIR / int8_name).unlink()
    shutil.copyfile(run / "onnx_predictions.npz", task_dir(task) / "selected_predictions.npz")
    test_metrics = best["test_fp32"]
    trained_at = datetime.now().replace(microsecond=0).isoformat()
    spec = {
        "name": task,
        "task": "classification",
        "version": "1.0.0",
        "architecture": best["arch"],
        "onnx_fp32": fp32_name,
        "onnx_int8": int8_name if int8_ok else None,
        "input_name": "input",
        "output_name": "logits",
        "input_crop": chosen_crop,
        "input_size": spec_values["input_size"],
        "color": spec_values["color"],
        "mean": spec_values["mean"],
        "std": spec_values["std"],
        "classes": classes,
        "class_to_signal": config["class_to_signal"],
        "run_every_n_frames": config["run_every_n_frames"],
        "dataset": config["dataset"],
        "metrics": {key: test_metrics[key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "trained_at": trained_at,
    }
    write_json(MODELS_DIR / f"{task}.json", spec)
    split_summary = read_json(task_dir(task) / "split_summary.json")
    train_summary = read_json(run / "train_summary.json")
    grouping = split_summary["grouping"]
    split_method = (
        "Chia theo nhóm gần trùng: dataset không có định danh người (ảnh sinh bằng AI) nên không chia theo người được. "
        f"Mỗi ảnh tính perceptual hash DCT 64 bit trên ảnh gốc; các cặp có khoảng cách Hamming <= {grouping['phash_hamming_threshold']} "
        "được gộp bằng union-find thành một nhóm và cả nhóm nằm trọn trong một tập. Nhóm được gán tham lam (lớn trước, vào tập thiếu nhiều nhất) "
        "để đạt tỷ lệ 70/15/15 trong từng lớp, seed cố định. Ảnh không phát hiện được khuôn mặt bằng FaceLandmarker(static_image_mode=True) bị loại trước khi chia. "
        "Kiểm tra sau chia: không ảnh val/test nào có ảnh train cách <= ngưỡng. Hạn chế: không loại được trường hợp cùng một 'người ảo' "
        "xuất hiện trong ảnh khác bố cục (hash khác xa)."
    )
    if task == "eye_state":
        split_method += (
            " Đã thử nhóm theo shard parquet (100 Image_id liên tiếp) kết hợp gộp gần trùng, nhưng ảnh trùng lặp nằm rải rác ở nhiều shard "
            "khiến union-find nối gần hết dữ liệu thành một nhóm (19.792 ảnh) nên không chia được; vì vậy chỉ dùng nhóm gần trùng."
        )
    metrics_report = {
        "name": task,
        "architecture": best["arch"],
        "input_crop": chosen_crop,
        "input_size": spec_values["input_size"],
        "color": spec_values["color"],
        "dataset": config["dataset"],
        "evaluation": "ONNX FP32 (onnxruntime CPU) trên tập test; tiền xử lý bằng dgcore.preprocess.prepare_array trên vùng cắt bởi dgcore.face_geometry.crop_regions" + ("; xác suất trung bình 2 mắt cho mỗi ảnh như edge client" if chosen_crop == "eye" else ""),
        "classes": classes,
        "accuracy": test_metrics["accuracy"],
        "precision_macro": test_metrics["precision_macro"],
        "recall_macro": test_metrics["recall_macro"],
        "f1_macro": test_metrics["f1_macro"],
        "specificity_macro": test_metrics["specificity_macro"],
        "roc_auc": test_metrics.get("roc_auc"),
        "per_class": test_metrics["per_class"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "confusion_matrix_labels": test_metrics["confusion_matrix_labels"],
        "per_crop_test_metrics": best["test_fp32_per_crop"] if chosen_crop == "eye" else None,
        "int8_test_metrics": {key: best["test_int8"][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "val_metrics": {key: best["val_fp32"][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "samples": {
            "train_images": train_summary["train_images"],
            "train_crops": train_summary["train_crops"],
            "val_images": train_summary["val_images"],
            "test_images": train_summary["test_images"],
            "crops_per_image": 2 if chosen_crop == "eye" else 1,
            "split_counts_by_class": split_summary["split_counts"],
            "images_downloaded": split_summary["images_total"],
            "no_face_dropped": split_summary["no_face_dropped"],
            "no_face_by_label": split_summary["no_face_by_label"],
        },
        "split_method": split_method,
        "grouping": split_summary["grouping"],
        "seed": SEED,
        "training": {
            "optimizer": "AdamW",
            "learning_rate": train_summary["learning_rate"],
            "weight_decay": train_summary["weight_decay"],
            "label_smoothing": train_summary["label_smoothing"],
            "batch_size": train_summary["batch_size"],
            "max_epochs": train_summary["max_epochs"],
            "early_stopping_patience": train_summary["patience"],
            "early_stopping_monitor": "F1 macro trên val (hòa thì val loss thấp hơn)",
            "best_epoch": train_summary["best_epoch"],
            "epochs_run": train_summary["epochs_run"],
            "amp": "float16",
            "augmentation_train_only": "lật ngang, xoay ±15°, tỉ lệ ±15%, dịch ±8%, làm mờ, giảm độ phân giải, độ sáng/tương phản/gamma, nhiễu Gauss",
            "pretrained": "ImageNet (torchvision), conv đầu cộng trọng số 3 kênh thành 1 kênh xám" if best["arch"] != "small_cnn" else "khởi tạo ngẫu nhiên",
        },
        "crop_selection": crop_reason,
        "model_selection": selection_reason,
        "trained_at": trained_at,
    }
    write_json(METRICS_DIR / f"{task}.json", metrics_report)
    all_results = [item for crop in args.crops for item in results_by_crop[crop]]
    comparison = {
        "name": task,
        "selection_rule": selection_reason,
        "crop_selection": crop_reason,
        "selected": {"arch": best["arch"], "crop": chosen_crop},
        "timing_note": "Thời gian suy luận là trung vị 200 lần chạy onnxruntime CPUExecutionProvider, 1 luồng, lô bằng số vùng cắt của 1 khung hình (eye = 2, mouth/face = 1), không gồm FaceMesh.",
        "architectures": [compact(item) for item in all_results],
    }
    write_json(METRICS_DIR / f"{task}_comparison.json", comparison)
    quantization = {
        "name": task,
        "method": "onnxruntime.quantization.quantize_static, QuantFormat.QDQ, trọng số QInt8, kích hoạt QUInt8, hiệu chỉnh bằng 1024 vùng cắt ngẫu nhiên của tập val; thử lần lượt các cấu hình đến khi độ chính xác val giảm <= 2 điểm %",
        "selected_arch": best["arch"],
        "onnx_int8_published": int8_ok,
        "models": [
            {
                "arch": item["arch"],
                "crop": item["crop"],
                "fp32_mb": item["fp32_mb"],
                "int8_mb": item["int8_mb"],
                "compression_ratio": round(item["fp32_mb"] / item["int8_mb"], 3),
                "test_accuracy_fp32": item["test_fp32"]["accuracy"],
                "test_accuracy_int8": item["test_int8"]["accuracy"],
                "test_accuracy_drop_points": round((item["test_fp32"]["accuracy"] - item["test_int8"]["accuracy"]) * 100, 3),
                "test_f1_macro_fp32": item["test_fp32"]["f1_macro"],
                "test_f1_macro_int8": item["test_int8"]["f1_macro"],
                "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"],
                "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
                "speedup": round(item["fp32_ms_per_frame_median"] / item["int8_ms_per_frame_median"], 3),
                "int8_config": item["int8_config"],
                "int8_meets_threshold_on_val": item["int8_meets_threshold_on_val"],
                "attempts": item["int8_attempts"],
            }
            for item in all_results
        ],
    }
    write_json(METRICS_DIR / f"{task}_quantization.json", quantization)
    plt = setup_matplotlib()
    labels = {"closed": "Mắt nhắm", "open": "Mắt mở", "no_yawn": "Không ngáp", "yawn": "Ngáp"}
    plot_confusion(plt, test_metrics["confusion_matrix"], classes, labels, f"Ma trận nhầm lẫn {task}\n{ARCHITECTURE_LABELS[best['arch']]}, tập kiểm thử", FIGURES_DIR / f"{task}_confusion_matrix.png")
    plot_curves(plt, all_results, task, FIGURES_DIR / f"{task}_training_curves.png")
    plot_comparison(plt, all_results, task, FIGURES_DIR / f"{task}_architecture_comparison.png")
    plot_quantization(plt, all_results, task, FIGURES_DIR / f"{task}_quantization.png")
    print(f"Đã chọn {task}: {best['arch']} / {chosen_crop}; test acc {test_metrics['accuracy']:.4f}; int8 {'có' if int8_ok else 'không'}")
    print(crop_reason)


if __name__ == "__main__":
    main()
