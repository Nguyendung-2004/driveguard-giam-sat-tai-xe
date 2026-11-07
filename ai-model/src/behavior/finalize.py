import argparse
import shutil

import numpy as np

from common import (
    ARCHITECTURE_LABELS,
    CHECKPOINT_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    QUANTIZATION_CONFIGS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    classification_metrics,
    cpu_latency_ms,
    file_size_mb,
    now_iso,
    onnx_logits_from_uint8,
    plot_comparison,
    plot_confusion_matrix,
    plot_histories,
    quantize_int8,
    read_json,
    softmax_np,
    write_json,
)
from tasks import TASKS

MAX_INT8_DROP = 0.02


def signal_groups(task):
    signals = ["normal"] + sorted(set(task["class_to_signal"].values()), key=list(task["signal_labels_vi"]).index)
    mapping = [signals.index(task["class_to_signal"].get(name, "normal")) for name in task["classes"]]
    return signals, mapping


def signal_level_metrics(task, logits, labels):
    signals, mapping = signal_groups(task)
    probabilities = softmax_np(logits)
    grouped = np.zeros((len(probabilities), len(signals)))
    for class_index, group_index in enumerate(mapping):
        grouped[:, group_index] += probabilities[:, class_index]
    truth = np.asarray([mapping[label] for label in labels])
    return classification_metrics(truth, grouped.argmax(1), signals), signals


def binary_threshold_analysis(logits, labels, thresholds=(0.5, 0.6, 0.7, 0.8)):
    from sklearn.metrics import roc_auc_score

    positive = softmax_np(logits)[:, 1]
    labels = np.asarray(labels)
    rows = []
    for threshold in thresholds:
        predicted = positive >= threshold
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        tn = int(np.sum(~predicted & (labels == 0)))
        rows.append({
            "threshold": threshold,
            "recall_positive": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "precision_positive": round(tp / max(1, tp + fp), 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })
    auc = float(roc_auc_score(labels, positive)) if len(np.unique(labels)) == 2 else None
    return {"roc_auc": round(auc, 4) if auc is not None else None, "thresholds": rows}


def load_results(task):
    results = []
    for architecture in task["architectures"]:
        path = CHECKPOINT_DIR / f"{task['name']}_{architecture}_result.json"
        if path.exists():
            results.append(read_json(path))
    if not results:
        raise SystemExit("Chưa có kết quả huấn luyện")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=sorted(TASKS))
    args = parser.parse_args()
    task = TASKS[args.task]
    name = task["name"]
    folder = task["processed_dir"]
    meta = read_json(folder / "split_meta.json")
    val_images = np.load(folder / "val_images.npy")
    val_labels = np.load(folder / "val_labels.npy")
    test_images = np.load(folder / "test_images.npy")
    test_labels = np.load(folder / "test_labels.npy")
    train_labels = np.load(folder / "train_labels.npy")
    results = load_results(task)
    metric_key = task["selection_metric"]
    best_value = max(r["val_metrics"][metric_key] for r in results)
    guard = task.get("selection_guard")
    extra_path = folder / "extra_findings.json"
    selection_note = f"Chọn kiến trúc có {metric_key} cao nhất trên tập val; độ đo test chỉ để báo cáo"
    if guard and extra_path.exists():
        findings = read_json(extra_path)["ket_qua"]
        tolerance = guard["tolerance"]
        eligible = [r for r in results if r["val_metrics"][metric_key] >= best_value - tolerance and guard["source"] in findings.get(r["architecture"], {})]
        chosen = min(eligible, key=lambda r: (findings[r["architecture"]][guard["source"]][guard["metric"]], -r["val_metrics"][metric_key]))
        selection_note = (
            f"Trong các kiến trúc có {metric_key} trên val cách mức cao nhất không quá {tolerance}, chọn kiến trúc có "
            f"{guard['metric']} thấp nhất trên nguồn âm ngoài miền '{guard['source']}' (ảnh mặt tài xế thuộc tập val State Farm, "
            "không trùng tài xế test). Độ đo test và các nguồn ngoài miền còn lại chỉ để báo cáo"
        )
    else:
        chosen = max(results, key=lambda r: r["val_metrics"][metric_key])
    architecture = chosen["architecture"]
    print(f"Chọn {architecture}: {selection_note}", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fp32_name = f"{name}_fp32.onnx"
    int8_name = f"{name}_int8.onnx"
    fp32_path = MODELS_DIR / fp32_name
    shutil.copy2(CHECKPOINT_DIR / chosen["onnx_fp32"], fp32_path)

    fp32_val_logits = onnx_logits_from_uint8(fp32_path, val_images)
    fp32_test_logits = onnx_logits_from_uint8(fp32_path, test_images)
    fp32_val_accuracy = float((fp32_val_logits.argmax(1) == val_labels).mean())
    fp32_test = classification_metrics(test_labels, fp32_test_logits.argmax(1), task["classes"])

    rng = np.random.default_rng(42)
    calibration_indices = np.sort(rng.choice(len(val_images), size=min(task["calibration_images"], len(val_images)), replace=False))
    calibration = val_images[calibration_indices]
    attempts = []
    best_attempt = None
    for config in QUANTIZATION_CONFIGS:
        candidate = CHECKPOINT_DIR / f"{name}_{architecture}_int8_{config['name']}.onnx"
        try:
            quantize_int8(fp32_path, candidate, calibration, config)
            val_logits = onnx_logits_from_uint8(candidate, val_images)
            val_accuracy = float((val_logits.argmax(1) == val_labels).mean())
        except Exception as exc:
            attempts.append({"config": config["name"], "error": str(exc)[:300]})
            print(f"Lượng tử hóa {config['name']} lỗi: {exc}", flush=True)
            continue
        attempt = {
            "config": config["name"],
            "calibrate_method": config["calibrate_method"],
            "per_channel": config["per_channel"],
            "op_types_to_quantize": config["op_types"] or "tất cả",
            "val_accuracy": round(val_accuracy, 4),
            "val_accuracy_drop": round(fp32_val_accuracy - val_accuracy, 4),
            "size_mb": file_size_mb(candidate),
            "file": candidate.name,
        }
        attempts.append(attempt)
        print(f"INT8 {config['name']}: val_acc={val_accuracy:.4f} (fp32 {fp32_val_accuracy:.4f})", flush=True)
        if best_attempt is None or attempt["val_accuracy"] > best_attempt["val_accuracy"]:
            best_attempt = attempt
        if attempt["val_accuracy_drop"] <= 0.005:
            break

    int8_test = None
    int8_available = False
    int8_note = ""
    int8_latency = None
    if best_attempt is not None:
        chosen_int8 = CHECKPOINT_DIR / best_attempt["file"]
        int8_test_logits = onnx_logits_from_uint8(chosen_int8, test_images)
        int8_test = classification_metrics(test_labels, int8_test_logits.argmax(1), task["classes"])
        drop = fp32_test["accuracy"] - int8_test["accuracy"]
        int8_latency = cpu_latency_ms(chosen_int8, task["input_size"])
        if drop <= MAX_INT8_DROP:
            shutil.copy2(chosen_int8, MODELS_DIR / int8_name)
            int8_available = True
            int8_note = f"Cấu hình {best_attempt['config']} được chọn theo accuracy trên val; chênh lệch accuracy test FP32 - INT8 = {drop * 100:.2f} điểm % (số âm nghĩa là INT8 cao hơn)"
        else:
            (MODELS_DIR / int8_name).unlink(missing_ok=True)
            int8_note = f"Không triển khai INT8: cấu hình tốt nhất ({best_attempt['config']}) làm accuracy test giảm {drop * 100:.2f} điểm % (> 2 điểm %)"
        np.save(CHECKPOINT_DIR / f"{name}_int8_test_logits.npy", int8_test_logits)
    fp32_latency = cpu_latency_ms(fp32_path, task["input_size"])

    quantization_report = {
        "model": name,
        "architecture": architecture,
        "method": "onnxruntime.quantization.quantize_static, định dạng QDQ, trọng số QInt8 per-channel, kích hoạt QUInt8, dữ liệu hiệu chỉnh lấy ngẫu nhiên từ tập val (seed 42)",
        "calibration_images": int(len(calibration)),
        "attempts": attempts,
        "selected_config": best_attempt["config"] if best_attempt else None,
        "fp32": {
            "file": fp32_name,
            "size_mb": file_size_mb(fp32_path),
            "test_accuracy": fp32_test["accuracy"],
            "test_f1_macro": fp32_test["f1_macro"],
            "val_accuracy": round(fp32_val_accuracy, 4),
            "cpu_ms_per_image": fp32_latency,
        },
        "int8": {
            "file": int8_name if int8_available else None,
            "size_mb": file_size_mb(CHECKPOINT_DIR / best_attempt["file"]) if best_attempt else None,
            "test_accuracy": int8_test["accuracy"] if int8_test else None,
            "test_f1_macro": int8_test["f1_macro"] if int8_test else None,
            "val_accuracy": best_attempt["val_accuracy"] if best_attempt else None,
            "cpu_ms_per_image": int8_latency,
        },
        "accuracy_drop_points": round((fp32_test["accuracy"] - int8_test["accuracy"]) * 100, 2) if int8_test else None,
        "deployed_int8": int8_available,
        "note": int8_note,
        "latency_setup": "onnxruntime CPUExecutionProvider, batch 1, 4 luồng intra-op, trung vị 100 lần chạy sau 15 lần khởi động; máy dùng chung với tác vụ khác nên có dao động",
    }
    write_json(METRICS_DIR / f"{name}_quantization.json", quantization_report)

    comparison_rows = []
    for result in results:
        comparison_rows.append({
            "architecture": result["architecture"],
            "label": ARCHITECTURE_LABELS[result["architecture"]],
            "parameters": result["parameters"],
            "best_epoch": result["best_epoch"],
            "epochs_run": result["epochs_run"],
            "training_seconds": result["training_seconds"],
            "val_accuracy": result["val_metrics"]["accuracy"],
            "val_f1_macro": result["val_metrics"]["f1_macro"],
            "test_accuracy": result["test_metrics"]["accuracy"],
            "test_precision_macro": result["test_metrics"]["precision_macro"],
            "test_recall_macro": result["test_metrics"]["recall_macro"],
            "test_f1_macro": result["test_metrics"]["f1_macro"],
            "cpu_ms_per_image": result["cpu_ms_per_image"],
            "onnx_fp32_size_mb": result["onnx_size_mb"],
            "onnx_vs_pytorch_max_abs_diff": result["onnx_vs_pytorch_max_abs_diff"],
            "selected": result["architecture"] == architecture,
        })
    comparison = {
        "model": name,
        "selection": selection_note,
        "selected_architecture": architecture,
        "latency_setup": quantization_report["latency_setup"],
        "rows": comparison_rows,
    }
    write_json(METRICS_DIR / f"{name}_comparison.json", comparison)
    plot_comparison(comparison_rows, f"So sánh kiến trúc - mô hình {name}", FIGURES_DIR / f"{name}_comparison.png")
    plot_histories({ARCHITECTURE_LABELS[r["architecture"]]: r["history"] for r in results}, f"Đường cong huấn luyện - mô hình {name}", FIGURES_DIR / f"{name}_training_curves.png")
    plot_confusion_matrix(fp32_test["confusion_matrix"], task["labels_vi"], f"Ma trận nhầm lẫn test - {name} ({ARCHITECTURE_LABELS[architecture]}, ONNX FP32)", FIGURES_DIR / f"{name}_confusion_matrix.png")
    if int8_test:
        plot_confusion_matrix(int8_test["confusion_matrix"], task["labels_vi"], f"Ma trận nhầm lẫn test - {name} (ONNX INT8)", FIGURES_DIR / f"{name}_confusion_matrix_int8.png")

    per_source = None
    sources_path = folder / "test_sources.npy"
    if sources_path.exists():
        test_sources = np.load(sources_path)
        per_source = {}
        for source in sorted(set(test_sources.tolist())):
            mask = test_sources == source
            per_source[source] = {
                "fp32": classification_metrics(test_labels[mask], fp32_test_logits[mask].argmax(1), task["classes"]),
            }
            if len(task["classes"]) == 2 and len(np.unique(test_labels[mask])) == 2:
                per_source[source]["fp32_threshold"] = binary_threshold_analysis(fp32_test_logits[mask], test_labels[mask])

    binary_analysis = None
    if len(task["classes"]) == 2:
        binary_analysis = {"fp32": binary_threshold_analysis(fp32_test_logits, test_labels)}
        if int8_test is not None:
            binary_analysis["int8"] = binary_threshold_analysis(np.load(CHECKPOINT_DIR / f"{name}_int8_test_logits.npy"), test_labels)

    signal_metrics = None
    if task["signal_labels_vi"]:
        signal_metrics, signals = signal_level_metrics(task, fp32_test_logits, test_labels)
        plot_confusion_matrix(signal_metrics["confusion_matrix"], [task["signal_labels_vi"][s] for s in signals], f"Ma trận nhầm lẫn theo tín hiệu (test) - {name}", FIGURES_DIR / f"{name}_signal_confusion_matrix.png")

    metrics = {
        "model": name,
        "architecture": architecture,
        "classes": task["classes"],
        "labels_vi": task["labels_vi"],
        "class_to_signal": task["class_to_signal"],
        "dataset": task["dataset"],
        "split_method": meta["split_method"],
        "split_details": {k: v for k, v in meta.items() if k not in ("paths", "split_method")},
        "num_samples": {"train": int(len(train_labels)), "val": int(len(val_labels)), "test": int(len(test_labels))},
        "evaluation": "ONNX FP32 (onnxruntime CPU) trên tập test; tiền xử lý tương đương dgcore.preprocess.prepare_array (BGR->RGB, resize INTER_AREA 224x224, /255, chuẩn hóa ImageNet)",
        "test": fp32_test,
        "test_int8": int8_test,
        "val": classification_metrics(val_labels, fp32_val_logits.argmax(1), task["classes"]),
        "signal_level_test": signal_metrics,
        "binary_threshold_test": binary_analysis,
        "per_source_test": per_source,
        "best_epoch": chosen["best_epoch"],
        "train_config": chosen["train_config"],
        "history": chosen["history"],
        "onnx_vs_pytorch_max_abs_diff": chosen["onnx_vs_pytorch_max_abs_diff"],
        "trained_at": now_iso(),
    }
    metrics["selection"] = selection_note
    if extra_path.exists():
        metrics["extra_findings"] = read_json(extra_path)
    write_json(METRICS_DIR / f"{name}.json", metrics)

    spec = {
        "name": name,
        "task": "classification",
        "version": task["version"],
        "architecture": architecture,
        "onnx_fp32": fp32_name,
        "onnx_int8": int8_name if int8_available else None,
        "input_name": "input",
        "output_name": "logits",
        "input_crop": task["input_crop"],
        "input_size": task["input_size"],
        "color": "rgb",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "classes": task["classes"],
        "class_to_signal": task["class_to_signal"],
        "run_every_n_frames": task["run_every_n_frames"],
        "dataset": task["dataset"],
        "metrics": {
            "accuracy": fp32_test["accuracy"],
            "precision_macro": fp32_test["precision_macro"],
            "recall_macro": fp32_test["recall_macro"],
            "f1_macro": fp32_test["f1_macro"],
            "accuracy_int8": int8_test["accuracy"] if int8_available else None,
        },
        "trained_at": now_iso(),
    }
    write_json(MODELS_DIR / f"{name}.json", spec)
    print(f"test fp32 acc={fp32_test['accuracy']} f1={fp32_test['f1_macro']}; int8 {quantization_report['int8']}; {int8_note}", flush=True)


if __name__ == "__main__":
    main()
