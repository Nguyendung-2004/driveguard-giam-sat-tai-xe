import argparse
import shutil
from datetime import datetime

import numpy as np
import torch

from common import PALETTE, classification_metrics, read_json, setup_matplotlib, write_json
from data_arrays import aggregate_probabilities
from eye_v2_common import SOURCE_LABELS, SOURCE_SHORT, SOURCES, V2_DIR, VAL_WEIGHTS, load_source_split
from export_eval import file_mb, plot_confusion, softmax_np
from models import ARCHITECTURE_LABELS, ARCHITECTURES, build_model, count_parameters
from onnx_tools import QUANT_CONFIGS, benchmark, export_onnx, make_session, quantize_int8, run_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, SEED

CLASSES = ["closed", "open"]
CLASS_LABELS = {"closed": "Mắt nhắm", "open": "Mắt mở"}
INT8_MAX_DROP = 0.02
SELECTION_TOLERANCE = 0.003
VERSION = "2.0.0"
V1_FILES = {"fp32": MODELS_DIR / "_archive" / "eye_state_v1_fp32.onnx", "int8": MODELS_DIR / "_archive" / "eye_state_v1_int8.onnx"}
MRL_SENSORS = {"01": "RealSense SR300 640x480", "02": "IDS Imaging 1280x1024", "03": "Aptina 752x480"}


def source_probabilities(session, data):
    logits = run_session(session, data["x"], batch_size=512).astype(np.float64)
    return aggregate_probabilities(softmax_np(logits), data["image_index"], len(data["labels"]))


def metrics_from(data, probabilities):
    return classification_metrics(data["labels"], probabilities.argmax(axis=1), CLASSES, probabilities)


def weighted(per_source, key):
    return round(sum(VAL_WEIGHTS[source] * per_source[source][key] for source in SOURCES), 6)


def mrl_breakdown(data, probabilities):
    predicted = probabilities.argmax(axis=1)
    labels = data["labels"]
    result = {}
    for column, mapping in (("glasses", {0: "không kính", 1: "có kính"}), ("sensor", MRL_SENSORS), ("reflections", {0: "không phản xạ", 1: "phản xạ thấp", 2: "phản xạ cao"}), ("lighting", {0: "ánh sáng kém", 1: "ánh sáng tốt"}), ("subject", None)):
        values = data[column]
        group = {}
        for value in sorted(set(values.tolist())):
            mask = values == value
            name = mapping.get(value, mapping.get(str(value), str(value))) if mapping else str(value)
            group[name] = {
                "images": int(mask.sum()),
                "accuracy": round(float((predicted[mask] == labels[mask]).mean()), 6),
                "closed_recall": round(float((predicted[mask & (labels == 0)] == 0).mean()), 6) if (mask & (labels == 0)).any() else None,
                "open_recall": round(float((predicted[mask & (labels == 1)] == 1).mean()), 6) if (mask & (labels == 1)).any() else None,
            }
        result[column] = group
    return result


def evaluate_sessions(session, splits):
    output = {}
    for split, per_source in splits.items():
        output[split] = {}
        for source, data in per_source.items():
            probabilities = source_probabilities(session, data)
            output[split][source] = {"metrics": metrics_from(data, probabilities), "probabilities": probabilities}
    return output


def strip(result):
    return {split: {source: value["metrics"] for source, value in per_source.items()} for split, per_source in result.items()}


def calibration_set(val):
    rng = np.random.default_rng(SEED)
    counts = {"coe": 400, "mrl": 450, "ezra": 174}
    parts = []
    for source in SOURCES:
        x = val[source]["x"]
        parts.append(x[np.sort(rng.choice(len(x), size=min(counts[source], len(x)), replace=False))])
    return np.concatenate(parts).astype(np.float32)


def evaluate_arch(arch, val, test, force):
    run = V2_DIR / "runs" / arch
    cached = run / "eval_summary.json"
    predictions_path = run / "onnx_predictions.npz"
    if cached.exists() and predictions_path.exists() and not force:
        return read_json(cached)
    summary = read_json(run / "train_summary.json")
    model = build_model(arch, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    fp32_path = run / f"eye_state_v2_{arch}_fp32.onnx"
    export_onnx(model, 1, [64, 64], fp32_path)
    prepared = fp32_path.with_name(fp32_path.stem + "_prep.onnx")
    if prepared.exists():
        prepared.unlink()
    fp32 = make_session(fp32_path, threads=6)
    diffs = {}
    for source in SOURCES:
        sample = test[source]["x"][:64]
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(sample)).numpy()
        diffs[source] = float(np.max(np.abs(torch_logits - fp32.run(["logits"], {"input": sample})[0])))
    fp32_result = evaluate_sessions(fp32, {"val": val, "test": test})
    calibration = calibration_set(val)
    attempts = []
    chosen = None
    val_fp32 = {source: fp32_result["val"][source]["metrics"] for source in SOURCES}
    for config in QUANT_CONFIGS:
        candidate = run / f"eye_state_v2_{arch}_int8_{config['name']}.onnx"
        excluded = quantize_int8(fp32_path, candidate, calibration, config)
        session = make_session(candidate, threads=6)
        val_int8 = {source: metrics_from(val[source], source_probabilities(session, val[source])) for source in SOURCES}
        drop_weighted = weighted(val_fp32, "accuracy") - weighted(val_int8, "accuracy")
        drop_by_source = {source: round(val_fp32[source]["accuracy"] - val_int8[source]["accuracy"], 6) for source in SOURCES}
        passed = drop_weighted <= INT8_MAX_DROP and all(value <= INT8_MAX_DROP for value in drop_by_source.values())
        attempts.append({
            "config": config["name"],
            "excluded_nodes": excluded,
            "val_weighted_accuracy": weighted(val_int8, "accuracy"),
            "val_weighted_accuracy_drop": round(drop_weighted, 6),
            "val_accuracy_drop_by_source": drop_by_source,
            "passed": passed,
            "path": candidate,
        })
        if passed:
            chosen = attempts[-1]
            break
    passed = chosen is not None
    if chosen is None:
        chosen = min(attempts, key=lambda item: max(item["val_accuracy_drop_by_source"].values()))
    int8_path = run / f"eye_state_v2_{arch}_int8.onnx"
    shutil.copyfile(chosen["path"], int8_path)
    for attempt in attempts:
        if attempt["path"].exists():
            attempt["path"].unlink()
        attempt["path"] = attempt["path"].name
    int8 = make_session(int8_path, threads=6)
    int8_result = evaluate_sessions(int8, {"val": val, "test": test})
    frame_sample = test["coe"]["x"][:2]
    fp32_ms, _ = benchmark(make_session(fp32_path, threads=1), frame_sample)
    int8_ms, _ = benchmark(make_session(int8_path, threads=1), frame_sample)
    arrays = {}
    for precision, result in (("fp32", fp32_result), ("int8", int8_result)):
        for split in ("val", "test"):
            for source in SOURCES:
                arrays[f"{precision}_{split}_{source}"] = result[split][source]["probabilities"]
    for split, per_source in (("val", val), ("test", test)):
        for source in SOURCES:
            arrays[f"labels_{split}_{source}"] = per_source[source]["labels"]
            arrays[f"uids_{split}_{source}"] = per_source[source]["uids"]
    np.savez(predictions_path, **arrays)
    result = {
        "arch": arch,
        "arch_label": ARCHITECTURE_LABELS[arch],
        "parameters": count_parameters(model),
        "best_epoch": summary["best_epoch"],
        "epochs_run": summary["epochs_run"],
        "train_seconds": summary["train_seconds"],
        "batch_size": summary["batch_size"],
        "learning_rate": summary["learning_rate"],
        "onnx_vs_torch_max_abs_diff": diffs,
        "val_fp32": strip(fp32_result)["val"],
        "test_fp32": strip(fp32_result)["test"],
        "val_int8": strip(int8_result)["val"],
        "test_int8": strip(int8_result)["test"],
        "val_weighted_f1_fp32": weighted(strip(fp32_result)["val"], "f1_macro"),
        "val_weighted_accuracy_fp32": weighted(strip(fp32_result)["val"], "accuracy"),
        "mrl_test_breakdown_fp32": mrl_breakdown(test["mrl"], fp32_result["test"]["mrl"]["probabilities"]),
        "int8_config": chosen["config"],
        "int8_meets_threshold_on_val": passed,
        "int8_attempts": attempts,
        "fp32_mb": file_mb(fp32_path),
        "int8_mb": file_mb(int8_path),
        "fp32_ms_per_frame_median": round(fp32_ms, 4),
        "int8_ms_per_frame_median": round(int8_ms, 4),
        "history": summary["history"],
    }
    write_json(cached, result)
    print(
        f"{arch}: val_w_f1 {result['val_weighted_f1_fp32']:.4f} | test fp32 "
        + " ".join(f"{s} {result['test_fp32'][s]['accuracy']:.4f}" for s in SOURCES)
        + " | int8 "
        + " ".join(f"{s} {result['test_int8'][s]['accuracy']:.4f}" for s in SOURCES)
        + f" ({chosen['config']}, đạt={passed}) | diff {max(diffs.values()):.2e} | ms {fp32_ms:.3f}/{int8_ms:.3f}",
        flush=True,
    )
    return result


def deploy_ms(item):
    return item["int8_ms_per_frame_median"] if item["int8_meets_threshold_on_val"] else item["fp32_ms_per_frame_median"]


def select_best(results):
    best = max(item["val_weighted_f1_fp32"] for item in results)
    contenders = [item for item in results if item["val_weighted_f1_fp32"] >= best - SELECTION_TOLERANCE]
    return min(contenders, key=lambda item: (not item["int8_meets_threshold_on_val"], deploy_ms(item)))


def short_metrics(metrics):
    keys = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "specificity_macro", "roc_auc")
    output = {key: metrics[key] for key in keys if key in metrics}
    output["closed_recall"] = metrics["per_class"]["closed"]["recall"]
    output["open_recall"] = metrics["per_class"]["open"]["recall"]
    output["samples"] = metrics["samples"]
    return output


def evaluate_v1(test):
    output = {}
    for precision, path in V1_FILES.items():
        session = make_session(path, threads=6)
        output[precision] = {}
        for source in SOURCES:
            probabilities = source_probabilities(session, test[source])
            output[precision][source] = metrics_from(test[source], probabilities)
            if source == "mrl" and precision == "fp32":
                output["fp32_mrl_breakdown"] = mrl_breakdown(test["mrl"], probabilities)
    return output


def archive_v1_reports():
    for name in ("eye_state", "eye_state_comparison", "eye_state_quantization", "eye_state_verify", "eye_state_external_mrl", "eye_state_approach_comparison"):
        source = METRICS_DIR / f"{name}.json"
        target = METRICS_DIR / f"{name.replace('eye_state', 'eye_state_v1', 1)}.json"
        if source.exists() and not target.exists():
            shutil.copyfile(source, target)
    for path in sorted(FIGURES_DIR.glob("eye_state_*.png")):
        if path.name.startswith("eye_state_v1_") or path.name.startswith("eye_state_v2_"):
            continue
        target = FIGURES_DIR / path.name.replace("eye_state_", "eye_state_v1_", 1)
        if not target.exists():
            shutil.copyfile(path, target)


def plot_curves(plt, results, path):
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    for index, item in enumerate(results):
        color = PALETTE[index % len(PALETTE)]
        epochs = [record["epoch"] for record in item["history"]]
        axes[0].plot(epochs, [record["train_loss"] for record in item["history"]], color=color, linewidth=1.6, label=item["arch_label"])
        axes[1].plot(epochs, [record["val_weighted_f1"] for record in item["history"]], color=color, linewidth=1.6, label=item["arch_label"])
        axes[1].axvline(item["best_epoch"], color=color, linewidth=0.8, linestyle=":")
        axes[2].plot(epochs, [record["val_by_source"]["mrl"]["f1_macro"] for record in item["history"]], color=color, linewidth=1.6, label=item["arch_label"])
        axes[3].plot(epochs, [record["val_by_source"]["coe"]["f1_macro"] for record in item["history"]], color=color, linewidth=1.6, linestyle="-", label=f"{item['arch_label']} (closed-open-eyes)")
        axes[3].plot(epochs, [record["val_by_source"]["ezra"]["f1_macro"] for record in item["history"]], color=color, linewidth=1.2, linestyle="--", label=f"{item['arch_label']} (Ezra23)")
    axes[0].set_title("Hàm mất mát huấn luyện (có tăng cường)")
    axes[1].set_title("F1 macro val gộp có trọng số (chấm: epoch tốt nhất)")
    axes[2].set_title("F1 macro val MRL (người chưa thấy)")
    axes[3].set_title("F1 macro val closed-open-eyes (liền) / Ezra23 (đứt)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(color="#e3e3e3", linewidth=0.6)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[3].legend(fontsize=6, loc="lower right")
    figure.suptitle("Đường cong huấn luyện eye_state v2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_sources(plt, results, v1, path):
    figure, axis = plt.subplots(figsize=(12, 4.8))
    labels = ["v1 MobileNetV3-Small"] + [f"v2 {item['arch_label']}" for item in results]
    values = {source: [v1["fp32"][source]["accuracy"]] + [item["test_fp32"][source]["accuracy"] for item in results] for source in SOURCES}
    positions = np.arange(len(labels))
    width = 0.26
    for index, source in enumerate(SOURCES):
        bars = axis.bar(positions + (index - 1) * width, values[source], width, color=PALETTE[index], label=SOURCE_SHORT[source])
        for bar, value in zip(bars, values[source]):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    low = min(min(v) for v in values.values())
    axis.set_ylim(max(0.0, low - 0.06), 1.03)
    axis.set_xticks(positions, labels, fontsize=8)
    axis.set_ylabel("Độ chính xác trên tập kiểm thử (FP32)")
    axis.set_title("Độ chính xác từng nguồn dữ liệu: v1 so với các kiến trúc v2")
    axis.legend(fontsize=8, loc="lower left")
    axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_v1_v2(plt, v1, best, path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    positions = np.arange(len(SOURCES))
    series = [("v1 FP32", v1["fp32"]), ("v1 INT8", v1["int8"]), ("v2 FP32", best["test_fp32"]), ("v2 INT8", best["test_int8"])]
    width = 0.2
    for index, (name, table) in enumerate(series):
        values = [table[source]["accuracy"] for source in SOURCES]
        bars = axes[0].bar(positions + (index - 1.5) * width, values, width, color=PALETTE[index], label=name)
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_xticks(positions, [SOURCE_SHORT[source] for source in SOURCES])
    axes[0].set_ylim(0.6, 1.04)
    axes[0].set_ylabel("Độ chính xác")
    axes[0].set_title("Độ chính xác tập kiểm thử theo nguồn")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    names = ["không kính", "có kính"] + list(MRL_SENSORS.values())
    v1_values, v2_values, shown = [], [], []
    for name in names:
        group = "glasses" if name in ("không kính", "có kính") else "sensor"
        if name in v1["fp32_mrl_breakdown"][group] and name in best["mrl_test_breakdown_fp32"][group]:
            shown.append(name)
            v1_values.append(v1["fp32_mrl_breakdown"][group][name]["accuracy"])
            v2_values.append(best["mrl_test_breakdown_fp32"][group][name]["accuracy"])
    positions = np.arange(len(shown))
    axes[1].bar(positions - 0.2, v1_values, 0.4, color=PALETTE[0], label="v1 FP32")
    axes[1].bar(positions + 0.2, v2_values, 0.4, color=PALETTE[2], label="v2 FP32")
    axes[1].set_xticks(positions, [name.replace(" ", "\n", 1) if len(name) > 12 else name for name in shown], fontsize=8)
    axes[1].set_ylim(0.5, 1.02)
    axes[1].set_title("MRL test (người chưa thấy): theo kính và cảm biến")
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    figure.suptitle("eye_state v1 so với v2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="+", default=ARCHITECTURES)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    val = {source: load_source_split(source, "val") for source in SOURCES}
    test = {source: load_source_split(source, "test") for source in SOURCES}
    results = [evaluate_arch(arch, val, test, args.force) for arch in args.archs if (V2_DIR / "runs" / arch / "train_summary.json").exists()]
    best = select_best(results)
    v1 = evaluate_v1(test)
    selection_reason = (
        f"Điểm chọn = F1 macro val gộp có trọng số ({', '.join(f'{SOURCE_SHORT[s]} {w}' for s, w in VAL_WEIGHTS.items())}). "
        f"Các kiến trúc cách mức cao nhất ≤ {SELECTION_TOLERANCE} coi là tương đương; trong nhóm đó ưu tiên mô hình có INT8 đạt (độ chính xác val gộp và val TỪNG nguồn, gồm MRL, giảm ≤ 2 điểm %), "
        "rồi đến thời gian CPU của bản triển khai nhanh nhất. Chỉ dùng val, không dùng test. "
        f"Kết quả: {best['arch']} (điểm val {best['val_weighted_f1_fp32']:.4f})."
    )
    int8_ok = best["int8_meets_threshold_on_val"] and all(best["test_fp32"][s]["accuracy"] - best["test_int8"][s]["accuracy"] <= INT8_MAX_DROP for s in SOURCES)
    int8_reason = (
        "INT8 đạt ngưỡng trên val gộp và từng nguồn, và trên test mọi nguồn (gồm MRL) giảm ≤ 2 điểm %."
        if int8_ok
        else "INT8 KHÔNG được công bố (onnx_int8 = null): "
        + ("không cấu hình lượng tử nào giữ độ chính xác val từng nguồn giảm ≤ 2 điểm %." if not best["int8_meets_threshold_on_val"] else "độ chính xác test của ít nhất một nguồn giảm > 2 điểm %.")
    )
    comparison = {
        "name": "eye_state",
        "version": VERSION,
        "selection_rule": selection_reason,
        "val_weights": VAL_WEIGHTS,
        "selected": best["arch"],
        "timing_note": "Trung vị 200 lần chạy onnxruntime CPUExecutionProvider 1 luồng, lô 2 vùng mắt (1 khung hình), không gồm FaceMesh.",
        "architectures": [
            {
                "arch": item["arch"],
                "arch_label": item["arch_label"],
                "parameters": item["parameters"],
                "best_epoch": item["best_epoch"],
                "epochs_run": item["epochs_run"],
                "train_seconds": item["train_seconds"],
                "val_weighted_f1": item["val_weighted_f1_fp32"],
                "val_by_source": {s: short_metrics(item["val_fp32"][s]) for s in SOURCES},
                "test_fp32_by_source": {s: short_metrics(item["test_fp32"][s]) for s in SOURCES},
                "test_int8_by_source": {s: short_metrics(item["test_int8"][s]) for s in SOURCES},
                "int8_meets_threshold_on_val": item["int8_meets_threshold_on_val"],
                "fp32_mb": item["fp32_mb"],
                "int8_mb": item["int8_mb"],
                "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"],
                "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
                "onnx_vs_torch_max_abs_diff": item["onnx_vs_torch_max_abs_diff"],
            }
            for item in results
        ],
    }
    write_json(METRICS_DIR / "eye_state_v2_comparison_candidates.json", comparison)
    print(selection_reason)
    print(int8_reason)
    if not args.publish:
        return
    archive_v1_reports()
    split_summary = read_json(V2_DIR / "split_summary.json")
    train_summary = read_json(V2_DIR / "runs" / best["arch"] / "train_summary.json")
    run = V2_DIR / "runs" / best["arch"]
    shutil.copyfile(run / f"eye_state_v2_{best['arch']}_fp32.onnx", MODELS_DIR / "eye_state_fp32.onnx")
    if int8_ok:
        shutil.copyfile(run / f"eye_state_v2_{best['arch']}_int8.onnx", MODELS_DIR / "eye_state_int8.onnx")
    elif (MODELS_DIR / "eye_state_int8.onnx").exists():
        (MODELS_DIR / "eye_state_int8.onnx").unlink()
    trained_at = datetime.now().replace(microsecond=0).isoformat()
    coe = best["test_fp32"]["coe"]
    spec = {
        "name": "eye_state",
        "task": "classification",
        "version": VERSION,
        "architecture": best["arch"],
        "onnx_fp32": "eye_state_fp32.onnx",
        "onnx_int8": "eye_state_int8.onnx" if int8_ok else None,
        "input_name": "input",
        "output_name": "logits",
        "input_crop": "eye",
        "input_size": [64, 64],
        "color": "gray",
        "mean": [0.5],
        "std": [0.5],
        "classes": CLASSES,
        "class_to_signal": {"closed": "eye_closed"},
        "run_every_n_frames": 1,
        "dataset": "MichalMlodawski/closed-open-eyes (HuggingFace) + MRL Eye Dataset (hồng ngoại thật, chia theo người) + Ezra23/eye_closed_data (HuggingFace, apache-2.0)",
        "metrics": {key: coe[key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "metrics_by_source": {s: {key: best["test_fp32"][s][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")} for s in SOURCES},
        "metrics_note": "metrics = tập test closed-open-eyes (kiểm chứng lại được qua FaceMesh + crop_regions); metrics_by_source.mrl = 9 người MRL chưa thấy khi huấn luyện",
        "trained_at": trained_at,
    }
    write_json(MODELS_DIR / "eye_state.json", spec)
    np.savez(V2_DIR / "selected_predictions.npz", **dict(np.load(run / "onnx_predictions.npz", allow_pickle=True)))
    metrics_report = {
        "name": "eye_state",
        "version": VERSION,
        "architecture": best["arch"],
        "input_crop": "eye",
        "input_size": [64, 64],
        "color": "gray",
        "dataset": spec["dataset"],
        "evaluation": "ONNX FP32 onnxruntime CPU. closed-open-eyes: vùng cắt dgcore.face_geometry.crop_regions, prepare_array, trung bình xác suất 2 mắt mỗi ảnh. MRL và Ezra23: ảnh vùng mắt cắt sẵn, chỉ prepare_array (mỗi ảnh 1 mắt).",
        "classes": CLASSES,
        "accuracy": coe["accuracy"],
        "precision_macro": coe["precision_macro"],
        "recall_macro": coe["recall_macro"],
        "f1_macro": coe["f1_macro"],
        "specificity_macro": coe["specificity_macro"],
        "roc_auc": coe.get("roc_auc"),
        "per_class": coe["per_class"],
        "confusion_matrix": coe["confusion_matrix"],
        "confusion_matrix_labels": coe["confusion_matrix_labels"],
        "top_level_metrics_source": "closed-open-eyes test (3.299 ảnh, giống hệt tập test v1)",
        "test_by_source_fp32": best["test_fp32"],
        "test_by_source_int8": best["test_int8"],
        "val_by_source_fp32": best["val_fp32"],
        "val_weighted_f1": best["val_weighted_f1_fp32"],
        "mrl_test_breakdown_fp32": best["mrl_test_breakdown_fp32"],
        "int8_test_metrics": {key: best["test_int8"]["coe"][key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "int8_published": int8_ok,
        "int8_decision": int8_reason,
        "samples": {
            "train_crops": train_summary["train_crops"],
            "val_images": train_summary["val_images"],
            "test_images": {s: best["test_fp32"][s]["samples"] for s in SOURCES},
        },
        "split": split_summary,
        "seed": SEED,
        "training": {
            "optimizer": "AdamW",
            "learning_rate": train_summary["learning_rate"],
            "weight_decay": train_summary["weight_decay"],
            "label_smoothing": train_summary["label_smoothing"],
            "batch_size": train_summary["batch_size"],
            "max_epochs": train_summary["max_epochs"],
            "early_stopping_patience": train_summary["patience"],
            "samples_per_epoch": train_summary["samples_per_epoch"],
            "train_mix": train_summary["train_mix"],
            "early_stopping_monitor": "F1 macro val gộp có trọng số",
            "best_epoch": train_summary["best_epoch"],
            "epochs_run": train_summary["epochs_run"],
            "amp": "float16",
            "augmentation_train_only": "lật ngang, xoay ±15°, phóng/thu ±30%, dịch ±10%, gọng kính giả (10%), hồng ngoại giả lập: giảm tương phản + nâng sáng + điểm phản xạ đèn IR (25%), làm mờ Gauss 1–2 lần và mờ chuyển động (30%), giảm độ phân giải 2–4 lần (25%), tương phản/độ sáng/gamma, thiếu sáng ×0,3–0,65 (20%), nhiễu Gauss",
            "pretrained": "ImageNet (torchvision), conv đầu cộng trọng số 3 kênh thành 1 kênh xám" if best["arch"] != "small_cnn" else "khởi tạo ngẫu nhiên",
        },
        "model_selection": selection_reason,
        "trained_at": trained_at,
    }
    write_json(METRICS_DIR / "eye_state.json", metrics_report)
    comparison["published"] = True
    write_json(METRICS_DIR / "eye_state_comparison.json", comparison)
    quantization = {
        "name": "eye_state",
        "version": VERSION,
        "method": "onnxruntime quantize_static QDQ, trọng số QInt8; hiệu chỉnh 1.024 vùng mắt val (400 closed-open-eyes, 450 MRL, 174 Ezra23). Thử lần lượt các cấu hình đến khi độ chính xác val gộp VÀ val từng nguồn giảm ≤ 2 điểm %.",
        "selected_arch": best["arch"],
        "onnx_int8_published": int8_ok,
        "decision": int8_reason,
        "models": [
            {
                "arch": item["arch"],
                "fp32_mb": item["fp32_mb"],
                "int8_mb": item["int8_mb"],
                "test_accuracy_fp32_by_source": {s: item["test_fp32"][s]["accuracy"] for s in SOURCES},
                "test_accuracy_int8_by_source": {s: item["test_int8"][s]["accuracy"] for s in SOURCES},
                "test_accuracy_drop_points_by_source": {s: round((item["test_fp32"][s]["accuracy"] - item["test_int8"][s]["accuracy"]) * 100, 3) for s in SOURCES},
                "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"],
                "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
                "int8_config": item["int8_config"],
                "int8_meets_threshold_on_val": item["int8_meets_threshold_on_val"],
                "attempts": item["int8_attempts"],
            }
            for item in results
        ],
    }
    write_json(METRICS_DIR / "eye_state_quantization.json", quantization)
    v1_spec = read_json(MODELS_DIR / "_archive" / "eye_state_v1.json")
    v1_vs_v2 = {
        "name": "eye_state",
        "v1": {"version": v1_spec["version"], "architecture": v1_spec["architecture"], "files": {k: v.name for k, v in V1_FILES.items()}},
        "v2": {"version": VERSION, "architecture": best["arch"], "onnx_int8_published": int8_ok},
        "protocol": "Cùng tập test cho cả hai phiên bản: closed-open-eyes test (3.299 ảnh, giống v1), MRL 9 người test (16.954 ảnh, v2 chưa thấy những người này; v1 chưa thấy MRL), Ezra23 test (525 ảnh, chia theo ảnh gốc). Mọi số là onnxruntime CPU.",
        "test_sets": {s: {"label": SOURCE_LABELS[s], "images": best["test_fp32"][s]["samples"]} for s in SOURCES},
        "v1_fp32": {s: short_metrics(v1["fp32"][s]) for s in SOURCES},
        "v1_int8": {s: short_metrics(v1["int8"][s]) for s in SOURCES},
        "v2_fp32": {s: short_metrics(best["test_fp32"][s]) for s in SOURCES},
        "v2_int8": {s: short_metrics(best["test_int8"][s]) for s in SOURCES},
        "accuracy_change_points_fp32": {s: round((best["test_fp32"][s]["accuracy"] - v1["fp32"][s]["accuracy"]) * 100, 3) for s in SOURCES},
        "v1_fp32_mrl_breakdown": v1["fp32_mrl_breakdown"],
        "v2_fp32_mrl_breakdown": best["mrl_test_breakdown_fp32"],
        "v2_int8_published": int8_ok,
        "v2_int8_decision": int8_reason,
    }
    write_json(METRICS_DIR / "eye_state_v1_vs_v2.json", v1_vs_v2)
    plt = setup_matplotlib()
    for source in SOURCES:
        plot_confusion(plt, best["test_fp32"][source]["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn eye_state v2 ({ARCHITECTURE_LABELS[best['arch']]})\nTest {SOURCE_SHORT[source]}", FIGURES_DIR / f"eye_state_v2_confusion_{source}.png")
    plot_confusion(plt, coe["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn eye_state v2\n{ARCHITECTURE_LABELS[best['arch']]}, test closed-open-eyes", FIGURES_DIR / "eye_state_confusion_matrix.png")
    plot_curves(plt, results, FIGURES_DIR / "eye_state_v2_training_curves.png")
    plot_sources(plt, results, v1, FIGURES_DIR / "eye_state_v2_architecture_comparison.png")
    plot_v1_v2(plt, v1, best, FIGURES_DIR / "eye_state_v1_vs_v2.png")
    print(f"Đã công bố eye_state {VERSION}: {best['arch']}, int8 {'có' if int8_ok else 'không'}")


if __name__ == "__main__":
    main()
