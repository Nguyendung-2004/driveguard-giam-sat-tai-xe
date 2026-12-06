import argparse
import shutil
from datetime import datetime

import numpy as np
import torch

from common import PALETTE, classification_metrics, read_json, setup_matplotlib, write_json
from data_arrays import aggregate_probabilities
from export_eval import file_mb, plot_confusion, softmax_np
from models import ARCHITECTURE_LABELS, build_model, count_parameters
from onnx_tools import QUANT_CONFIGS, benchmark, export_onnx, make_session, quantize_int8, run_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, SEED
from train_eye_v3 import CLASSES, EYE_V3_DIR, SOURCES, VAL_WEIGHTS, load_source

VERSION = "3.0.0"
INT8_MAX_DROP = 0.02
SELECTION_TOLERANCE = 0.003
CLASS_LABELS = {"closed": "Mắt nhắm", "open": "Mắt mở"}
SOURCE_SHORT = {"coe": "closed-open-eyes (AI)", "mrl": "MRL (IR thật)", "ezra": "Ezra23 (thật)", "dmd": "DMD (tài xế thật)"}
ARCHIVE = MODELS_DIR / "_archive"
V2_FILES = {"fp32": ARCHIVE / "eye_state_v2_fp32.onnx", "int8": ARCHIVE / "eye_state_v2_int8.onnx"}
GAZE_PER_BIN = 700


def archive_v2():
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    spec = read_json(MODELS_DIR / "eye_state.json")
    if spec.get("version", "").startswith("2"):
        for name in ("eye_state.json", "eye_state_fp32.onnx", "eye_state_int8.onnx"):
            target = ARCHIVE / name.replace("eye_state", "eye_state_v2", 1)
            if (MODELS_DIR / name).exists() and not target.exists():
                shutil.copyfile(MODELS_DIR / name, target)
        for name in ("eye_state.json", "eye_state_comparison.json", "eye_state_quantization.json", "eye_state_external_dmd.json"):
            source = METRICS_DIR / name
            target = METRICS_DIR / name.replace("eye_state", "eye_state_v2", 1)
            if source.exists() and not target.exists():
                shutil.copyfile(source, target)


def probabilities(session, data):
    return aggregate_probabilities(softmax_np(run_session(session, data["x"], batch_size=512).astype(np.float64)), data["image_index"], len(data["labels"]))


def metrics_for(session, data):
    p = probabilities(session, data)
    return classification_metrics(data["labels"], p.argmax(axis=1), CLASSES, p)


def evaluate_all(session, splits):
    return {split: {source: metrics_for(session, data[source]) for source in SOURCES} for split, data in splits.items()}


def weighted(per_source, key="f1_macro"):
    return round(sum(VAL_WEIGHTS[s] * per_source[s][key] for s in SOURCES), 6)


def short(metrics):
    return {
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "closed_recall": metrics["per_class"]["closed"]["recall"],
        "closed_precision": metrics["per_class"]["closed"]["precision"],
        "open_recall": metrics["per_class"]["open"]["recall"],
        "samples": metrics["samples"],
    }


def calibration_set(val):
    rng = np.random.default_rng(SEED)
    counts = {"coe": 300, "mrl": 350, "ezra": 124, "dmd": 250}
    parts = []
    for source in SOURCES:
        x = val[source]["x"]
        parts.append(x[np.sort(rng.choice(len(x), size=min(counts[source], len(x)), replace=False))])
    return np.concatenate(parts).astype(np.float32)


def evaluate_arch(arch, val, test, force):
    run = EYE_V3_DIR / "runs" / arch
    cached = run / "eval_summary.json"
    if cached.exists() and not force:
        return read_json(cached)
    summary = read_json(run / "train_summary.json")
    model = build_model(arch, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    fp32_path = run / f"eye_state_v3_{arch}_fp32.onnx"
    export_onnx(model, 1, [64, 64], fp32_path)
    fp32 = make_session(fp32_path, threads=4)
    sample = test["dmd"]["x"][:64]
    with torch.no_grad():
        reference = model(torch.from_numpy(sample)).numpy()
    diff = float(np.max(np.abs(reference - fp32.run(["logits"], {"input": sample})[0])))
    fp32_result = evaluate_all(fp32, {"val": val, "test": test})
    attempts, chosen = [], None
    calibration = calibration_set(val)
    for config in QUANT_CONFIGS:
        candidate = run / f"eye_state_v3_{arch}_int8_{config['name']}.onnx"
        excluded = quantize_int8(fp32_path, candidate, calibration, config)
        session = make_session(candidate, threads=4)
        val_int8 = {source: metrics_for(session, val[source]) for source in SOURCES}
        drops = {source: round(fp32_result["val"][source]["accuracy"] - val_int8[source]["accuracy"], 6) for source in SOURCES}
        passed = all(value <= INT8_MAX_DROP for value in drops.values())
        attempts.append({"config": config["name"], "excluded_nodes": excluded, "val_accuracy_drop_by_source": drops, "passed": passed, "path": candidate})
        if passed:
            chosen = attempts[-1]
            break
    passed = chosen is not None
    if chosen is None:
        chosen = min(attempts, key=lambda item: max(item["val_accuracy_drop_by_source"].values()))
    int8_path = run / f"eye_state_v3_{arch}_int8.onnx"
    shutil.copyfile(chosen["path"], int8_path)
    for attempt in attempts:
        if attempt["path"].exists():
            attempt["path"].unlink()
        attempt["path"] = attempt["path"].name
    int8_result = evaluate_all(make_session(int8_path, threads=4), {"val": val, "test": test})
    fp32_ms, _ = benchmark(make_session(fp32_path, threads=1), sample[:2])
    int8_ms, _ = benchmark(make_session(int8_path, threads=1), sample[:2])
    result = {
        "arch": arch,
        "arch_label": ARCHITECTURE_LABELS[arch],
        "parameters": count_parameters(model),
        "best_epoch": summary["best_epoch"],
        "epochs_run": summary["epochs_run"],
        "train_seconds": summary["train_seconds"],
        "onnx_vs_torch_max_abs_diff": diff,
        "val_fp32": fp32_result["val"],
        "test_fp32": fp32_result["test"],
        "val_int8": int8_result["val"],
        "test_int8": int8_result["test"],
        "val_weighted_f1_fp32": weighted(fp32_result["val"]),
        "int8_config": chosen["config"],
        "int8_meets_threshold_on_val": passed,
        "int8_attempts": attempts,
        "fp32_mb": file_mb(fp32_path),
        "int8_mb": file_mb(int8_path),
        "fp32_ms_per_frame_median": round(fp32_ms, 4),
        "int8_ms_per_frame_median": round(int8_ms, 4),
        "history": summary["history"],
        "train_crops": summary["train_crops"],
    }
    write_json(cached, result)
    t = result["test_fp32"]
    print(f"{arch}: val_w {result['val_weighted_f1_fp32']:.4f} | test " + " ".join(f"{s} {t[s]['accuracy']:.4f}" for s in SOURCES) + f" | int8 đạt={passed} | diff {diff:.2e}", flush=True)
    return result


def gaze_down(sessions):
    from eval_gaze_down import evaluate_mpii

    report, _, _ = evaluate_mpii(sessions, GAZE_PER_BIN)
    return {key: report[key] for key in ("overall", "gaze_down_ge_15deg", "by_gaze_down_angle", "images_evaluated")}


def plot_v2_v3(plt, v2_test, best, gaze, path):
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    positions = np.arange(len(SOURCES))
    series = [("v2 FP32", v2_test), ("v3 FP32", best["test_fp32"]), ("v3 INT8", best["test_int8"])]
    for index, (name, table) in enumerate(series):
        values = [table[s]["accuracy"] for s in SOURCES]
        bars = axes[0].bar(positions + (index - 1) * 0.26, values, 0.26, color=PALETTE[index], label=name)
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_xticks(positions, [SOURCE_SHORT[s] for s in SOURCES], fontsize=8)
    axes[0].set_ylim(0.85, 1.02)
    axes[0].set_title("Accuracy tập kiểm thử theo nguồn")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    labels = list(gaze["by_gaze_down_angle"].keys())
    positions = np.arange(len(labels))
    for index, name in enumerate(("v2_fp32", "v3_fp32")):
        values = [gaze["by_gaze_down_angle"][label].get(f"{name}_closed_rate", 0.0) for label in labels]
        axes[1].bar(positions + (index - 0.5) * 0.38, values, 0.38, color=PALETTE[index], label=name.replace("_", " ").upper())
    axes[1].set_xticks(positions, labels, fontsize=8)
    axes[1].set_xlabel("Góc nhìn xuống")
    axes[1].set_ylabel("Tỷ lệ mắt mở bị báo nhắm")
    axes[1].set_title("MPIIGaze: báo nhắm giả khi nhìn xuống (thấp hơn là tốt)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    figure.suptitle("eye_state v2 so với v3")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="+", default=["resnet18", "small_cnn", "mobilenet_v3_small"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    archive_v2()
    val = {s: load_source(s, "val") for s in SOURCES}
    test = {s: load_source(s, "test") for s in SOURCES}
    v2 = {precision: evaluate_all(make_session(path, threads=4), {"val": val, "test": test}) for precision, path in V2_FILES.items() if path.exists()}
    for precision, item in v2.items():
        print(f"v2 {precision}: test " + " ".join(f"{s} {item['test'][s]['accuracy']:.4f}" for s in SOURCES) + f" | val_w {weighted(item['val']):.4f}", flush=True)
    results = [evaluate_arch(arch, val, test, args.force) for arch in args.archs if (EYE_V3_DIR / "runs" / arch / "train_summary.json").exists()]
    top = max(item["val_weighted_f1_fp32"] for item in results)
    contenders = [item for item in results if item["val_weighted_f1_fp32"] >= top - SELECTION_TOLERANCE]
    best = min(contenders, key=lambda item: (not item["int8_meets_threshold_on_val"], item["int8_ms_per_frame_median"] if item["int8_meets_threshold_on_val"] else item["fp32_ms_per_frame_median"]))
    selection = (
        f"Điểm chọn = F1 macro val gộp có trọng số ({', '.join(f'{s} {w}' for s, w in VAL_WEIGHTS.items())}); các kiến trúc cách mức cao nhất ≤ {SELECTION_TOLERANCE} coi là tương đương, "
        f"ưu tiên INT8 đạt (accuracy val từng nguồn giảm ≤ 2 điểm %), rồi thời gian CPU nhanh nhất. Chỉ dùng val. Kết quả: {best['arch']} (điểm val {best['val_weighted_f1_fp32']:.4f})."
    )
    int8_ok = best["int8_meets_threshold_on_val"] and all(best["test_fp32"][s]["accuracy"] - best["test_int8"][s]["accuracy"] <= INT8_MAX_DROP for s in SOURCES)
    run = EYE_V3_DIR / "runs" / best["arch"]
    gaze = gaze_down({"v2_fp32": make_session(V2_FILES["fp32"], threads=4), "v3_fp32": make_session(run / f"eye_state_v3_{best['arch']}_fp32.onnx", threads=4)})
    print(f"MPIIGaze báo nhắm giả: tổng {gaze['overall']}, nhìn xuống ≥ 15° {gaze['gaze_down_ge_15deg']}", flush=True)
    comparison = {
        "name": "eye_state",
        "version": VERSION,
        "selection_rule": selection,
        "selected": best["arch"],
        "v2_reference": {p: {"val_weighted_f1_same_rule": weighted(item["val"]), "test_by_source": {s: short(item["test"][s]) for s in SOURCES}} for p, item in v2.items()},
        "architectures": [
            {
                "arch": item["arch"], "arch_label": item["arch_label"], "parameters": item["parameters"], "best_epoch": item["best_epoch"], "epochs_run": item["epochs_run"], "train_seconds": item["train_seconds"],
                "val_weighted_f1": item["val_weighted_f1_fp32"],
                "test_fp32_by_source": {s: short(item["test_fp32"][s]) for s in SOURCES},
                "test_int8_by_source": {s: short(item["test_int8"][s]) for s in SOURCES},
                "int8_meets_threshold_on_val": item["int8_meets_threshold_on_val"],
                "fp32_mb": item["fp32_mb"], "int8_mb": item["int8_mb"],
                "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"], "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
            }
            for item in results
        ],
        "gaze_down_mpiigaze": gaze,
    }
    write_json(METRICS_DIR / "eye_state_v3_comparison_candidates.json", comparison)
    print(selection)
    print("INT8 đạt" if int8_ok else "INT8 không đạt")
    if not args.publish:
        return
    shutil.copyfile(run / f"eye_state_v3_{best['arch']}_fp32.onnx", MODELS_DIR / "eye_state_fp32.onnx")
    if int8_ok:
        shutil.copyfile(run / f"eye_state_v3_{best['arch']}_int8.onnx", MODELS_DIR / "eye_state_int8.onnx")
    elif (MODELS_DIR / "eye_state_int8.onnx").exists():
        (MODELS_DIR / "eye_state_int8.onnx").unlink()
    trained_at = datetime.now().replace(microsecond=0).isoformat()
    spec = read_json(ARCHIVE / "eye_state_v2.json")
    coe = best["test_fp32"]["coe"]
    spec.update({
        "version": VERSION,
        "architecture": best["arch"],
        "onnx_int8": "eye_state_int8.onnx" if int8_ok else None,
        "dataset": "closed-open-eyes (ảnh AI) + MRL Eye (hồng ngoại thật, chia theo người) + Ezra23 (ảnh thật) + DMD Drowsiness (video tài xế thật, chia theo người)",
        "metrics": {k: coe[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "metrics_by_source": {s: {k: best["test_fp32"][s][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")} for s in SOURCES},
        "metrics_note": "metrics = tập test closed-open-eyes (giống v1/v2); metrics_by_source gồm MRL 9 người chưa thấy, Ezra23 và DMD 3 tài xế chưa thấy",
        "trained_at": trained_at,
    })
    write_json(MODELS_DIR / "eye_state.json", spec)
    report = read_json(METRICS_DIR / "eye_state_v2.json")
    train_summary = read_json(run / "train_summary.json")
    report.update({
        "version": VERSION,
        "architecture": best["arch"],
        "dataset": spec["dataset"],
        "accuracy": coe["accuracy"], "precision_macro": coe["precision_macro"], "recall_macro": coe["recall_macro"], "f1_macro": coe["f1_macro"],
        "specificity_macro": coe.get("specificity_macro"), "roc_auc": coe.get("roc_auc"),
        "per_class": coe["per_class"], "confusion_matrix": coe["confusion_matrix"], "confusion_matrix_labels": coe["confusion_matrix_labels"],
        "top_level_metrics_source": "closed-open-eyes test (giống v1/v2)",
        "test_by_source_fp32": best["test_fp32"], "test_by_source_int8": best["test_int8"], "val_by_source_fp32": best["val_fp32"],
        "val_weighted_f1": best["val_weighted_f1_fp32"],
        "int8_test_metrics": {k: best["test_int8"]["coe"][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "int8_published": int8_ok,
        "v2_on_same_tests": comparison["v2_reference"],
        "gaze_down_mpiigaze": gaze,
        "split_dmd": read_json(EYE_V3_DIR.parent / "dmd" / "split_summary.json")["split_counts"],
        "training": {k: train_summary[k] for k in ("learning_rate", "weight_decay", "label_smoothing", "batch_size", "max_epochs", "patience", "samples_per_epoch", "train_mix", "val_weights", "best_epoch", "epochs_run", "train_crops")},
        "model_selection": selection,
        "trained_at": trained_at,
    })
    write_json(METRICS_DIR / "eye_state.json", report)
    comparison["published"] = True
    write_json(METRICS_DIR / "eye_state_comparison.json", comparison)
    write_json(METRICS_DIR / "eye_state_v2_vs_v3.json", {
        "name": "eye_state",
        "protocol": "Cùng tập test từng nguồn; DMD test = 3 tài xế thật không có trong train/val; MPIIGaze chỉ đánh giá (mắt mở, nhìn xuống)",
        "v2": {p: {s: short(item["test"][s]) for s in SOURCES} for p, item in v2.items()},
        "v3_fp32": {s: short(best["test_fp32"][s]) for s in SOURCES},
        "v3_int8": {s: short(best["test_int8"][s]) for s in SOURCES},
        "gaze_down_mpiigaze": gaze,
    })
    plt = setup_matplotlib()
    plot_confusion(plt, best["test_fp32"]["dmd"]["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn eye_state v3 ({ARCHITECTURE_LABELS[best['arch']]})\nTest DMD, 3 tài xế thật chưa thấy", FIGURES_DIR / "eye_state_v3_confusion_dmd.png")
    if "fp32" in v2:
        plot_v2_v3(plt, v2["fp32"]["test"], best, gaze, FIGURES_DIR / "eye_state_v2_vs_v3.png")
    print(f"Đã công bố eye_state {VERSION}: {best['arch']}, int8 {'có' if int8_ok else 'không'}")


if __name__ == "__main__":
    main()
