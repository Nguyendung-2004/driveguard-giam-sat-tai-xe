import argparse
import shutil
from datetime import datetime

import numpy as np
import torch

from common import PALETTE, classification_metrics, read_json, setup_matplotlib, write_json
from export_eval import file_mb, plot_confusion, softmax_np
from export_eval_yawn_v2 import probabilities_for, short
from models import ARCHITECTURE_LABELS, build_model, count_parameters
from onnx_tools import QUANT_CONFIGS, benchmark, export_onnx, make_session, quantize_int8, run_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, SEED
from train_yawn_v3 import CLASSES, DMD_CACHE_DIR, SOURCES, VAL_WEIGHTS, YAWN_V3_DIR, load_source

VERSION = "3.0.0"
INT8_MAX_DROP = 0.02
SELECTION_TOLERANCE = 0.003
EVENT_MIN_SHARE = 1 / 3
CLASS_LABELS = {"no_yawn": "Không ngáp", "yawn": "Ngáp"}
SOURCE_SHORT = {"yp": "yawning-people (ảnh AI)", "bigamma": "bigamma (video AI)", "dmd": "DMD (tài xế thật)"}
ARCHIVE = MODELS_DIR / "_archive"
V2_FILES = {"fp32": ARCHIVE / "yawn_v2_fp32.onnx", "int8": ARCHIVE / "yawn_v2_int8.onnx"}
MAR_THRESHOLD = 0.5


def archive_v2_models():
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    spec = read_json(MODELS_DIR / "yawn.json")
    if spec.get("version", "").startswith("2"):
        for name in ("yawn.json", "yawn_fp32.onnx", "yawn_int8.onnx"):
            target = ARCHIVE / name.replace("yawn", "yawn_v2", 1)
            if (MODELS_DIR / name).exists() and not target.exists():
                shutil.copyfile(MODELS_DIR / name, target)


def dmd_details(data, probabilities, hand):
    predicted = probabilities.argmax(axis=1) == 1
    events = {}
    for video, event, flag in zip(data["videos"], data["event"], predicted):
        if event >= 0:
            events.setdefault((video, int(event)), []).append(bool(flag))
    detected = sum(1 for flags in events.values() if np.mean(flags) >= EVENT_MIN_SHARE)
    negatives = data["labels"] == 0
    talking = negatives & (data["mar"] >= 0.3)
    return {
        "yawn_events": len(events),
        "yawn_events_detected": int(detected),
        "event_rule": f"một lần ngáp được tính là bắt được khi ≥ {EVENT_MIN_SHARE:.2f} số khung ngáp của lần đó bị báo ngáp",
        "false_yawn_rate_all_negatives": round(float(predicted[negatives].mean()), 6),
        "false_yawn_rate_mouth_open_negatives": round(float(predicted[talking].mean()), 6) if talking.any() else None,
        "mouth_open_negative_frames": int(talking.sum()),
        "hand_covered_frames": int(len(hand["x"])),
        "hand_covered_predicted_yawn_rate": round(float(hand["predicted"].mean()), 6) if len(hand["x"]) else None,
    }


def run_all(session, val, test, hands):
    result = {"val": {}, "test": {}, "probabilities": {}}
    for split, per_source in (("val", val), ("test", test)):
        for source in SOURCES:
            probabilities = probabilities_for(session, per_source[source])
            result[split][source] = classification_metrics(per_source[source]["labels"], probabilities.argmax(axis=1), CLASSES, probabilities)
            result["probabilities"][f"{split}_{source}"] = probabilities
    for split, per_source in (("val", val), ("test", test)):
        hand = hands[split]
        hand_predicted = run_session(session, hand["x"], batch_size=256).argmax(axis=1) == 1 if len(hand["x"]) else np.zeros(0, dtype=bool)
        result[f"dmd_{split}_details"] = dmd_details(per_source["dmd"], result["probabilities"][f"{split}_dmd"], {"x": hand["x"], "predicted": hand_predicted})
    return result


def weighted(per_source, key="f1_macro"):
    return round(sum(VAL_WEIGHTS[s] * per_source[s][key] for s in SOURCES), 6)


def calibration(val):
    rng = np.random.default_rng(SEED)
    parts = []
    for source, size in (("yp", 400), ("bigamma", 300), ("dmd", 324)):
        x = val[source]["x"]
        parts.append(x[np.sort(rng.choice(len(x), size=min(size, len(x)), replace=False))])
    return np.concatenate(parts).astype(np.float32)


def evaluate_arch(arch, val, test, hands, force):
    run = YAWN_V3_DIR / "runs" / arch
    cached = run / "eval_summary.json"
    if cached.exists() and not force:
        return read_json(cached)
    summary = read_json(run / "train_summary.json")
    model = build_model(arch, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    fp32_path = run / f"yawn_v3_{arch}_fp32.onnx"
    export_onnx(model, 1, [96, 96], fp32_path)
    fp32 = make_session(fp32_path, threads=4)
    sample = test["dmd"]["x"][:64]
    with torch.no_grad():
        reference = model(torch.from_numpy(sample)).numpy()
    diff = float(np.max(np.abs(reference - fp32.run(["logits"], {"input": sample})[0])))
    fp32_result = run_all(fp32, val, test, hands)
    attempts, chosen = [], None
    calibration_x = calibration(val)
    for config in QUANT_CONFIGS:
        candidate = run / f"yawn_v3_{arch}_int8_{config['name']}.onnx"
        excluded = quantize_int8(fp32_path, candidate, calibration_x, config)
        session = make_session(candidate, threads=4)
        drops = {}
        for source in SOURCES:
            probabilities = probabilities_for(session, val[source])
            metrics = classification_metrics(val[source]["labels"], probabilities.argmax(axis=1), CLASSES, probabilities)
            drops[source] = {"accuracy": round(fp32_result["val"][source]["accuracy"] - metrics["accuracy"], 6), "f1_macro": round(fp32_result["val"][source]["f1_macro"] - metrics["f1_macro"], 6)}
        passed = all(value <= INT8_MAX_DROP for d in drops.values() for value in d.values())
        attempts.append({"config": config["name"], "excluded_nodes": excluded, "val_drop_by_source": drops, "passed": passed, "path": candidate})
        if passed:
            chosen = attempts[-1]
            break
    passed = chosen is not None
    if chosen is None:
        chosen = min(attempts, key=lambda item: max(v for d in item["val_drop_by_source"].values() for v in d.values()))
    int8_path = run / f"yawn_v3_{arch}_int8.onnx"
    shutil.copyfile(chosen["path"], int8_path)
    for attempt in attempts:
        if attempt["path"].exists():
            attempt["path"].unlink()
        attempt["path"] = attempt["path"].name
    int8_result = run_all(make_session(int8_path, threads=4), val, test, hands)
    fp32_ms, _ = benchmark(make_session(fp32_path, threads=1), sample[:1])
    int8_ms, _ = benchmark(make_session(int8_path, threads=1), sample[:1])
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
        "dmd_val_details_fp32": fp32_result["dmd_val_details"],
        "dmd_test_details_fp32": fp32_result["dmd_test_details"],
        "dmd_test_details_int8": int8_result["dmd_test_details"],
        "val_weighted_f1_fp32": weighted(fp32_result["val"]),
        "int8_config": chosen["config"],
        "int8_meets_threshold_on_val": passed,
        "int8_attempts": attempts,
        "fp32_mb": file_mb(fp32_path),
        "int8_mb": file_mb(int8_path),
        "fp32_ms_per_frame_median": round(fp32_ms, 4),
        "int8_ms_per_frame_median": round(int8_ms, 4),
        "history": summary["history"],
        "train_samples": summary["train_samples"],
    }
    write_json(cached, result)
    dmd = result["test_fp32"]["dmd"]
    print(
        f"{arch}: val_w {result['val_weighted_f1_fp32']:.4f} | test dmd f1 {dmd['f1_macro']:.4f} rec {dmd['per_class']['yawn']['recall']:.3f} spec {dmd['per_class']['no_yawn']['recall']:.3f} "
        f"| yp acc {result['test_fp32']['yp']['accuracy']:.4f} | int8 đạt={passed} | diff {diff:.2e}",
        flush=True,
    )
    return result


def evaluate_reference(path, val, test, hands):
    session = make_session(path, threads=4)
    result = run_all(session, val, test, hands)
    return {"test": result["test"], "val": result["val"], "dmd_test_details": result["dmd_test_details"], "dmd_val_details": result["dmd_val_details"]}


def mar_baseline(data):
    predicted = (data["mar"] > MAR_THRESHOLD).astype(int)
    metrics = classification_metrics(data["labels"], predicted, CLASSES)
    return {k: metrics[k] for k in ("accuracy", "f1_macro")} | {"yawn_recall": metrics["per_class"]["yawn"]["recall"], "no_yawn_recall": metrics["per_class"]["no_yawn"]["recall"]}


def plot_v2_v3(plt, v2, best, path):
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    metrics = [
        ("DMD F1 macro", lambda t, d: t["dmd"]["f1_macro"]),
        ("DMD recall ngáp", lambda t, d: t["dmd"]["per_class"]["yawn"]["recall"]),
        ("DMD specificity", lambda t, d: t["dmd"]["per_class"]["no_yawn"]["recall"]),
        ("DMD lần ngáp bắt được", lambda t, d: d["yawn_events_detected"] / max(1, d["yawn_events"])),
        ("yawning-people acc", lambda t, d: t["yp"]["accuracy"]),
        ("bigamma F1", lambda t, d: t["bigamma"]["f1_macro"]),
    ]
    series = [("v2 FP32", v2["fp32"]["test"], v2["fp32"]["dmd_test_details"]), ("v3 FP32", best["test_fp32"], best["dmd_test_details_fp32"]), ("v3 INT8", best["test_int8"], best["dmd_test_details_int8"])]
    positions = np.arange(len(metrics))
    width = 0.26
    for index, (name, table, details) in enumerate(series):
        values = [getter(table, details) for _, getter in metrics]
        bars = axes[0].bar(positions + (index - 1) * width, values, width, color=PALETTE[index], label=name)
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_xticks(positions, [label for label, _ in metrics], fontsize=8, rotation=20, ha="right")
    axes[0].set_ylim(0.0, 1.15)
    axes[0].set_title("Tập kiểm thử theo nguồn")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    labels = ["Mọi khung không ngáp", "Không ngáp, miệng mở\n(MAR ≥ 0,3: nói, cười)", "Ngáp có tay che miệng"]
    keys = ["false_yawn_rate_all_negatives", "false_yawn_rate_mouth_open_negatives", "hand_covered_predicted_yawn_rate"]
    positions = np.arange(len(labels))
    for index, (name, details) in enumerate([("v2 FP32", v2["fp32"]["dmd_test_details"]), ("v3 FP32", best["dmd_test_details_fp32"])]):
        values = [details[key] or 0.0 for key in keys]
        bars = axes[1].bar(positions + (index - 0.5) * 0.38, values, 0.38, color=PALETTE[index], label=name)
        for bar, value in zip(bars, values):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(positions, labels, fontsize=8)
    axes[1].set_ylabel("Tỷ lệ khung bị báo ngáp")
    axes[1].set_title("DMD test: báo ngáp trên khung không ngáp / tay che miệng")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    figure.suptitle("yawn v2 so với v3 trên tài xế thật chưa thấy khi huấn luyện (DMD)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="+", default=["small_cnn", "mobilenet_v3_small", "resnet18"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    archive_v2_models()
    val = {s: load_source(s, "val") for s in SOURCES}
    test = {s: load_source(s, "test") for s in SOURCES}
    hands = {split: dict(np.load(DMD_CACHE_DIR / f"dmd_yawn_hand_{split}_96x96.npz")) for split in ("val", "test")}
    v2 = {precision: evaluate_reference(path, val, test, hands) for precision, path in V2_FILES.items() if path.exists()}
    for precision, item in v2.items():
        details = item["dmd_test_details"]
        print(f"v2 {precision} trên DMD test: f1 {item['test']['dmd']['f1_macro']:.4f} rec {item['test']['dmd']['per_class']['yawn']['recall']:.3f} spec {item['test']['dmd']['per_class']['no_yawn']['recall']:.3f} lần ngáp {details['yawn_events_detected']}/{details['yawn_events']}", flush=True)
    results = [evaluate_arch(arch, val, test, hands, args.force) for arch in args.archs if (YAWN_V3_DIR / "runs" / arch / "train_summary.json").exists()]
    top = max(item["val_weighted_f1_fp32"] for item in results)
    contenders = [item for item in results if item["val_weighted_f1_fp32"] >= top - SELECTION_TOLERANCE]
    best = min(contenders, key=lambda item: (not item["int8_meets_threshold_on_val"], item["int8_ms_per_frame_median"] if item["int8_meets_threshold_on_val"] else item["fp32_ms_per_frame_median"]))
    selection = (
        f"Điểm chọn = F1 macro val gộp có trọng số (yawning-people {VAL_WEIGHTS['yp']}, bigamma {VAL_WEIGHTS['bigamma']}, DMD {VAL_WEIGHTS['dmd']}); các kiến trúc cách mức cao nhất ≤ {SELECTION_TOLERANCE} coi là tương đương, "
        f"ưu tiên INT8 đạt (accuracy và F1 val từng nguồn giảm ≤ 2 điểm %), rồi thời gian CPU nhanh nhất. Chỉ dùng val. Kết quả: {best['arch']} (điểm val {best['val_weighted_f1_fp32']:.4f})."
    )
    int8_ok = best["int8_meets_threshold_on_val"] and all(best["test_fp32"][s]["accuracy"] - best["test_int8"][s]["accuracy"] <= INT8_MAX_DROP for s in SOURCES)
    v2_val_weighted = weighted(v2["fp32"]["val"]) if "fp32" in v2 else None
    comparison = {
        "name": "yawn",
        "version": VERSION,
        "selection_rule": selection,
        "selected": best["arch"],
        "data_note": "DMD là video tài xế THẬT (camera RealSense cận mặt, 13 người, chia theo người); yawning-people là ảnh AI, bigamma là video AI",
        "v2_reference_fp32": {"val_weighted_f1_same_rule": v2_val_weighted, "test_by_source": {s: short(v2["fp32"]["test"][s]) for s in SOURCES}, "dmd_test_details": v2["fp32"]["dmd_test_details"]} if "fp32" in v2 else None,
        "architectures": [
            {
                "arch": item["arch"], "arch_label": item["arch_label"], "parameters": item["parameters"], "best_epoch": item["best_epoch"], "epochs_run": item["epochs_run"], "train_seconds": item["train_seconds"],
                "val_weighted_f1": item["val_weighted_f1_fp32"],
                "val_by_source": {s: short(item["val_fp32"][s]) for s in SOURCES},
                "test_fp32_by_source": {s: short(item["test_fp32"][s]) for s in SOURCES},
                "test_int8_by_source": {s: short(item["test_int8"][s]) for s in SOURCES},
                "dmd_test_details_fp32": item["dmd_test_details_fp32"],
                "int8_meets_threshold_on_val": item["int8_meets_threshold_on_val"],
                "fp32_mb": item["fp32_mb"], "int8_mb": item["int8_mb"],
                "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"], "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
            }
            for item in results
        ],
        "mar_baseline_dmd_test": mar_baseline(test["dmd"]),
    }
    write_json(METRICS_DIR / "yawn_v3_comparison_candidates.json", comparison)
    print(selection)
    print("INT8 đạt" if int8_ok else "INT8 không đạt ngưỡng")
    if not args.publish:
        return
    for name in ("yawn", "yawn_comparison", "yawn_quantization", "yawn_v1_vs_v2"):
        source = METRICS_DIR / f"{name}.json"
        target = METRICS_DIR / f"{name.replace('yawn', 'yawn_v2', 1)}.json" if name != "yawn_v1_vs_v2" else None
        if target is not None and source.exists() and not target.exists():
            shutil.copyfile(source, target)
    run = YAWN_V3_DIR / "runs" / best["arch"]
    shutil.copyfile(run / f"yawn_v3_{best['arch']}_fp32.onnx", MODELS_DIR / "yawn_fp32.onnx")
    if int8_ok:
        shutil.copyfile(run / f"yawn_v3_{best['arch']}_int8.onnx", MODELS_DIR / "yawn_int8.onnx")
    elif (MODELS_DIR / "yawn_int8.onnx").exists():
        (MODELS_DIR / "yawn_int8.onnx").unlink()
    trained_at = datetime.now().replace(microsecond=0).isoformat()
    old_spec = read_json(ARCHIVE / "yawn_v2.json")
    dmd = best["test_fp32"]["dmd"]
    spec = {
        "name": "yawn", "task": "classification", "version": VERSION, "architecture": best["arch"],
        "onnx_fp32": "yawn_fp32.onnx", "onnx_int8": "yawn_int8.onnx" if int8_ok else None,
        "input_name": "input", "output_name": "logits", "input_crop": "mouth", "input_size": [96, 96], "color": "gray", "mean": [0.5], "std": [0.5],
        "classes": CLASSES, "class_to_signal": {"yawn": "yawn"}, "run_every_n_frames": old_spec.get("run_every_n_frames", 2),
        "dataset": "DMD Drowsiness (Vicomtech, video tài xế thật, chia theo người) + c3rl/yawning-people (ảnh AI) + bigamma cabin videos (video AI, chia theo nhóm danh tính)",
        "metrics": {k: dmd[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "metrics_by_source": {s: {k: best["test_fp32"][s][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")} for s in SOURCES},
        "metrics_note": "metrics = khung vùng miệng của tài xế DMD thuộc tập test (người chưa thấy khi huấn luyện); metrics_by_source gồm thêm yawning-people và bigamma",
        "trained_at": trained_at,
    }
    write_json(MODELS_DIR / "yawn.json", spec)
    split_summary = read_json(DMD_CACHE_DIR.parent / "split_summary.json")
    train_summary = read_json(run / "train_summary.json")
    write_json(METRICS_DIR / "yawn.json", {
        "name": "yawn", "version": VERSION, "architecture": best["arch"], "dataset": spec["dataset"], "data_note": comparison["data_note"],
        "evaluation": "ONNX FP32 onnxruntime CPU; vùng miệng cắt bằng dgcore.face_geometry.crop_regions trên khung gốc",
        "classes": CLASSES,
        "accuracy": dmd["accuracy"], "precision_macro": dmd["precision_macro"], "recall_macro": dmd["recall_macro"], "f1_macro": dmd["f1_macro"], "specificity_macro": dmd.get("specificity_macro"), "roc_auc": dmd.get("roc_auc"),
        "per_class": dmd["per_class"], "confusion_matrix": dmd["confusion_matrix"], "confusion_matrix_labels": dmd["confusion_matrix_labels"],
        "top_level_metrics_source": "DMD test (tài xế thật chưa thấy)",
        "test_by_source_fp32": best["test_fp32"], "test_by_source_int8": best["test_int8"], "val_by_source_fp32": best["val_fp32"],
        "dmd_test_details_fp32": best["dmd_test_details_fp32"], "dmd_test_details_int8": best["dmd_test_details_int8"],
        "v2_on_same_tests": comparison["v2_reference_fp32"],
        "mar_baseline_dmd_test": comparison["mar_baseline_dmd_test"],
        "verify_reference": {"source": "yawning-people test (verify_specs chạy lại từ ảnh gốc qua FaceMesh)", "accuracy": best["test_fp32"]["yp"]["accuracy"], "int8_accuracy": best["test_int8"]["yp"]["accuracy"]},
        "int8_test_metrics": {k: best["test_int8"]["dmd"][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "int8_published": int8_ok,
        "split_dmd": split_summary,
        "training": {k: train_summary[k] for k in ("learning_rate", "weight_decay", "label_smoothing", "batch_size", "max_epochs", "patience", "samples_per_epoch", "train_mix", "val_weights", "best_epoch", "epochs_run", "train_samples")},
        "model_selection": selection, "trained_at": trained_at, "seed": SEED,
    })
    comparison["published"] = True
    write_json(METRICS_DIR / "yawn_comparison.json", comparison)
    write_json(METRICS_DIR / "yawn_v2_vs_v3.json", {
        "name": "yawn",
        "protocol": "Cùng tập test: DMD (khung của tài xế thật thuộc tập test, chưa thấy khi huấn luyện), yawning-people test, bigamma test",
        "v2": {p: {"test": {s: short(item["test"][s]) for s in SOURCES}, "dmd_test_details": item["dmd_test_details"]} for p, item in v2.items()},
        "v3_fp32": {"test": {s: short(best["test_fp32"][s]) for s in SOURCES}, "dmd_test_details": best["dmd_test_details_fp32"]},
        "v3_int8": {"test": {s: short(best["test_int8"][s]) for s in SOURCES}, "dmd_test_details": best["dmd_test_details_int8"]},
        "v3_int8_published": int8_ok,
    })
    plt = setup_matplotlib()
    plot_confusion(plt, dmd["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn yawn v3 ({ARCHITECTURE_LABELS[best['arch']]})\nTest DMD, tài xế thật chưa thấy", FIGURES_DIR / "yawn_v3_confusion_dmd.png")
    if "fp32" in v2:
        plot_v2_v3(plt, v2, best, FIGURES_DIR / "yawn_v2_vs_v3.png")
    print(f"Đã công bố yawn {VERSION}: {best['arch']}, int8 {'có' if int8_ok else 'không'}")


if __name__ == "__main__":
    main()
