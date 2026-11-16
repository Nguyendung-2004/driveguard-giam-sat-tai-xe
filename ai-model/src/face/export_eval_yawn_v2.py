import argparse
import shutil
from datetime import datetime

import numpy as np
import torch

from common import PALETTE, classification_metrics, read_json, setup_matplotlib, write_json
from data_arrays import aggregate_probabilities
from export_eval import file_mb, plot_confusion, softmax_np
from models import ARCHITECTURE_LABELS, ARCHITECTURES, build_model, count_parameters
from onnx_tools import QUANT_CONFIGS, benchmark, export_onnx, make_session, quantize_int8, run_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, SEED
from train_yawn_v2 import CLASSES, SOURCES, VAL_WEIGHTS, YAWN_V2_DIR, load_source

VERSION = "2.0.0"
INT8_MAX_DROP = 0.02
SELECTION_TOLERANCE = 0.003
CLASS_LABELS = {"no_yawn": "Không ngáp", "yawn": "Ngáp"}
SOURCE_SHORT = {"yp": "yawning-people (ảnh AI)", "bigamma": "bigamma cabin (video AI)"}
ARCHIVE = MODELS_DIR / "_archive"
V1_FILES = {"fp32": ARCHIVE / "yawn_v1_fp32.onnx", "int8": ARCHIVE / "yawn_v1_int8.onnx"}
MAR_THRESHOLD = 0.5


def archive_v1_models():
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    spec = read_json(MODELS_DIR / "yawn.json")
    if spec.get("version", "1.0.0").startswith("1"):
        for name in ("yawn.json", "yawn_fp32.onnx", "yawn_int8.onnx"):
            target = ARCHIVE / name.replace("yawn", "yawn_v1", 1)
            if (MODELS_DIR / name).exists() and not target.exists():
                shutil.copyfile(MODELS_DIR / name, target)


def probabilities_for(session, data):
    logits = run_session(session, data["x"], batch_size=256).astype(np.float64)
    return aggregate_probabilities(softmax_np(logits), data["image_index"], len(data["labels"]))


def metrics_for(data, probabilities):
    return classification_metrics(data["labels"], probabilities.argmax(axis=1), CLASSES, probabilities)


def role_breakdown(data, probabilities):
    predicted_yawn = probabilities.argmax(axis=1) == 1
    output = {}
    for role in sorted(set(data["roles"].tolist())):
        mask = data["roles"] == role
        output[role] = {
            "frames": int(mask.sum()),
            "videos": int(len(set(data["videos"][mask].tolist()))),
            "predicted_yawn_rate": round(float(predicted_yawn[mask].mean()), 6),
            "mean_p_yawn": round(float(probabilities[mask, 1].mean()), 6),
        }
    return output


def covered_rates(session, covered):
    probabilities = probabilities_for(session, {"x": covered["x"], "labels": np.zeros(len(covered["x"]), dtype=np.int64), "image_index": np.arange(len(covered["x"]))})
    yawn = probabilities.argmax(axis=1) == 1
    output = {}
    for split in ("train", "val", "test"):
        mask = covered["splits"] == split
        if mask.any():
            output[split] = {"frames": int(mask.sum()), "predicted_yawn_rate": round(float(yawn[mask].mean()), 6)}
    return output


def mar_baseline(data):
    predicted = (data["mar"] > MAR_THRESHOLD).astype(int)
    metrics = classification_metrics(data["labels"], predicted, CLASSES)
    metrics.pop("confusion_matrix_labels", None)
    return metrics


def short(metrics):
    output = {key: metrics[key] for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "specificity_macro", "roc_auc") if key in metrics}
    output["yawn_precision"] = metrics["per_class"]["yawn"]["precision"]
    output["yawn_recall"] = metrics["per_class"]["yawn"]["recall"]
    output["no_yawn_recall"] = metrics["per_class"]["no_yawn"]["recall"]
    output["samples"] = metrics["samples"]
    return output


def weighted(per_source, key):
    return round(sum(VAL_WEIGHTS[s] * per_source[s][key] for s in SOURCES), 6)


def run_all(session, val, test, covered):
    result = {"val": {}, "test": {}, "probabilities": {}}
    for split, per_source in (("val", val), ("test", test)):
        for source in SOURCES:
            probabilities = probabilities_for(session, per_source[source])
            result[split][source] = metrics_for(per_source[source], probabilities)
            result["probabilities"][f"{split}_{source}"] = probabilities
    result["roles_test"] = role_breakdown(test["bigamma"], result["probabilities"]["test_bigamma"])
    result["roles_val"] = role_breakdown(val["bigamma"], result["probabilities"]["val_bigamma"])
    result["covered"] = {name: covered_rates(session, data) for name, data in covered.items()}
    return result


def load_diagnostics():
    import cv2
    import pandas as pd

    from dgcore.preprocess import prepare_array
    from paths import AI_MODEL_DIR

    covered = dict(np.load(YAWN_V2_DIR / "cache" / "bigamma_covered_96x96.npz", allow_pickle=True))
    candidates = pd.read_csv(YAWN_V2_DIR / "yawn_candidates.csv")
    rejected_ids = set(read_json(YAWN_V2_DIR / "review_rejects.json")["rejected_review_ids"])
    manifest = pd.read_csv(YAWN_V2_DIR / "manifest_bigamma.csv", usecols=["video_id", "split"]).drop_duplicates("video_id")
    rejected = candidates[candidates["review_id"].isin(rejected_ids)].merge(manifest, on="video_id", how="left")
    rejected = {
        "x": np.stack([prepare_array(cv2.imread(str(AI_MODEL_DIR / path), cv2.IMREAD_GRAYSCALE), [96, 96], "gray", [0.5], [0.5]) for path in rejected["crop_mouth"]]).astype(np.float32),
        "splits": rejected["split"].fillna("train").to_numpy(dtype=object),
    }
    return {"tay_che_mieng_khi_ngap": covered, "mieng_mo_khong_phai_ngap_da_loai_khi_duyet": rejected}


def calibration(val):
    rng = np.random.default_rng(SEED)
    yp = val["yp"]["x"][np.sort(rng.choice(len(val["yp"]["x"]), size=min(600, len(val["yp"]["x"])), replace=False))]
    big = val["bigamma"]["x"][np.sort(rng.choice(len(val["bigamma"]["x"]), size=min(424, len(val["bigamma"]["x"])), replace=False))]
    return np.concatenate([yp, big]).astype(np.float32)


def evaluate_arch(arch, val, test, covered, force):
    run = YAWN_V2_DIR / "runs" / arch
    cached = run / "eval_summary.json"
    if cached.exists() and not force:
        return read_json(cached)
    summary = read_json(run / "train_summary.json")
    model = build_model(arch, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    fp32_path = run / f"yawn_v2_{arch}_fp32.onnx"
    export_onnx(model, 1, [96, 96], fp32_path)
    prepared = fp32_path.with_name(fp32_path.stem + "_prep.onnx")
    if prepared.exists():
        prepared.unlink()
    fp32 = make_session(fp32_path, threads=6)
    diffs = {}
    for source in SOURCES:
        sample = test[source]["x"][:64]
        with torch.no_grad():
            reference = model(torch.from_numpy(sample)).numpy()
        diffs[source] = float(np.max(np.abs(reference - fp32.run(["logits"], {"input": sample})[0])))
    fp32_result = run_all(fp32, val, test, covered)
    attempts, chosen = [], None
    calibration_x = calibration(val)
    for config in QUANT_CONFIGS:
        candidate = run / f"yawn_v2_{arch}_int8_{config['name']}.onnx"
        excluded = quantize_int8(fp32_path, candidate, calibration_x, config)
        session = make_session(candidate, threads=6)
        val_int8 = {s: metrics_for(val[s], probabilities_for(session, val[s])) for s in SOURCES}
        drops = {s: {"accuracy": round(fp32_result["val"][s]["accuracy"] - val_int8[s]["accuracy"], 6), "f1_macro": round(fp32_result["val"][s]["f1_macro"] - val_int8[s]["f1_macro"], 6)} for s in SOURCES}
        passed = all(value <= INT8_MAX_DROP for d in drops.values() for value in d.values())
        attempts.append({"config": config["name"], "excluded_nodes": excluded, "val_drop_by_source": drops, "passed": passed, "path": candidate})
        if passed:
            chosen = attempts[-1]
            break
    passed = chosen is not None
    if chosen is None:
        chosen = min(attempts, key=lambda item: max(v for d in item["val_drop_by_source"].values() for v in d.values()))
    int8_path = run / f"yawn_v2_{arch}_int8.onnx"
    shutil.copyfile(chosen["path"], int8_path)
    for attempt in attempts:
        if attempt["path"].exists():
            attempt["path"].unlink()
        attempt["path"] = attempt["path"].name
    int8_result = run_all(make_session(int8_path, threads=6), val, test, covered)
    fp32_ms, _ = benchmark(make_session(fp32_path, threads=1), test["yp"]["x"][:1])
    int8_ms, _ = benchmark(make_session(int8_path, threads=1), test["yp"]["x"][:1])
    np.savez(run / "onnx_predictions.npz", **{f"fp32_{k}": v for k, v in fp32_result["probabilities"].items()}, **{f"int8_{k}": v for k, v in int8_result["probabilities"].items()})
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
        "val_fp32": fp32_result["val"],
        "test_fp32": fp32_result["test"],
        "val_int8": int8_result["val"],
        "test_int8": int8_result["test"],
        "test_roles_fp32": fp32_result["roles_test"],
        "val_roles_fp32": fp32_result["roles_val"],
        "test_roles_int8": int8_result["roles_test"],
        "covered_yawn_fp32": fp32_result["covered"],
        "covered_yawn_int8": int8_result["covered"],
        "val_weighted_f1_fp32": weighted(fp32_result["val"], "f1_macro"),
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
        f"{arch}: val_w {result['val_weighted_f1_fp32']:.4f} | test fp32 yp acc {result['test_fp32']['yp']['accuracy']:.4f} bigamma f1 {result['test_fp32']['bigamma']['f1_macro']:.4f} "
        f"rec {result['test_fp32']['bigamma']['per_class']['yawn']['recall']:.3f} spec {result['test_fp32']['bigamma']['per_class']['no_yawn']['recall']:.3f} | int8 đạt={passed} | diff {max(diffs.values()):.2e}",
        flush=True,
    )
    return result


def evaluate_v1(val, test, covered):
    output = {}
    for precision, path in V1_FILES.items():
        if not path.exists():
            continue
        session = make_session(path, threads=6)
        result = run_all(session, val, test, covered)
        output[precision] = {"test": result["test"], "roles_test": result["roles_test"], "covered": result["covered"]}
    return output


def plot_curves(plt, results, path):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for index, item in enumerate(results):
        color = PALETTE[index % len(PALETTE)]
        epochs = [r["epoch"] for r in item["history"]]
        axes[0].plot(epochs, [r["train_loss"] for r in item["history"]], color=color, linewidth=1.6, label=item["arch_label"])
        axes[1].plot(epochs, [r["val_weighted_f1"] for r in item["history"]], color=color, linewidth=1.6, label=item["arch_label"])
        axes[1].axvline(item["best_epoch"], color=color, linewidth=0.8, linestyle=":")
        axes[2].plot(epochs, [r["val_by_source"]["bigamma"]["f1_macro"] for r in item["history"]], color=color, linewidth=1.6, label=f"{item['arch_label']} (bigamma)")
        axes[2].plot(epochs, [r["val_by_source"]["yp"]["f1_macro"] for r in item["history"]], color=color, linewidth=1.1, linestyle="--", label=f"{item['arch_label']} (yawning-people)")
    axes[0].set_title("Hàm mất mát huấn luyện (có tăng cường)")
    axes[1].set_title("F1 macro val gộp có trọng số (chấm: epoch tốt nhất)")
    axes[2].set_title("F1 macro val: bigamma (liền) / yawning-people (đứt)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(color="#e3e3e3", linewidth=0.6)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[2].legend(fontsize=6, loc="lower right")
    figure.suptitle("Đường cong huấn luyện yawn v2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_v1_v2(plt, v1, best, path):
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    metrics = [("Độ chính xác yawning-people", lambda t: t["yp"]["accuracy"]), ("F1 macro bigamma", lambda t: t["bigamma"]["f1_macro"]), ("Recall ngáp bigamma", lambda t: t["bigamma"]["per_class"]["yawn"]["recall"]), ("Specificity bigamma", lambda t: t["bigamma"]["per_class"]["no_yawn"]["recall"])]
    series = [("v1 FP32", v1.get("fp32", {}).get("test")), ("v2 FP32", best["test_fp32"]), ("v2 INT8", best["test_int8"])]
    positions = np.arange(len(metrics))
    width = 0.26
    for index, (name, table) in enumerate(series):
        if table is None:
            continue
        values = [getter(table) for _, getter in metrics]
        bars = axes[0].bar(positions + (index - 1) * width, values, width, color=PALETTE[index], label=name)
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_xticks(positions, [label for label, _ in metrics], fontsize=8)
    axes[0].set_ylim(0.0, 1.1)
    axes[0].set_title("Tập kiểm thử theo nguồn")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    roles = [role for role in best["test_roles_fp32"] if role.startswith("no_yawn")]
    positions = np.arange(len(roles) + 1)
    v1_values = [v1["fp32"]["roles_test"][r]["predicted_yawn_rate"] if "fp32" in v1 and r in v1["fp32"]["roles_test"] else 0.0 for r in roles]
    v2_values = [best["test_roles_fp32"][r]["predicted_yawn_rate"] for r in roles]
    diagnostics = [("tay_che_mieng_khi_ngap", "test"), ("mieng_mo_khong_phai_ngap_da_loai_khi_duyet", "all")]
    positions = np.arange(len(roles) + len(diagnostics))
    for name, split in diagnostics:
        for values, table in ((v1_values, v1.get("fp32", {}).get("covered", {})), (v2_values, best["covered_yawn_fp32"])):
            entry = table.get(name, {})
            if split == "all":
                frames = sum(item["frames"] for item in entry.values())
                rate = sum(item["frames"] * item["predicted_yawn_rate"] for item in entry.values()) / max(1, frames)
            else:
                rate = entry.get(split, {}).get("predicted_yawn_rate", 0.0)
            values.append(rate)
    labels = [r.replace("no_yawn_", "").replace("_", " ") for r in roles] + ["tay che miệng\nkhi ngáp (test)", "miệng mở khi nói/cười\n(đã loại, mọi tập)"]
    axes[1].bar(positions - 0.2, v1_values, 0.4, color=PALETTE[0], label="v1 FP32")
    axes[1].bar(positions + 0.2, v2_values, 0.4, color=PALETTE[1], label="v2 FP32")
    axes[1].set_xticks(positions, labels, fontsize=7, rotation=30, ha="right")
    axes[1].set_ylabel("Tỷ lệ khung bị báo ngáp")
    axes[1].set_title("bigamma test: báo ngáp trên khung không ngáp / tay che miệng")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    figure.suptitle("yawn v1 so với v2 (bigamma là video tổng hợp do AI sinh)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="+", default=ARCHITECTURES)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    archive_v1_models()
    val = {s: load_source(s, "val") for s in SOURCES}
    test = {s: load_source(s, "test") for s in SOURCES}
    covered = load_diagnostics()
    results = [evaluate_arch(arch, val, test, covered, args.force) for arch in args.archs if (YAWN_V2_DIR / "runs" / arch / "train_summary.json").exists()]
    sample = test["yp"]["x"][:1]
    sessions = {}
    for item in results:
        run = YAWN_V2_DIR / "runs" / item["arch"]
        sessions[item["arch"]] = {"fp32": make_session(run / f"yawn_v2_{item['arch']}_fp32.onnx", threads=1), "int8": make_session(run / f"yawn_v2_{item['arch']}_int8.onnx", threads=1)}
    timings = {arch: {"fp32": [], "int8": []} for arch in sessions}
    for _ in range(5):
        for arch, pair in sessions.items():
            for precision, session in pair.items():
                timings[arch][precision].append(benchmark(session, sample, runs=100, warmup=10)[0])
    for item in results:
        item["timing_first_pass_fp32_ms"] = item["fp32_ms_per_frame_median"]
        item["timing_first_pass_int8_ms"] = item["int8_ms_per_frame_median"]
        item["fp32_ms_per_frame_median"] = round(float(np.median(timings[item["arch"]]["fp32"])), 4)
        item["int8_ms_per_frame_median"] = round(float(np.median(timings[item["arch"]]["int8"])), 4)
        print(f"Đo lại xen kẽ {item['arch']}: FP32 {item['fp32_ms_per_frame_median']} ms, INT8 {item['int8_ms_per_frame_median']} ms", flush=True)
    top = max(item["val_weighted_f1_fp32"] for item in results)
    contenders = [item for item in results if item["val_weighted_f1_fp32"] >= top - SELECTION_TOLERANCE]
    best = min(contenders, key=lambda item: (not item["int8_meets_threshold_on_val"], item["int8_ms_per_frame_median"] if item["int8_meets_threshold_on_val"] else item["fp32_ms_per_frame_median"]))
    selection = (
        f"Điểm chọn = F1 macro val gộp có trọng số (yawning-people {VAL_WEIGHTS['yp']}, bigamma {VAL_WEIGHTS['bigamma']}); các kiến trúc cách mức cao nhất ≤ {SELECTION_TOLERANCE} coi là tương đương, "
        "ưu tiên INT8 đạt (accuracy và F1 val từng nguồn giảm ≤ 2 điểm %), rồi thời gian CPU bản triển khai nhanh nhất. Chỉ dùng val. "
        f"Kết quả: {best['arch']} (điểm val {best['val_weighted_f1_fp32']:.4f})."
    )
    int8_ok = best["int8_meets_threshold_on_val"] and all(best["test_fp32"][s]["accuracy"] - best["test_int8"][s]["accuracy"] <= INT8_MAX_DROP for s in SOURCES)
    int8_reason = "INT8 đạt ngưỡng trên val từng nguồn và test từng nguồn giảm ≤ 2 điểm %." if int8_ok else ("INT8 không công bố (onnx_int8 = null): " + ("không cấu hình nào giữ accuracy/F1 val từng nguồn giảm ≤ 2 điểm %." if not best["int8_meets_threshold_on_val"] else "accuracy test ít nhất một nguồn giảm > 2 điểm %."))
    comparison = {
        "name": "yawn",
        "version": VERSION,
        "selection_rule": selection,
        "selected": best["arch"],
        "data_warning": "bigamma là video TỔNG HỢP do AI sinh (VWU AI), không phải quay thật; kết quả trên bigamma không thay thế đánh giá trên video thật",
        "architectures": [
            {
                "arch": item["arch"], "arch_label": item["arch_label"], "parameters": item["parameters"], "best_epoch": item["best_epoch"], "epochs_run": item["epochs_run"], "train_seconds": item["train_seconds"],
                "val_weighted_f1": item["val_weighted_f1_fp32"],
                "val_by_source": {s: short(item["val_fp32"][s]) for s in SOURCES},
                "test_fp32_by_source": {s: short(item["test_fp32"][s]) for s in SOURCES},
                "test_int8_by_source": {s: short(item["test_int8"][s]) for s in SOURCES},
                "test_bigamma_roles_fp32": item["test_roles_fp32"],
                "covered_yawn_fp32": item["covered_yawn_fp32"],
                "int8_meets_threshold_on_val": item["int8_meets_threshold_on_val"],
                "fp32_mb": item["fp32_mb"], "int8_mb": item["int8_mb"],
                "fp32_ms_per_frame_median": item["fp32_ms_per_frame_median"], "int8_ms_per_frame_median": item["int8_ms_per_frame_median"],
                "onnx_vs_torch_max_abs_diff": item["onnx_vs_torch_max_abs_diff"],
            }
            for item in results
        ],
    }
    write_json(METRICS_DIR / "yawn_v2_comparison_candidates.json", comparison)
    print(selection)
    print(int8_reason)
    if not args.publish:
        return
    for name in ("yawn", "yawn_comparison", "yawn_quantization", "yawn_verify", "yawn_approach_comparison"):
        source = METRICS_DIR / f"{name}.json"
        target = METRICS_DIR / f"{name.replace('yawn', 'yawn_v1', 1)}.json"
        if source.exists() and not target.exists():
            shutil.copyfile(source, target)
    for path in sorted(FIGURES_DIR.glob("yawn_*.png")):
        if not path.name.startswith(("yawn_v1_", "yawn_v2_")):
            target = FIGURES_DIR / path.name.replace("yawn_", "yawn_v1_", 1)
            if not target.exists():
                shutil.copyfile(path, target)
    v1 = evaluate_v1(val, test, covered)
    run = YAWN_V2_DIR / "runs" / best["arch"]
    for name in ("yawn.json", "yawn_fp32.onnx", "yawn_int8.onnx"):
        if (MODELS_DIR / name).exists():
            (MODELS_DIR / name).unlink()
    shutil.copyfile(run / f"yawn_v2_{best['arch']}_fp32.onnx", MODELS_DIR / "yawn_fp32.onnx")
    if int8_ok:
        shutil.copyfile(run / f"yawn_v2_{best['arch']}_int8.onnx", MODELS_DIR / "yawn_int8.onnx")
    elif (MODELS_DIR / "yawn_int8.onnx").exists():
        (MODELS_DIR / "yawn_int8.onnx").unlink()
    trained_at = datetime.now().replace(microsecond=0).isoformat()
    yp = best["test_fp32"]["yp"]
    old_spec = read_json(ARCHIVE / "yawn_v1.json")
    spec = {
        "name": "yawn", "task": "classification", "version": VERSION, "architecture": best["arch"],
        "onnx_fp32": "yawn_fp32.onnx", "onnx_int8": "yawn_int8.onnx" if int8_ok else None,
        "input_name": "input", "output_name": "logits", "input_crop": "mouth", "input_size": [96, 96], "color": "gray", "mean": [0.5], "std": [0.5],
        "classes": CLASSES, "class_to_signal": {"yawn": "yawn"}, "run_every_n_frames": old_spec.get("run_every_n_frames", 2),
        "dataset": "c3rl/yawning-people (HuggingFace, ảnh AI) + bigamma cabin videos (HuggingFace, video tổng hợp do AI sinh, chia theo nhóm danh tính)",
        "metrics": {k: yp[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "metrics_by_source": {s: {k: best["test_fp32"][s][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")} for s in SOURCES},
        "metrics_note": "metrics = tập test yawning-people (giống v1, kiểm chứng lại qua FaceMesh + crop_regions); metrics_by_source.bigamma = khung video tổng hợp của nhóm danh tính chưa thấy",
        "trained_at": trained_at,
    }
    write_json(MODELS_DIR / "yawn.json", spec)
    split_summary = read_json(YAWN_V2_DIR / "split_summary.json")
    train_summary = read_json(run / "train_summary.json")
    report = {
        "name": "yawn", "version": VERSION, "architecture": best["arch"], "input_crop": "mouth", "input_size": [96, 96], "color": "gray", "dataset": spec["dataset"],
        "data_warning": comparison["data_warning"],
        "evaluation": "ONNX FP32 onnxruntime CPU; vùng miệng cắt bằng dgcore.face_geometry.crop_regions, chuẩn hóa prepare_array",
        "classes": CLASSES,
        "accuracy": yp["accuracy"], "precision_macro": yp["precision_macro"], "recall_macro": yp["recall_macro"], "f1_macro": yp["f1_macro"], "specificity_macro": yp["specificity_macro"], "roc_auc": yp.get("roc_auc"),
        "per_class": yp["per_class"], "confusion_matrix": yp["confusion_matrix"], "confusion_matrix_labels": yp["confusion_matrix_labels"],
        "top_level_metrics_source": "yawning-people test (1.464 ảnh, giống v1)",
        "test_by_source_fp32": best["test_fp32"], "test_by_source_int8": best["test_int8"], "val_by_source_fp32": best["val_fp32"],
        "bigamma_test_roles_fp32": best["test_roles_fp32"], "bigamma_test_roles_int8": best["test_roles_int8"],
        "covered_yawn_diagnostic_fp32": best["covered_yawn_fp32"],
        "mar_baseline_bigamma_test": {"threshold": MAR_THRESHOLD, "canh_bao": "VÒNG TRÒN: nhãn bigamma được tạo từ ngưỡng MAR (ngáp MAR ≥ 0,5; không ngáp MAR < 0,3/0,45/0,5) nên MAR đạt gần tuyệt đối theo cách xây dựng, không phải so sánh công bằng với CNN", **mar_baseline(test["bigamma"])},
        "diagnostics_note": "tay_che_mieng_khi_ngap: khung ngáp bị tay che (không huấn luyện); mieng_mo_khong_phai_ngap_da_loai_khi_duyet: 29 khung MAR cao bị loại khi duyệt tận mắt (nói/cười lộ răng, tay che một phần) — tập âm khó không phụ thuộc MAR, chia theo tập của video",
        "int8_test_metrics": {k: best["test_int8"]["yp"][k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        "int8_published": int8_ok, "int8_decision": int8_reason,
        "split": split_summary,
        "training": {k: train_summary[k] for k in ("learning_rate", "weight_decay", "label_smoothing", "batch_size", "max_epochs", "patience", "samples_per_epoch", "train_mix", "val_weights", "best_epoch", "epochs_run", "train_samples")},
        "augmentation_train_only": "lật ngang, xoay ±15°, phóng/thu ±30%, dịch ±10%, hồng ngoại giả lập (20%), làm mờ Gauss/chuyển động (30%), giảm độ phân giải 2–4 lần (25%), tương phản/độ sáng/gamma, thiếu sáng, nhiễu Gauss",
        "model_selection": selection, "trained_at": trained_at, "seed": SEED,
    }
    write_json(METRICS_DIR / "yawn.json", report)
    comparison["published"] = True
    write_json(METRICS_DIR / "yawn_comparison.json", comparison)
    write_json(METRICS_DIR / "yawn_quantization.json", {
        "name": "yawn", "version": VERSION,
        "method": "onnxruntime quantize_static QDQ, trọng số QInt8; hiệu chỉnh 600 ảnh val yawning-people + 424 khung val bigamma; dừng khi accuracy và F1 val từng nguồn giảm ≤ 2 điểm %",
        "selected_arch": best["arch"], "onnx_int8_published": int8_ok, "decision": int8_reason,
        "models": [{"arch": i["arch"], "fp32_mb": i["fp32_mb"], "int8_mb": i["int8_mb"], "test_fp32_by_source": {s: short(i["test_fp32"][s]) for s in SOURCES}, "test_int8_by_source": {s: short(i["test_int8"][s]) for s in SOURCES}, "fp32_ms_per_frame_median": i["fp32_ms_per_frame_median"], "int8_ms_per_frame_median": i["int8_ms_per_frame_median"], "int8_config": i["int8_config"], "int8_meets_threshold_on_val": i["int8_meets_threshold_on_val"], "attempts": i["int8_attempts"]} for i in results],
    })
    write_json(METRICS_DIR / "yawn_v1_vs_v2.json", {
        "name": "yawn",
        "data_warning": comparison["data_warning"],
        "protocol": "Cùng tập test: yawning-people test (1.464 ảnh, giống v1) và bigamma test (khung vùng miệng của nhóm danh tính không có trong train). Tỷ lệ báo ngáp theo vai trò khung và trên pha tay che miệng khi ngáp (không huấn luyện).",
        "v1": {k: v for k, v in {"fp32": {s: short(v1["fp32"]["test"][s]) for s in SOURCES} if "fp32" in v1 else None, "int8": {s: short(v1["int8"]["test"][s]) for s in SOURCES} if "int8" in v1 else None}.items()},
        "v2_fp32": {s: short(best["test_fp32"][s]) for s in SOURCES},
        "v2_int8": {s: short(best["test_int8"][s]) for s in SOURCES},
        "v2_int8_published": int8_ok,
        "bigamma_roles": {"v1_fp32": v1.get("fp32", {}).get("roles_test"), "v2_fp32": best["test_roles_fp32"]},
        "covered_yawn": {"v1_fp32": v1.get("fp32", {}).get("covered"), "v2_fp32": best["covered_yawn_fp32"]},
        "mar_baseline_bigamma_test": {"threshold": MAR_THRESHOLD, "canh_bao": "VÒNG TRÒN: nhãn tạo từ MAR nên không so sánh công bằng", **{k: v for k, v in mar_baseline(test["bigamma"]).items() if k in ("accuracy", "f1_macro", "per_class", "confusion_matrix")}},
    })
    plt = setup_matplotlib()
    for source in SOURCES:
        plot_confusion(plt, best["test_fp32"][source]["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn yawn v2 ({ARCHITECTURE_LABELS[best['arch']]})\nTest {SOURCE_SHORT[source]}", FIGURES_DIR / f"yawn_v2_confusion_{source}.png")
    plot_confusion(plt, yp["confusion_matrix"], CLASSES, CLASS_LABELS, f"Ma trận nhầm lẫn yawn v2\n{ARCHITECTURE_LABELS[best['arch']]}, test yawning-people", FIGURES_DIR / "yawn_confusion_matrix.png")
    plot_curves(plt, results, FIGURES_DIR / "yawn_v2_training_curves.png")
    plot_v1_v2(plt, v1, best, FIGURES_DIR / "yawn_v1_vs_v2.png")
    print(f"Đã công bố yawn {VERSION}: {best['arch']}, int8 {'có' if int8_ok else 'không'}")


if __name__ == "__main__":
    main()
