import json
import sys
from pathlib import Path

import numpy as np

from common import classification_metrics, write_json
from data_arrays import aggregate_probabilities
from export_eval import file_mb, softmax_np
from onnx_tools import ArrayCalibrationReader, benchmark, make_session, run_session
from paths import METRICS_DIR, MODELS_DIR, SEED

WORK_DIR = MODELS_DIR.parent / "data" / "processed" / "int4_compare"
INT4_CONFIGS = [
    {"name": "w4a8_minmax", "weight": "QInt4", "activation": "QUInt8", "method": "MinMax"},
    {"name": "w4a8_percentile", "weight": "QInt4", "activation": "QUInt8", "method": "Percentile"},
    {"name": "w4a4_minmax", "weight": "QInt4", "activation": "QUInt4", "method": "MinMax", "op_types": ["Conv", "Gemm", "MatMul"]},
]


def quantize(fp32_path, target, calibration_x, config):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = WORK_DIR / f"{Path(fp32_path).stem}_prep.onnx"
    if not prepared.exists():
        quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=False)
    extra = {"CalibPercentile": 99.99} if config["method"] == "Percentile" else {}
    quantize_static(
        str(prepared),
        str(target),
        ArrayCalibrationReader(calibration_x),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=getattr(QuantType, config["activation"]),
        weight_type=getattr(QuantType, config["weight"]),
        calibrate_method=getattr(CalibrationMethod, config["method"]),
        op_types_to_quantize=config.get("op_types"),
        extra_options=extra,
    )


def probabilities(session, data):
    logits = run_session(session, data["x"], batch_size=256).astype(np.float64)
    return aggregate_probabilities(softmax_np(logits), data["image_index"], len(data["labels"]))


def evaluate(session, per_source, classes):
    result = {}
    for source, data in per_source.items():
        prob = probabilities(session, data)
        metrics = classification_metrics(data["labels"], prob.argmax(axis=1), classes, prob)
        result[source] = {"accuracy": metrics["accuracy"], "f1_macro": metrics["f1_macro"], "samples": int(len(data["labels"])), "predicted": prob.argmax(axis=1)}
    return result


def weighted(result, weights, key="accuracy"):
    return round(sum(weights[s] * result[s][key] for s in weights), 6)


def agreement(reference, other):
    same = sum(int((reference[s]["predicted"] == other[s]["predicted"]).sum()) for s in reference)
    total = sum(len(reference[s]["predicted"]) for s in reference)
    return round(same / total, 6)


def strip(result):
    return {s: {k: v for k, v in r.items() if k != "predicted"} for s, r in result.items()}


def compare(name, classes, weights, val, test, calibration_x):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = MODELS_DIR / f"{name}_fp32.onnx"
    int8_path = MODELS_DIR / f"{name}_int8.onnx"
    sample = next(iter(test.values()))["x"][:1].astype(np.float32)
    rows = {}
    fp32_test = evaluate(make_session(fp32_path, threads=4), test, classes)
    for label, path in (("fp32", fp32_path), ("int8", int8_path)):
        session = make_session(path, threads=4)
        test_result = fp32_test if label == "fp32" else evaluate(session, test, classes)
        rows[label] = {
            "file": path.name,
            "size_mb": file_mb(path),
            "val_weighted_accuracy": weighted(evaluate(session, val, classes), weights),
            "test": strip(test_result),
            "test_weighted_accuracy": weighted(test_result, weights),
            "agreement_with_fp32": agreement(fp32_test, test_result),
            "ms_per_frame_1_thread": round(benchmark(make_session(path, threads=1), sample)[0], 3),
        }
        print(name, label, rows[label]["test_weighted_accuracy"], rows[label]["ms_per_frame_1_thread"], flush=True)
    for config in INT4_CONFIGS:
        path = WORK_DIR / f"{name}_int4_{config['name']}.onnx"
        try:
            quantize(fp32_path, path, calibration_x, config)
            session = make_session(path, threads=4)
        except Exception as error:
            rows[f"int4_{config['name']}"] = {"config": config, "runnable": False, "error": str(error).splitlines()[0][:300]}
            print(name, config["name"], "LỖI", rows[f"int4_{config['name']}"]["error"], flush=True)
            continue
        test_result = evaluate(session, test, classes)
        rows[f"int4_{config['name']}"] = {
            "file": path.name,
            "config": config,
            "size_mb": file_mb(path),
            "val_weighted_accuracy": weighted(evaluate(session, val, classes), weights),
            "test": strip(test_result),
            "test_weighted_accuracy": weighted(test_result, weights),
            "agreement_with_fp32": agreement(fp32_test, test_result),
            "ms_per_frame_1_thread": round(benchmark(make_session(path, threads=1), sample)[0], 3),
        }
        print(name, config["name"], rows[f"int4_{config['name']}"]["test_weighted_accuracy"], rows[f"int4_{config['name']}"]["ms_per_frame_1_thread"], flush=True)
    return rows


def calibration_from(val, counts):
    rng = np.random.default_rng(SEED)
    parts = []
    for source, size in counts.items():
        x = val[source]["x"]
        parts.append(x[np.sort(rng.choice(len(x), size=min(size, len(x)), replace=False))])
    return np.concatenate(parts).astype(np.float32)


def eye_state():
    from eye_v2_common import SOURCES, VAL_WEIGHTS, load_source_split

    val = {s: load_source_split(s, "val") for s in SOURCES}
    test = {s: load_source_split(s, "test") for s in SOURCES}
    calibration_x = calibration_from(val, {"coe": 400, "mrl": 450, "ezra": 174})
    return compare("eye_state", ["closed", "open"], VAL_WEIGHTS, val, test, calibration_x)


def yawn():
    from train_yawn_v3 import CLASSES, SOURCES, VAL_WEIGHTS, load_source

    val = {s: load_source(s, "val") for s in SOURCES}
    test = {s: load_source(s, "test") for s in SOURCES}
    calibration_x = calibration_from(val, {"yp": 400, "bigamma": 300, "dmd": 324})
    return compare("yawn", CLASSES, VAL_WEIGHTS, val, test, calibration_x)


def main():
    targets = sys.argv[1:] or ["eye_state", "yawn"]
    for target in targets:
        rows = {"eye_state": eye_state, "yawn": yawn}[target]()
        payload = {
            "model": target,
            "spec_version": json.loads((MODELS_DIR / f"{target}.json").read_text(encoding="utf-8")).get("version"),
            "method": "onnxruntime quantize_static QDQ per-channel; INT8 là file đang triển khai, INT4 lượng tử lại từ cùng file FP32 với cùng tập hiệu chỉnh trên val; độ chính xác test là trung bình có trọng số theo nguồn (trọng số val)",
            "latency_setup": "CPUExecutionProvider, batch 1, 1 luồng, trung vị 200 lần chạy sau 20 lần khởi động",
            "variants": rows,
        }
        write_json(METRICS_DIR / f"{target}_int4_comparison.json", payload)


if __name__ == "__main__":
    main()
