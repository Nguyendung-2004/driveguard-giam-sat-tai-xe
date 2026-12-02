import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import METRICS_DIR, MODELS_DIR, PROCESSED, load_json, save_json
from export_onnx import DATASET, calibration_reader, cpu_timing, onnx_test_metrics

WORK_DIR = PROCESSED / "int4_compare"
CALIBRATION_COUNT = 200
INT4_CONFIGS = [
    {"name": "w4a8_minmax", "weight": "QInt4", "activation": "QUInt8"},
    {"name": "w4a4_minmax", "weight": "QInt4", "activation": "QUInt4", "op_types": ["Conv"]},
]


def quantize_int4(fp32_path, target, spec, config):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = WORK_DIR / "dms_objects_fp32_prep.onnx"
    if not prepared.exists():
        quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=True)
    quantize_static(
        str(prepared),
        str(target),
        calibration_reader(spec, CALIBRATION_COUNT),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=getattr(QuantType, config["weight"]),
        activation_type=getattr(QuantType, config["activation"]),
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=config.get("op_types", ["Conv"]),
    )


def measure(path, spec):
    metrics = onnx_test_metrics(path)
    timing = cpu_timing(path, spec, 1)
    row = {
        "file": Path(path).name,
        "size_mb": round(Path(path).stat().st_size / (1024 * 1024), 3),
        "test_map50": metrics["map50"],
        "test_map50_95": metrics["map50_95"],
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "per_class": metrics["per_class"],
        "model_ms_1_thread": timing["model_ms_median"],
        "pipeline_ms_1_thread": timing["pipeline_ms_median"],
    }
    print(row["file"], row["test_map50"], row["test_map50_95"], row["model_ms_1_thread"], flush=True)
    return row


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(PROCESSED)
    spec = load_json(MODELS_DIR / "dms_objects.json")
    fp32_path = MODELS_DIR / "dms_objects_fp32.onnx"
    rows = {"fp32": measure(fp32_path, spec), "int8": measure(MODELS_DIR / "dms_objects_int8.onnx", spec)}
    for config in INT4_CONFIGS:
        target = WORK_DIR / f"dms_objects_int4_{config['name']}.onnx"
        try:
            quantize_int4(fp32_path, target, spec, config)
            import onnxruntime as ort
            ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        except Exception as error:
            rows[f"int4_{config['name']}"] = {"config": config, "runnable": False, "error": str(error).splitlines()[0][:300]}
            print(config["name"], "LỖI", rows[f"int4_{config['name']}"]["error"], flush=True)
            continue
        rows[f"int4_{config['name']}"] = measure(target, spec)
        rows[f"int4_{config['name']}"]["config"] = config
    save_json(METRICS_DIR / "dms_objects_int4_comparison.json", {
        "model": "dms_objects",
        "spec_version": spec.get("version"),
        "dataset": str(DATASET.relative_to(PROCESSED.parents[2])),
        "method": "onnxruntime quantize_static QDQ per-channel, chỉ lượng tử Conv như bản INT8, hiệu chỉnh MinMax trên 200 ảnh val; mAP đo bằng Ultralytics val trên toàn bộ tập test (ONNX CPU, conf 0,001, IoU 0,6)",
        "latency_setup": "CPUExecutionProvider, batch 1, 1 luồng, trung vị 60 lần chạy, ảnh 640x640",
        "variants": rows,
    })


if __name__ == "__main__":
    main()
