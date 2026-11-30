import json
import sys
from pathlib import Path

import numpy as np

from common import METRICS_DIR, MODELS_DIR, PROCESSED_DIR, SEED, cpu_latency_ms, file_size_mb, macro_f1, onnx_logits_from_uint8, uint8_to_numpy_input, write_json
from tasks import TASKS

WORK_DIR = PROCESSED_DIR / "int4_compare"
CALIBRATION_COUNT = {"behavior": 320, "smoking": 240}
INT4_CONFIGS = [
    {"name": "w4a8_minmax", "weight": "QInt4", "activation": "QUInt8", "method": "MinMax"},
    {"name": "w4a8_percentile", "weight": "QInt4", "activation": "QUInt8", "method": "Percentile"},
    {"name": "w4a4_minmax", "weight": "QInt4", "activation": "QUInt4", "method": "MinMax", "op_types": ["Conv", "Gemm", "MatMul"]},
]


def quantize(fp32_path, target, calibration_uint8, config):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, images, batch_size=16):
            self.batches = [uint8_to_numpy_input(images[i:i + batch_size]) for i in range(0, len(images), batch_size)]
            self.index = 0

        def get_next(self):
            if self.index >= len(self.batches):
                return None
            self.index += 1
            return {"input": self.batches[self.index - 1]}

    prepared = WORK_DIR / f"{Path(fp32_path).stem}_prep.onnx"
    if not prepared.exists():
        quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=True)
    extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
    if config["method"] == "Percentile":
        extra["CalibPercentile"] = 99.99
    quantize_static(
        str(prepared),
        str(target),
        Reader(calibration_uint8),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=getattr(QuantType, config["activation"]),
        weight_type=getattr(QuantType, config["weight"]),
        calibrate_method=getattr(CalibrationMethod, config["method"]),
        op_types_to_quantize=config.get("op_types"),
        extra_options=extra,
    )
    for leftover in Path(target).parent.glob("augmented_model*.onnx"):
        leftover.unlink(missing_ok=True)


def measure(path, val_images, val_labels, test_images, test_labels, num_classes, fp32_predicted):
    val_predicted = onnx_logits_from_uint8(path, val_images).argmax(1)
    test_predicted = onnx_logits_from_uint8(path, test_images).argmax(1)
    return {
        "file": Path(path).name,
        "size_mb": round(file_size_mb(path), 3),
        "val_accuracy": round(float((val_predicted == val_labels).mean()), 6),
        "test_accuracy": round(float((test_predicted == test_labels).mean()), 6),
        "test_f1_macro": round(float(macro_f1(test_labels, test_predicted, num_classes)), 6),
        "agreement_with_fp32": round(float((test_predicted == fp32_predicted).mean()), 6) if fp32_predicted is not None else 1.0,
        "ms_per_frame_1_thread": cpu_latency_ms(path, (224, 224), runs=200, warmup=20, threads=1),
    }, test_predicted


def compare(name):
    task = TASKS[name]
    folder = task["processed_dir"]
    val_images = np.load(folder / "val_images.npy")
    val_labels = np.load(folder / "val_labels.npy")
    test_images = np.load(folder / "test_images.npy")
    test_labels = np.load(folder / "test_labels.npy")
    num_classes = len(task["classes"])
    rng = np.random.default_rng(SEED)
    calibration = val_images[np.sort(rng.choice(len(val_images), size=CALIBRATION_COUNT[name], replace=False))]
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = MODELS_DIR / f"{name}_fp32.onnx"
    rows = {}
    rows["fp32"], fp32_predicted = measure(fp32_path, val_images, val_labels, test_images, test_labels, num_classes, None)
    rows["int8"], _ = measure(MODELS_DIR / f"{name}_int8.onnx", val_images, val_labels, test_images, test_labels, num_classes, fp32_predicted)
    for key in ("fp32", "int8"):
        print(name, key, rows[key]["test_accuracy"], rows[key]["ms_per_frame_1_thread"], flush=True)
    for config in INT4_CONFIGS:
        path = WORK_DIR / f"{name}_int4_{config['name']}.onnx"
        try:
            quantize(fp32_path, path, calibration, config)
            onnx_logits_from_uint8(path, val_images[:2])
        except Exception as error:
            rows[f"int4_{config['name']}"] = {"config": config, "runnable": False, "error": str(error).splitlines()[0][:300]}
            print(name, config["name"], "LỖI", rows[f"int4_{config['name']}"]["error"], flush=True)
            continue
        rows[f"int4_{config['name']}"], _ = measure(path, val_images, val_labels, test_images, test_labels, num_classes, fp32_predicted)
        rows[f"int4_{config['name']}"]["config"] = config
        print(name, config["name"], rows[f"int4_{config['name']}"]["test_accuracy"], rows[f"int4_{config['name']}"]["ms_per_frame_1_thread"], flush=True)
    return rows


def main():
    for name in sys.argv[1:] or ["behavior", "smoking"]:
        rows = compare(name)
        write_json(METRICS_DIR / f"{name}_int4_comparison.json", {
            "model": name,
            "spec_version": json.loads((MODELS_DIR / f"{name}.json").read_text(encoding="utf-8")).get("version"),
            "method": "onnxruntime quantize_static QDQ per-channel; INT8 là file đang triển khai, INT4 lượng tử lại từ cùng file FP32 với tập hiệu chỉnh ngẫu nhiên trên val (seed 42)",
            "latency_setup": "CPUExecutionProvider, batch 1, 1 luồng, trung vị 200 lần chạy sau 20 lần khởi động",
            "variants": rows,
        })


if __name__ == "__main__":
    main()
