import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def export_onnx(model, channels, input_size, path):
    model = model.eval().cpu()
    width, height = input_size
    dummy = torch.randn(2, channels, height, width)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def make_session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def run_session(session, x, batch_size=256):
    outputs = []
    for start in range(0, len(x), batch_size):
        outputs.append(session.run(["logits"], {"input": x[start:start + batch_size]})[0])
    return np.concatenate(outputs, axis=0)


def benchmark(session, sample, runs=200, warmup=20):
    for _ in range(warmup):
        session.run(["logits"], {"input": sample})
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(["logits"], {"input": sample})
        timings.append((time.perf_counter() - started) * 1000.0)
    return float(np.median(timings)), float(np.mean(timings))


class ArrayCalibrationReader:
    def __init__(self, x, batch_size=32):
        self.batches = [x[start:start + batch_size] for start in range(0, len(x), batch_size)]
        self.position = 0

    def get_next(self):
        if self.position >= len(self.batches):
            return None
        batch = self.batches[self.position]
        self.position += 1
        return {"input": batch}

    def rewind(self):
        self.position = 0


QUANT_CONFIGS = [
    {"name": "qdq_per_channel_minmax", "per_channel": True, "method": "MinMax", "exclude_io": False},
    {"name": "qdq_per_channel_percentile", "per_channel": True, "method": "Percentile", "exclude_io": False},
    {"name": "qdq_per_channel_minmax_exclude_first_last", "per_channel": True, "method": "MinMax", "exclude_io": True},
    {"name": "qdq_per_channel_entropy", "per_channel": True, "method": "Entropy", "exclude_io": False},
    {"name": "qdq_per_tensor_minmax", "per_channel": False, "method": "MinMax", "exclude_io": False},
    {"name": "qdq_per_channel_conv_gemm_only", "per_channel": True, "method": "MinMax", "exclude_io": False, "op_types": ["Conv", "Gemm", "MatMul"]},
    {"name": "qdq_per_channel_percentile_symmetric_qint8", "per_channel": True, "method": "Percentile", "exclude_io": False, "symmetric_int8": True},
    {"name": "qdq_per_channel_conv_only_exclude_first_last", "per_channel": True, "method": "Percentile", "exclude_io": True, "op_types": ["Conv"]},
]


def first_last_nodes(model_path):
    import onnx

    graph = onnx.load(str(model_path)).graph
    compute = [node for node in graph.node if node.op_type in ("Conv", "Gemm", "MatMul")]
    if not compute:
        return []
    return [node.name for node in (compute[0], compute[-1]) if node.name]


def quantize_int8(fp32_path, int8_path, calibration_x, config):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path = Path(fp32_path)
    prepared = fp32_path.with_name(fp32_path.stem + "_prep.onnx")
    if not prepared.exists():
        quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=False)
    method = getattr(CalibrationMethod, config["method"])
    extra = {"CalibPercentile": 99.99} if config["method"] == "Percentile" else {}
    activation_type = QuantType.QUInt8
    if config.get("symmetric_int8"):
        extra["ActivationSymmetric"] = True
        activation_type = QuantType.QInt8
    exclude = first_last_nodes(prepared) if config["exclude_io"] else []
    quantize_static(
        str(prepared),
        str(int8_path),
        ArrayCalibrationReader(calibration_x),
        quant_format=QuantFormat.QDQ,
        per_channel=config["per_channel"],
        activation_type=activation_type,
        weight_type=QuantType.QInt8,
        calibrate_method=method,
        op_types_to_quantize=config.get("op_types"),
        nodes_to_exclude=exclude,
        extra_options=extra,
    )
    return exclude
