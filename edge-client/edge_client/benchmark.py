import argparse
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from edge_client import EDGE_ROOT, __version__
from edge_client.config import DEFAULT_DISABLED_MODELS, DEFAULT_FULL_RES_CROPS, DEFAULT_MODEL_SIGNALS, DEFAULT_MODELS_DIR, _parse_names

logger = logging.getLogger("edge_client.benchmark")

STAGES = ("read_ms", "resize_ms", "landmark_ms", "features_ms", "preprocess_ms", "inference_ms", "models_ms", "analyzer_ms", "total_ms")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="edge_client.benchmark", description="Đo hiệu năng pipeline DriveGuard Edge với FP32 và INT8")
    parser.add_argument("--source", required=True, help="File video, thư mục ảnh hoặc chỉ số webcam")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Thư mục mô hình")
    parser.add_argument("--max-frames", type=int, default=300, help="Số khung đo cho mỗi độ chính xác")
    parser.add_argument("--warmup", type=int, default=10, help="Số khung khởi động không tính")
    parser.add_argument("--precisions", default="fp32,int8", help="Danh sách độ chính xác, phân tách bằng dấu phẩy")
    parser.add_argument("--image-fps", type=float, default=15.0)
    parser.add_argument("--threads", type=int, default=0, help="Số luồng intra-op của onnxruntime (0 = mặc định)")
    parser.add_argument("--max-width", type=int, default=640, help="Cạnh dài tối đa của khung trước Face Mesh và mô hình (0 = giữ nguyên)")
    parser.add_argument("--disable-models", default=DEFAULT_DISABLED_MODELS, help=f"Danh sách tên mô hình bỏ qua, phân tách bằng dấu phẩy (mặc định \"{DEFAULT_DISABLED_MODELS}\"; \"none\" = bật mọi mô hình)")
    parser.add_argument("--model-signals", default=DEFAULT_MODEL_SIGNALS, help="Lọc tín hiệu theo mô hình, dạng \"behavior=hands_off_wheel\"")
    parser.add_argument("--full-res-crops", action=argparse.BooleanOptionalAction, default=DEFAULT_FULL_RES_CROPS, help="Cắt vùng cho mô hình phân loại từ khung gốc")
    parser.add_argument("--output", default=str(EDGE_ROOT / "reports" / "benchmark.json"))
    return parser.parse_args(argv)


def summarize(values):
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(array.mean()), 3),
        "p50": round(float(np.percentile(array, 50)), 3),
        "p95": round(float(np.percentile(array, 95)), 3),
    }


def benchmark_precision(args, precision):
    from edge_client.analyzer import TemporalAnalyzer
    from edge_client.camera import create_source
    from edge_client.models import ModelBank
    from edge_client.pipeline import Pipeline

    source = create_source(args.source, loop=not str(args.source).isdigit(), image_fps=args.image_fps)
    bank = ModelBank(args.models_dir, precision, intra_op_threads=args.threads or None, disabled_models=_parse_names(args.disable_models), signal_filters=args.model_signals or None)
    analyzer = TemporalAnalyzer()
    pipeline = Pipeline(bank, max_side=args.max_width, settings=analyzer.settings, full_resolution_crops=args.full_res_crops)
    samples = {stage: [] for stage in STAGES}
    per_model = {name: [] for name in bank.runners}
    measured = 0
    faces = 0
    total_frames = args.warmup + args.max_frames
    measure_started = None
    try:
        for index in range(total_frames):
            read_started = time.perf_counter()
            packet = source.read()
            if packet is None:
                break
            read_ms = (time.perf_counter() - read_started) * 1000.0
            if index == args.warmup:
                measure_started = time.perf_counter()
            result = pipeline.process(packet)
            analyzer_started = time.perf_counter()
            analyzer.update(packet.timestamp, result.face_detected, result.features, result.probabilities)
            analyzer_ms = (time.perf_counter() - analyzer_started) * 1000.0
            if index < args.warmup:
                continue
            measured += 1
            faces += 1 if result.face_detected else 0
            latency = result.latency
            values = {
                "read_ms": read_ms,
                "resize_ms": latency.get("resize_ms", 0.0),
                "landmark_ms": latency["landmark_ms"],
                "features_ms": latency["features_ms"],
                "preprocess_ms": latency["preprocess_ms"],
                "inference_ms": latency["inference_ms"],
                "models_ms": latency["models_ms"],
                "analyzer_ms": analyzer_ms,
                "total_ms": read_ms + latency["total_ms"] + analyzer_ms,
            }
            for stage, value in values.items():
                samples[stage].append(value)
            for name, value in latency["per_model_ms"].items():
                per_model.setdefault(name, []).append(value)
        elapsed = time.perf_counter() - measure_started if measure_started else 0.0
    finally:
        pipeline.close()
        source.close()
    return {
        "precision_requested": precision,
        "geometry_only": bank.geometry_only,
        "model_version": bank.model_version,
        "models": [
            {
                "name": runner.name,
                "version": runner.version,
                "precision_used": runner.precision,
                "file": Path(runner.path).name,
                "input_crop": runner.input_crop,
                "run_every_n_frames": runner.every_n,
                "runs": runner.run_count,
            }
            for runner in bank.runners.values()
        ],
        "warnings": bank.warnings,
        "frames_measured": measured,
        "face_detection_rate": round(faces / measured, 4) if measured else None,
        "elapsed_seconds": round(elapsed, 3),
        "fps_mean": round(measured / elapsed, 2) if elapsed > 0 else None,
        "stages_ms": {stage: summarize(values) for stage, values in samples.items()},
        "per_model_ms": {name: summarize(values) for name, values in per_model.items()},
    }


def environment_info():
    import cv2
    import onnxruntime

    try:
        import mediapipe

        mediapipe_version = mediapipe.__version__
    except Exception:
        mediapipe_version = None
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "opencv": cv2.__version__,
        "mediapipe": mediapipe_version,
        "edge_client": __version__,
    }


def main(argv=None):
    from edge_client.main import setup_logging

    args = parse_args(argv)
    setup_logging()
    precisions = [item.strip() for item in args.precisions.split(",") if item.strip() in ("fp32", "int8")]
    report = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "source": str(args.source),
        "models_dir": str(Path(args.models_dir).resolve()),
        "max_frames": args.max_frames,
        "warmup": args.warmup,
        "environment": environment_info(),
        "results": {},
    }
    for precision in precisions:
        logger.info("Đo hiệu năng %s...", precision.upper())
        result = benchmark_precision(args, precision)
        report["results"][precision] = result
        stages = result["stages_ms"]
        logger.info(
            "%s: %s khung/giây, tổng p50 %s ms / p95 %s ms, mặt p50 %s ms, mô hình p50 %s ms / p95 %s ms",
            precision.upper(),
            result["fps_mean"],
            stages["total_ms"]["p50"],
            stages["total_ms"]["p95"],
            stages["landmark_ms"]["p50"],
            stages["models_ms"]["p50"],
            stages["models_ms"]["p95"],
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Đã ghi %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
