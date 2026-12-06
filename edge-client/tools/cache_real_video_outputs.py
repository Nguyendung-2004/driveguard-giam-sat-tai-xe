import argparse
import copy
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

EDGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EDGE_ROOT.parent
for candidate in (str(EDGE_ROOT), str(PROJECT_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

DEFAULT_GROUND_TRUTH = EDGE_ROOT / "data" / "real_videos" / "ground_truth.json"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "ai-model" / "models"
CACHE_DETECTION_CONF = 0.05


def variant_specs(models_dir):
    from dgcore.preprocess import load_model_specs

    models_dir = Path(models_dir)
    current = load_model_specs(models_dir, tasks=("classification", "detection"))
    archive = models_dir / "_archive"
    variants = {}
    for name in ("behavior", "smoking"):
        if name in current:
            variants[name] = current[name]
    if "eye_state" in current:
        variants[f"eye_state_v{current['eye_state']['version'].split('.')[0]}"] = current["eye_state"]
    if "yawn" in current:
        variants[f"yawn_v{current['yawn']['version'].split('.')[0]}"] = current["yawn"]
    for base in ("eye_state", "yawn"):
        path = archive / f"{base}_v1.json"
        if path.is_file():
            spec = json.loads(path.read_text(encoding="utf-8"))
            spec["_dir"] = str(archive)
            spec["onnx_fp32"] = f"{base}_v1_fp32.onnx"
            spec["onnx_int8"] = f"{base}_v1_int8.onnx"
            variants[f"{base}_v1"] = spec
    if "dms_objects" in current:
        spec = copy.deepcopy(current["dms_objects"])
        spec["conf_threshold"] = CACHE_DETECTION_CONF
        spec["run_every_n_frames"] = 1
        variants["dms_objects"] = spec
    return variants


class RecordingBank:
    def __init__(self, models_dir, precisions, threads):
        from edge_client.models import DetectionRunner, ModelRunner

        self.runners = {}
        for name, spec in variant_specs(models_dir).items():
            for precision in precisions:
                factory = DetectionRunner if spec.get("task") == "detection" else ModelRunner
                runner = factory(spec, precision, threads)
                if runner.precision != precision:
                    continue
                self.runners[f"{name}:{precision}"] = runner
                if factory is ModelRunner and runner.requires_face:
                    self.runners[f"{name}:{precision}:full"] = ModelRunner(spec, precision, threads)
        self.frame_records = []
        self.timing = {key: [0.0, 0] for key in self.runners}

    def run(self, frame, observation, crop_source=None):
        record = {}
        for key, runner in self.runners.items():
            if key.endswith(":full") and crop_source is not None:
                result = runner.step(crop_source[0], crop_source[1])
            else:
                result = runner.step(frame, observation)
            if result.ran:
                self.timing[key][0] += result.preprocess_ms + result.inference_ms
                self.timing[key][1] += 1
            if getattr(runner, "task", "classification") == "detection":
                record[key] = [(item["class_name"], round(float(item["confidence"]), 4), [round(value, 1) for value in item["box"]]) for item in (result.detections or [])]
            else:
                record[key] = {signal: round(float(value), 5) for signal, value in result.signals.items()} if result.signals else None
        self.frame_records.append(record)
        return {}, {"preprocess_ms": 0.0, "inference_ms": 0.0, "models": {}, "detections": []}


def cache_clip(clip, videos_dir, models_dir, precisions, threads, out_dir):
    import numpy as np

    from edge_client.camera import VideoFileSource
    from edge_client.pipeline import Pipeline

    started = time.perf_counter()
    bank = RecordingBank(models_dir, precisions, threads)
    source = VideoFileSource(Path(videos_dir) / clip["file"])
    pipeline = Pipeline(bank, full_resolution_crops=True)
    frames = []
    try:
        while True:
            packet = source.read()
            if packet is None:
                break
            result = pipeline.process(packet)
            observation = result.observation
            frames.append(
                {
                    "t": float(packet.timestamp),
                    "face": bool(result.face_detected),
                    "features": {key: (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value) for key, value in result.features.items()} if result.features else None,
                    "turned_face": bool(result.turned_face),
                    "points": observation.points.astype(np.float16) if observation is not None else None,
                    "size": (int(packet.frame.shape[1]), int(packet.frame.shape[0])),
                    "rejection": result.rejection_reason,
                    "landmark_ms": round(result.latency["landmark_ms"], 3),
                }
            )
    finally:
        pipeline.close()
        source.close()
    for frame, record in zip(frames, bank.frame_records):
        frame["models"] = record
    payload = {
        "file": clip["file"],
        "split": clip.get("split"),
        "fps": source.fps,
        "frames": frames,
        "variants": sorted(bank.runners),
        "variant_versions": {key: runner.version for key, runner in bank.runners.items()},
        "timing_ms": {key: (total / count if count else None) for key, (total, count) in bank.timing.items()},
        "run_every_n": {key: runner.every_n for key, runner in bank.runners.items()},
        "detection_conf": CACHE_DETECTION_CONF,
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    out_path = Path(out_dir) / f"{Path(clip['file']).stem}.pkl"
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, out_path)
    return clip["file"], len(frames), payload["wall_seconds"]


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Chạy Face Mesh + mọi biến thể mô hình một lần trên video thật, lưu đầu ra từng khung để dò ngưỡng nhanh")
    parser.add_argument("--ground-truth", default=str(DEFAULT_GROUND_TRUTH))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--split", default="val")
    parser.add_argument("--clips", default=None)
    parser.add_argument("--precisions", default="fp32,int8")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    ground_truth_path = Path(args.ground_truth).resolve()
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    splits = {item.strip() for item in args.split.split(",")}
    wanted = {item.strip() for item in args.clips.split(",")} if args.clips else None
    clips = [clip for clip in ground_truth["clips"] if clip.get("split") in splits and (wanted is None or clip["file"] in wanted)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    precisions = tuple(item.strip() for item in args.precisions.split(",") if item.strip())
    print(f"Lưu đầu ra {len(clips)} clip ({', '.join(sorted(splits))}) · độ chính xác {precisions} · {args.workers} tiến trình", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(cache_clip, clip, str(ground_truth_path.parent), args.models_dir, precisions, args.threads, str(out_dir)) for clip in clips]
        for future in as_completed(futures):
            name, frames, seconds = future.result()
            print(f"  xong {name}: {frames} khung, {seconds:.1f} giây", flush=True)
    print(f"Tổng {time.perf_counter() - started:.1f} giây", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
