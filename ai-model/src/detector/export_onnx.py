import argparse
import csv
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import onnxruntime as ort

from common import CLASS_TO_SIGNAL, CLASSES, METRICS_DIR, MODELS_DIR, PROCESSED, SEED, SIGNAL_REGION, load_json, read_image, save_json
from dgcore.detection import decode_yolov8, prepare_detection_input

DATASET = PROCESSED / "dataset"
RUNS_DIR = PROCESSED / "runs"
EXPORT_DIR = PROCESSED / "export"


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(reference, candidate, iou_threshold=0.9):
    used = set()
    matched = 0
    ious = []
    for ref in reference:
        best, best_iou = None, 0.0
        for index, cand in enumerate(candidate):
            if index in used or cand["class_name"] != ref["class_name"]:
                continue
            iou = box_iou(ref["box"], cand["box"])
            if iou > best_iou:
                best, best_iou = index, iou
        if best is not None:
            used.add(best)
            ious.append(best_iou)
            if best_iou >= iou_threshold:
                matched += 1
    return matched, ious


def ultralytics_detections(result):
    boxes = result.boxes
    return [
        {"class_name": CLASSES[int(c)], "confidence": float(s), "box": [float(v) for v in b]}
        for b, s, c in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())
    ]


def build_spec(arch, onnx_int8, metrics, dataset_text, conf_threshold):
    return {
        "name": "dms_objects",
        "task": "detection",
        "version": "1.0.0",
        "architecture": arch,
        "onnx_fp32": "dms_objects_fp32.onnx",
        "onnx_int8": onnx_int8,
        "input_name": "images",
        "output_name": "output0",
        "input_crop": "full_frame",
        "input_size": [640, 640],
        "letterbox": True,
        "color": "rgb",
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "output_format": "yolov8",
        "classes": CLASSES,
        "conf_threshold": conf_threshold,
        "iou_threshold": 0.45,
        "class_to_signal": CLASS_TO_SIGNAL,
        "signal_region": SIGNAL_REGION,
        "signal_region_without_face": {},
        "near_face_signals": True,
        "run_every_n_frames": 4,
        "dataset": dataset_text,
        "metrics": metrics,
        "trained_at": datetime.now().replace(microsecond=0).isoformat(),
    }


def test_images(count):
    rows = []
    with open(DATASET / "manifest.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "test" and any(int(row[c]) for c in CLASSES):
                rows.append(row)
    rng = random.Random(SEED)
    by_source = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    chosen = []
    while len(chosen) < count and any(by_source.values()):
        for source in sorted(by_source):
            if by_source[source]:
                chosen.append(by_source[source].pop(rng.randrange(len(by_source[source]))))
    return [DATASET / row["file"] for row in chosen[:count]]


def ort_session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def dgcore_detect(session, spec, image):
    tensor, info = prepare_detection_input(image, spec)
    output = session.run([spec["output_name"]], {spec["input_name"]: tensor})[0]
    return decode_yolov8(output, spec, info, image.shape)


def verify_against_ultralytics(pt_path, onnx_path, spec, count):
    from ultralytics import YOLO

    paths = test_images(count)
    session = ort_session(onnx_path, 4)
    pt_model = YOLO(str(pt_path))
    onnx_model = YOLO(str(onnx_path), task="detect")
    rows = []
    totals = {"pt": [0, 0, 0], "onnx": [0, 0, 0]}
    all_ious = {"pt": [], "onnx": []}
    for path in paths:
        image = read_image(path)
        ours = dgcore_detect(session, spec, image)
        row = {"image": path.name, "dgcore_boxes": len(ours)}
        for key, model in [("pt", pt_model), ("onnx", onnx_model)]:
            result = model.predict(image, conf=spec["conf_threshold"], iou=spec["iou_threshold"], imgsz=640, device="cpu", verbose=False)[0]
            reference = ultralytics_detections(result)
            matched, ious = match_detections(reference, ours)
            row[f"{key}_boxes"] = len(reference)
            row[f"{key}_matched_iou_0_9"] = matched
            totals[key][0] += len(reference)
            totals[key][1] += matched
            totals[key][2] += int(len(reference) == len(ours))
            all_ious[key] += ious
        rows.append(row)
    summary = {}
    for key in totals:
        summary[key] = {
            "reference_boxes": totals[key][0],
            "matched_same_class_iou_ge_0_9": totals[key][1],
            "images_same_box_count": totals[key][2],
            "images": len(paths),
            "iou_min": round(float(min(all_ious[key])), 4) if all_ious[key] else None,
            "iou_median": round(float(np.median(all_ious[key])), 4) if all_ious[key] else None,
        }
    return {"summary": summary, "rows": rows}


def calibration_reader(spec, count):
    from onnxruntime.quantization import CalibrationDataReader

    val_files = sorted((DATASET / "images" / "val").glob("*.jpg"))
    random.Random(SEED).shuffle(val_files)
    val_files = val_files[:count]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.iterator = iter(val_files)

        def get_next(self):
            path = next(self.iterator, None)
            if path is None:
                return None
            tensor, _ = prepare_detection_input(read_image(path), spec)
            return {spec["input_name"]: tensor}

    return Reader()


def quantize(fp32_path, int8_path, spec, method, per_channel, calibration_count):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = fp32_path.with_name(fp32_path.stem + "_prep.onnx")
    if prepared.exists():
        prepared.unlink()
    quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=True)
    if int8_path.exists():
        int8_path.unlink()
    quantize_static(
        str(prepared),
        str(int8_path),
        calibration_reader(spec, calibration_count),
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile, "entropy": CalibrationMethod.Entropy}[method],
        op_types_to_quantize=["Conv"],
    )


def cpu_timing(onnx_path, spec, threads, runs=60):
    session = ort_session(onnx_path, threads)
    image = read_image(test_images(1)[0])
    tensor, info = prepare_detection_input(image, spec)
    for _ in range(5):
        session.run([spec["output_name"]], {spec["input_name"]: tensor})
    model_times = []
    total_times = []
    for _ in range(runs):
        start = time.perf_counter()
        tensor, info = prepare_detection_input(image, spec)
        model_start = time.perf_counter()
        output = session.run([spec["output_name"]], {spec["input_name"]: tensor})[0]
        model_end = time.perf_counter()
        decode_yolov8(output, spec, info, image.shape)
        end = time.perf_counter()
        model_times.append((model_end - model_start) * 1000)
        total_times.append((end - start) * 1000)
    return {"threads": threads, "model_ms_median": round(float(np.median(model_times)), 2), "pipeline_ms_median": round(float(np.median(total_times)), 2), "runs": runs}


def onnx_test_metrics(onnx_path):
    from ultralytics import YOLO

    from evaluate_detector import metrics_payload

    model = YOLO(str(onnx_path), task="detect")
    results = model.val(data=str(DATASET / "data.yaml"), split="test", imgsz=640, batch=1, device="cpu", conf=0.001, iou=0.6, plots=False, verbose=False)
    return metrics_payload(results)


def replace_file(source, target):
    target = Path(target)
    if target.exists():
        target.unlink()
    shutil.copyfile(source, target)


def replace_json(target, payload):
    target = Path(target)
    if target.exists():
        target.unlink()
    save_json(target, payload)


def default_dataset_text():
    summary = load_json(DATASET / "split_summary.json")
    totals = summary["totals"]
    sizes = " / ".join(f"{totals[s]['images']}" for s in ["train", "val", "test"])
    return (
        f"Gộp {len(summary['per_source'])} nguồn mở (DMS_dataset, AnywayLabs, Manuka, vibrantturtle, ảnh web hút thuốc QoDe/ccclllwww, video tổng hợp bigamma); "
        f"train/val/test = {sizes} ảnh, chia theo nhóm video/phiên/gần trùng; nhãn người cho cigarette/drink (DMS_dataset) và phone (Manuka), còn lại nhãn giả OWLv2 đã lọc"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--verify-count", type=int, default=30)
    parser.add_argument("--dataset-text", default="")
    parser.add_argument("--skip-int8", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-file", default="")
    args = parser.parse_args()
    if args.eval_file:
        args.eval_file = str(Path(args.eval_file).resolve())
    if not args.dataset_text:
        args.dataset_text = default_dataset_text()
    os.chdir(PROCESSED)
    global MODELS_DIR, METRICS_DIR
    if args.smoke:
        MODELS_DIR = EXPORT_DIR / "smoke_models"
        METRICS_DIR = EXPORT_DIR / "smoke_metrics"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    pt_path = RUNS_DIR / args.run / "weights" / "best.pt"
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    exported = Path(YOLO(str(pt_path)).export(format="onnx", opset=17, imgsz=640, dynamic=False, simplify=True, nms=False, device="cpu"))
    fp32_path = EXPORT_DIR / "dms_objects_fp32.onnx"
    shutil.copyfile(exported, fp32_path)
    session = ort_session(fp32_path, 1)
    io_info = {
        "inputs": [(i.name, i.shape) for i in session.get_inputs()],
        "outputs": [(o.name, o.shape) for o in session.get_outputs()],
    }
    print("ONNX:", io_info, flush=True)
    eval_raw = load_json(Path(args.eval_file) if args.eval_file else METRICS_DIR / "dms_objects_eval_raw.json")[args.run]
    test_all = eval_raw["test_all"]
    metrics = {"map50": test_all["map50"], "map50_95": test_all["map50_95"], "precision": test_all["precision"], "recall": test_all["recall"]}
    spec = build_spec(args.arch, None, metrics, args.dataset_text, args.conf)
    verification = verify_against_ultralytics(pt_path, fp32_path, spec, args.verify_count)
    print("Kiểm tra dgcore vs Ultralytics:", verification["summary"], flush=True)
    low_spec = dict(spec, conf_threshold=0.1)
    verification_low = verify_against_ultralytics(pt_path, fp32_path, low_spec, args.verify_count)
    print("Kiểm tra dgcore vs Ultralytics (ngưỡng 0,1):", verification_low["summary"], flush=True)
    report = {
        "run": args.run,
        "onnx_io": io_info,
        "opset": 17,
        "verification_dgcore_vs_ultralytics": verification,
        "verification_dgcore_vs_ultralytics_conf_0_1": verification_low,
        "verification_rule": "Cùng ảnh test, cùng ngưỡng conf/iou; box Ultralytics (model.predict của .pt và của chính file ONNX) được ghép với box dgcore cùng lớp theo IoU lớn nhất, mỗi box dgcore dùng một lần; đạt khi IoU ≥ 0,9",
        "fp32": {
            "size_mb": round(fp32_path.stat().st_size / 2 ** 20, 2),
            "timing": [cpu_timing(fp32_path, spec, 1), cpu_timing(fp32_path, spec, 4)],
        },
    }
    save_json(METRICS_DIR / "dms_objects_quantization.json", report)
    report["fp32"]["test_metrics_onnx_cpu"] = onnx_test_metrics(fp32_path)
    save_json(METRICS_DIR / "dms_objects_quantization.json", report)
    int8_name = None
    if not args.skip_int8:
        attempts = []
        chosen = None
        for method, per_channel in [("minmax", True), ("percentile", True), ("entropy", False)]:
            int8_path = EXPORT_DIR / f"dms_objects_int8_{method}.onnx"
            try:
                quantize(fp32_path, int8_path, spec, method, per_channel, 200)
                test_metrics = onnx_test_metrics(int8_path)
                attempt = {
                    "method": method,
                    "per_channel": per_channel,
                    "size_mb": round(int8_path.stat().st_size / 2 ** 20, 2),
                    "test_metrics_onnx_cpu": test_metrics,
                    "timing": [cpu_timing(int8_path, spec, 1), cpu_timing(int8_path, spec, 4)],
                }
            except Exception as error:
                attempt = {"method": method, "error": f"{type(error).__name__}: {str(error)[:300]}"}
            attempts.append(attempt)
            print("INT8:", {k: v for k, v in attempt.items() if k != "test_metrics_onnx_cpu"}, flush=True)
            save_json(METRICS_DIR / "dms_objects_quantization.json", report | {"int8_attempts": attempts})
            fp32_map = report["fp32"]["test_metrics_onnx_cpu"]["map50_95"]
            if "test_metrics_onnx_cpu" in attempt:
                drop = fp32_map - attempt["test_metrics_onnx_cpu"]["map50_95"]
                attempt["map50_95_drop_points"] = round(drop * 100, 2)
                faster = attempt["timing"][0]["model_ms_median"] < report["fp32"]["timing"][0]["model_ms_median"]
                if drop <= 0.02 and faster:
                    chosen = (method, int8_path)
                    break
        report["int8_attempts"] = attempts
        report["int8_rule"] = "Chọn INT8 nếu mAP50-95 test (ONNX CPU) giảm ≤ 2 điểm % và nhanh hơn FP32 khi chạy 1 luồng; nếu không đạt thì onnx_int8 = null"
        if chosen:
            replace_file(chosen[1], MODELS_DIR / "dms_objects_int8.onnx")
            int8_name = "dms_objects_int8.onnx"
            report["int8_chosen"] = chosen[0]
        else:
            report["int8_chosen"] = None
    replace_file(fp32_path, MODELS_DIR / "dms_objects_fp32.onnx")
    stale_int8 = MODELS_DIR / "dms_objects_int8.onnx"
    if not int8_name and stale_int8.exists():
        stale_int8.unlink()
    spec = build_spec(args.arch, int8_name, metrics, args.dataset_text, args.conf)
    if int8_name:
        chosen_attempt = next(a for a in report["int8_attempts"] if a.get("method") == report["int8_chosen"])
        spec["metrics"]["map50_95_int8"] = chosen_attempt["test_metrics_onnx_cpu"]["map50_95"]
        spec["metrics"]["map50_int8"] = chosen_attempt["test_metrics_onnx_cpu"]["map50"]
    replace_json(MODELS_DIR / "dms_objects.json", spec)
    save_json(METRICS_DIR / "dms_objects_quantization.json", report)
    print("Hoàn tất xuất ONNX", flush=True)


if __name__ == "__main__":
    sys.exit(main())
