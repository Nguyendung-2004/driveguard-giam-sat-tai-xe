import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from common import CLASSES, METRICS_DIR, PROCESSED, RAW, load_json, read_image, save_json

DATASET = PROCESSED / "dataset"
RUNS_DIR = PROCESSED / "runs"


def metrics_payload(results):
    box = results.box
    per_class = {}
    for index, class_index in enumerate(box.ap_class_index):
        name = CLASSES[int(class_index)]
        per_class[name] = {
            "precision": round(float(box.p[index]), 4),
            "recall": round(float(box.r[index]), 4),
            "map50": round(float(box.ap50[index]), 4),
            "map50_95": round(float(box.ap[index]), 4),
        }
    counts = {}
    if hasattr(results, "nt_per_class") and results.nt_per_class is not None:
        counts = {CLASSES[i]: int(n) for i, n in enumerate(results.nt_per_class)}
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class": per_class,
        "instances_per_class": counts,
    }


DEVICE = {"value": "0"}


def count_instances(data_yaml, split):
    import yaml

    config = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(config["path"])
    entry = root / config[split]
    if entry.suffix == ".txt":
        images = [Path(line.strip()) for line in entry.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        images = sorted(entry.glob("*.jpg"))
    counts = {name: 0 for name in CLASSES}
    images_with = {name: 0 for name in CLASSES}
    for image in images:
        label = Path(str(image).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")).with_suffix(".txt")
        present = set()
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    name = CLASSES[int(parts[0])]
                    counts[name] += 1
                    present.add(name)
        for name in present:
            images_with[name] += 1
    return {"images": len(images), "instances_per_class": counts, "images_per_class": images_with}


def validate(model, data_yaml, split, imgsz=640, batch=16):
    results = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=DEVICE["value"], conf=0.001, iou=0.6, plots=False, verbose=False, workers=2)
    payload = metrics_payload(results)
    payload.update(count_instances(data_yaml, split))
    return payload


def center_in(box, region, expand=1.2):
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    rcx = (region[0] + region[2]) / 2
    rcy = (region[1] + region[3]) / 2
    return abs(cx - rcx) <= (region[2] - region[0]) / 2 * expand and abs(cy - rcy) <= (region[3] - region[1]) / 2 * expand


def predict_boxes(model, image_paths, conf, imgsz=640, batch=16):
    output = {}
    for start in range(0, len(image_paths), batch):
        chunk = image_paths[start:start + batch]
        images = [read_image(RAW / p) for p in chunk]
        results = model.predict(images, conf=conf, iou=0.45, imgsz=imgsz, device=DEVICE["value"], verbose=False)
        for path, result in zip(chunk, results):
            boxes = result.boxes
            output[path] = [
                {"class_name": CLASSES[int(c)], "confidence": float(s), "box": [float(v) for v in b]}
                for b, s, c in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())
            ]
    return output


def region_and_image_eval(model, split, conf_levels=(0.25, 0.4, 0.5)):
    region_eval = [e for e in load_json(DATASET / "region_eval.json") if e["split"] == split]
    image_eval = [e for e in load_json(DATASET / "image_eval.json") if e["split"] == split]
    paths = sorted({e["path"] for e in region_eval + image_eval})
    predictions = predict_boxes(model, paths, conf=min(conf_levels))
    report = {"region_hit": {}, "image_recall": {}}
    for conf in conf_levels:
        grouped = defaultdict(lambda: [0, 0])
        for entry in region_eval:
            hits = [d for d in predictions[entry["path"]] if d["class_name"] == entry["class"] and d["confidence"] >= conf and any(center_in(d["box"], r) for r in entry["regions"])]
            key = f"{entry['source']}|{entry.get('behavior', entry['class'])}"
            grouped[key][0] += 1 if hits else 0
            grouped[key][1] += 1
        report["region_hit"][str(conf)] = {k: {"hit": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else None} for k, v in sorted(grouped.items())}
        grouped = defaultdict(lambda: [0, 0])
        for entry in image_eval:
            found = any(d["class_name"] == entry["class"] and d["confidence"] >= conf for d in predictions[entry["path"]])
            key = f"{entry['source']}|{entry.get('prefix', entry.get('origin_dataset', ''))}"
            grouped[key][0] += int(found)
            grouped[key][1] += 1
            grouped[f"{entry['source']}|tất cả"][0] += int(found)
            grouped[f"{entry['source']}|tất cả"][1] += 1
        report["image_recall"][str(conf)] = {k: {"found": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else None} for k, v in sorted(grouped.items())}
    return report


def negative_false_alarm(model, split, conf_levels=(0.25, 0.4, 0.5)):
    import csv

    rows = []
    with open(DATASET / "manifest.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split and not any(int(row[c]) for c in CLASSES) and row["source"] in {"manuka_neg", "kien", "anyway"}:
                rows.append(row)
    report = {}
    if not rows:
        return report
    from ultralytics.utils import LOGGER

    images = [str(DATASET / r["file"]) for r in rows]
    results_all = []
    for start in range(0, len(images), 16):
        results_all += model.predict(images[start:start + 16], conf=min(conf_levels), imgsz=640, device=DEVICE["value"], verbose=False)
    for conf in conf_levels:
        grouped = defaultdict(lambda: defaultdict(int))
        for row, result in zip(rows, results_all):
            names = {CLASSES[int(c)] for c, s in zip(result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()) if s >= conf}
            grouped[row["source"]]["images"] += 1
            grouped[row["source"]]["any"] += int(bool(names))
            for name in names:
                grouped[row["source"]][name] += 1
        report[str(conf)] = {source: {k: v for k, v in counts.items()} | {"false_alarm_rate": round(counts["any"] / counts["images"], 4)} for source, counts in grouped.items()}
    return report


def evaluate_run(name, split_sources):
    from ultralytics import YOLO

    weights = RUNS_DIR / name / "weights" / "best.pt"
    model = YOLO(str(weights))
    payload = {"name": name, "weights": str(weights.relative_to(PROCESSED.parent.parent))}
    start = time.time()
    payload["val_all"] = validate(model, DATASET / "data.yaml", "val")
    if split_sources:
        payload["test_all"] = validate(model, DATASET / "data.yaml", "test")
        payload["test_per_source"] = {}
        for yaml_file in sorted((DATASET / "lists").glob("test_*.yaml")):
            source = yaml_file.stem[len("test_"):]
            payload["test_per_source"][source] = validate(model, yaml_file, "test")
        payload["test_region_image"] = region_and_image_eval(model, "test")
        payload["test_negative_false_alarm"] = negative_false_alarm(model, "test")
        payload["val_region_image"] = region_and_image_eval(model, "val")
    payload["eval_seconds"] = round(time.time() - start, 1)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    DEVICE["value"] = args.device
    if args.output:
        args.output = str(Path(args.output).resolve())
    os.chdir(PROCESSED)
    report = {}
    for name in args.models:
        print(f"== Đánh giá {name}", flush=True)
        report[name] = evaluate_run(name, args.full)
        save_json(Path(args.output) if args.output else METRICS_DIR / "dms_objects_eval_raw.json", report)
    print("Hoàn tất đánh giá", flush=True)


if __name__ == "__main__":
    sys.exit(main())
