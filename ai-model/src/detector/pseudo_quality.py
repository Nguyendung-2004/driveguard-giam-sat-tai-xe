import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import METRICS_DIR, RAW, save_json
from owl_labeler import box_iou
from pseudo_run_io import load_pseudo
from viz import read_yolo_labels

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]


def yolo_to_xyxy(box, width, height):
    _, cx, cy, bw, bh = box
    return [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height]


def match_stats(pairs, class_name):
    rows = []
    for threshold in THRESHOLDS:
        tp = fp = fn = 0
        for human_boxes, detections in pairs:
            predicted = [d["box"] for d in detections if d["class_name"] == class_name and d["confidence"] >= threshold]
            used = set()
            for human in human_boxes:
                best, best_iou = None, 0.0
                for index, box in enumerate(predicted):
                    if index in used:
                        continue
                    iou = box_iou(human, box)
                    if iou > best_iou:
                        best, best_iou = index, iou
                if best is not None and best_iou >= 0.5:
                    used.add(best)
                    tp += 1
                else:
                    fn += 1
            fp += len(predicted) - len(used)
        rows.append({
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        })
    return rows


def label_path_for(image_rel):
    image_path = RAW / image_rel
    if "det_manuka" in image_rel:
        return image_path.parents[2] / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    if "det_dms_kien" in image_rel:
        return image_path.parents[1] / "label" / f"{image_path.stem}.txt"
    raise ValueError(image_rel)


def collect(pseudo, human_class_id, class_filter=None):
    pairs = []
    for record in pseudo.values():
        if class_filter and not class_filter(record["path"]):
            continue
        boxes = read_yolo_labels(label_path_for(record["path"]))
        human = [yolo_to_xyxy(b, record["width"], record["height"]) for b in boxes if b[0] == human_class_id]
        if human:
            pairs.append((human, record["detections"]))
    return pairs


def main():
    report = {"description": "Ước lượng chất lượng nhãn giả OWLv2 so với box do người gán (khớp khi IoU ≥ 0,5, mỗi box người khớp tối đa 1 box OWLv2)"}
    manuka = load_pseudo("manuka_phone")
    if manuka:
        pairs = collect(manuka, 3)
        report["manuka_phone"] = {"images": len(pairs), "boxes": sum(len(h) for h, _ in pairs), "rows": match_stats(pairs, "phone")}
    kien = load_pseudo("kien") | load_pseudo("kien_quality")
    if kien:
        for class_id, class_name, key in [(0, "cigarette", "kien_cigarette"), (1, "drink", "kien_drink")]:
            pairs = collect(kien, class_id)
            report[key] = {"images": len(pairs), "boxes": sum(len(h) for h, _ in pairs), "rows": match_stats(pairs, class_name)}
    save_json(METRICS_DIR / "dms_objects_pseudo_quality.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
