import json
from pathlib import Path

import numpy as np

AI_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = AI_ROOT / "data" / "processed" / "detector_weights"

PROMPTS = {
    "phone": ["cell phone", "smartphone", "mobile phone"],
    "cigarette": ["cigarette", "lit cigarette"],
    "drink": ["cup", "bottle", "can", "coffee cup"],
}


class WorldLabeler:
    def __init__(self, weights="yolov8m-worldv2.pt", classes=("phone", "cigarette", "drink"), device=0, imgsz=640):
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(str(WEIGHTS / weights))
        self.prompt_names = []
        self.prompt_to_class = []
        for class_name in classes:
            for prompt in PROMPTS[class_name]:
                self.prompt_names.append(prompt)
                self.prompt_to_class.append(class_name)
        self.model.set_classes(self.prompt_names)
        self.device = device
        self.imgsz = imgsz

    def predict(self, images, conf=0.05):
        results = self.model.predict(images, conf=conf, iou=0.5, imgsz=self.imgsz, device=self.device, verbose=False, half=True)
        outputs = []
        for result in results:
            height, width = result.orig_shape
            items = []
            if result.boxes is not None and len(result.boxes):
                xyxy = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                prompt_ids = result.boxes.cls.cpu().numpy().astype(int)
                for box, score, prompt_id in zip(xyxy, scores, prompt_ids):
                    items.append({
                        "class_name": self.prompt_to_class[prompt_id],
                        "prompt": self.prompt_names[prompt_id],
                        "confidence": float(score),
                        "box": [float(v) for v in box],
                    })
            outputs.append({"width": int(width), "height": int(height), "detections": merge_same_class(items)})
        return outputs


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_same_class(items, iou_threshold=0.5):
    items = sorted(items, key=lambda item: -item["confidence"])
    kept = []
    for item in items:
        if any(k["class_name"] == item["class_name"] and box_iou(k["box"], item["box"]) >= iou_threshold for k in kept):
            continue
        kept.append(item)
    return kept


def center_inside(box, region):
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def to_yolo_line(class_id, box, width, height):
    x1, y1, x2, y2 = box
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    cx = (x1 + x2) / 2 / width
    cy = (y1 + y2) / 2 / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
