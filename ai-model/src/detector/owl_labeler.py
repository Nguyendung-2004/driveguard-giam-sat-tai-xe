import cv2
import numpy as np
import torch
from PIL import Image

from common import CLASSES

OWL_MODEL = "google/owlv2-base-patch16-ensemble"

OWL_PROMPTS = {
    "phone": ["a photo of a cell phone", "a photo of a smartphone"],
    "cigarette": ["a photo of a cigarette"],
    "drink": ["a photo of a cup", "a photo of a bottle", "a photo of a drink can"],
}


class OwlLabeler:
    def __init__(self, classes=CLASSES, device="cuda"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.processor = Owlv2Processor.from_pretrained(OWL_MODEL)
        self.model = Owlv2ForObjectDetection.from_pretrained(OWL_MODEL, torch_dtype=torch.float16).to(device).eval()
        self.device = device
        self.prompts = []
        self.prompt_class = []
        for class_name in classes:
            for prompt in OWL_PROMPTS[class_name]:
                self.prompts.append(prompt)
                self.prompt_class.append(class_name)
        self.text_inputs = self.processor(text=[self.prompts], return_tensors="pt").to(device)

    def fast_pixels(self, image_bgr):
        height, width = image_bgr.shape[:2]
        side = max(height, width)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        canvas = np.full((side, side, 3), 0.5, dtype=np.float32)
        canvas[:height, :width] = rgb
        size = self.processor.image_processor.size["height"]
        resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
        mean = np.asarray(self.processor.image_processor.image_mean, dtype=np.float32)
        std = np.asarray(self.processor.image_processor.image_std, dtype=np.float32)
        normalized = (resized - mean) / std
        return torch.from_numpy(normalized.transpose(2, 0, 1)[None].copy())

    def _run(self, pixels, images_bgr, threshold):
        count = pixels.shape[0]
        input_ids = self.text_inputs["input_ids"].repeat(count, 1)
        attention = self.text_inputs["attention_mask"].repeat(count, 1)
        outputs = self.model(input_ids=input_ids, attention_mask=attention, pixel_values=pixels)
        sides = torch.tensor([[max(image.shape[:2])] * 2 for image in images_bgr], device=self.device)
        results = self.processor.post_process_object_detection(outputs, threshold=threshold, target_sizes=sides)
        return [self._to_record(image, result) for image, result in zip(images_bgr, results)]

    @torch.no_grad()
    def predict_batch(self, images_bgr, threshold=0.08):
        pixels = torch.cat([self.fast_pixels(image) for image in images_bgr]).to(self.device).half()
        return self._run(pixels, images_bgr, threshold)

    @torch.no_grad()
    def predict(self, image_bgr, threshold=0.08, fast=True):
        if fast:
            pixels = self.fast_pixels(image_bgr).to(self.device).half()
        else:
            pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            pixels = self.processor(images=pil, return_tensors="pt")["pixel_values"].to(self.device).half()
        return self._run(pixels, [image_bgr], threshold)[0]

    def _to_record(self, image_bgr, result):
        height, width = image_bgr.shape[:2]
        detections = []
        for box, score, label in zip(result["boxes"].float().cpu().numpy(), result["scores"].float().cpu().numpy(), result["labels"].cpu().numpy()):
            x1, y1, x2, y2 = box
            x1, x2 = float(np.clip(x1, 0, width)), float(np.clip(x2, 0, width))
            y1, y2 = float(np.clip(y1, 0, height)), float(np.clip(y2, 0, height))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            detections.append({
                "class_name": self.prompt_class[int(label)],
                "prompt": self.prompts[int(label)],
                "confidence": float(score),
                "box": [x1, y1, x2, y2],
            })
        return {"width": int(width), "height": int(height), "detections": class_nms(detections)}


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def class_nms(detections, iou_threshold=0.5):
    kept = []
    for detection in sorted(detections, key=lambda item: -item["confidence"]):
        if any(k["class_name"] == detection["class_name"] and box_iou(k["box"], detection["box"]) >= iou_threshold for k in kept):
            continue
        kept.append(detection)
    return kept
