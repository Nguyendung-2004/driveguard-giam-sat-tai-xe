import cv2
import numpy as np


def letterbox(image_bgr, input_size, color):
    target_w, target_h = int(input_size[0]), int(input_size[1])
    height, width = image_bgr.shape[:2]
    scale = min(target_w / width, target_h / height)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    if color == "rgb":
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return canvas, scale, pad_x, pad_y


def prepare_detection_input(frame_bgr, spec):
    canvas, scale, pad_x, pad_y = letterbox(frame_bgr, spec["input_size"], spec.get("color", "rgb"))
    array = canvas.astype(np.float32).transpose(2, 0, 1) / 255.0
    mean = np.asarray(spec.get("mean", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(-1, 1, 1)
    std = np.asarray(spec.get("std", [1.0, 1.0, 1.0]), dtype=np.float32).reshape(-1, 1, 1)
    array = (array - mean) / std
    return array[None].astype(np.float32), (scale, pad_x, pad_y)


def _iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def nms(boxes, scores, iou_threshold):
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        current = order[0]
        keep.append(int(current))
        if order.size == 1:
            break
        overlaps = _iou(boxes[current], boxes[order[1:]])
        order = order[1:][overlaps < iou_threshold]
    return keep


def decode_yolov8(output, spec, letterbox_info, frame_shape):
    predictions = np.asarray(output)
    if predictions.ndim == 3:
        predictions = predictions[0]
    num_classes = len(spec["classes"])
    if predictions.shape[0] == 4 + num_classes and predictions.shape[1] != 4 + num_classes:
        predictions = predictions.T
    boxes_cxcywh = predictions[:, :4]
    class_scores = predictions[:, 4:4 + num_classes]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores[np.arange(len(class_ids)), class_ids]
    mask = confidences >= float(spec.get("conf_threshold", 0.25))
    if not mask.any():
        return []
    boxes_cxcywh = boxes_cxcywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]
    scale, pad_x, pad_y = letterbox_info
    boxes = np.empty_like(boxes_cxcywh)
    boxes[:, 0] = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2 - pad_x) / scale
    boxes[:, 1] = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2 - pad_y) / scale
    boxes[:, 2] = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2 - pad_x) / scale
    boxes[:, 3] = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2 - pad_y) / scale
    height, width = frame_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    detections = []
    iou_threshold = float(spec.get("iou_threshold", 0.45))
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        for keep_index in nms(boxes[indices], confidences[indices], iou_threshold):
            index = indices[keep_index]
            detections.append({
                "class_name": spec["classes"][int(class_id)],
                "confidence": float(confidences[index]),
                "box": [float(value) for value in boxes[index]],
            })
    detections.sort(key=lambda item: -item["confidence"])
    return detections


SIGNAL_REGIONS = ("any", "face", "face_wide", "driver_zone")
NEAR_FACE_REGION = "face_wide"
NEAR_FACE_SUFFIX = "_near_face"
DRIVER_ZONE_HALF_WIDTH = 2.0
DRIVER_ZONE_ABOVE = 0.75
DRIVER_ZONE_BELOW = 3.5


def near_face_signal(signal):
    return f"{signal}{NEAR_FACE_SUFFIX}"


def signal_region_boxes(points, region):
    from dgcore.face_geometry import face_box, region_boxes

    if region == "driver_zone":
        center_x, center_y, size = face_box(points, 1.0)
        return [(center_x - DRIVER_ZONE_HALF_WIDTH * size, center_y - DRIVER_ZONE_ABOVE * size, center_x + DRIVER_ZONE_HALF_WIDTH * size, center_y + DRIVER_ZONE_BELOW * size)]
    return region_boxes(points, region)


def _inside_region(box, region_box):
    center_x = (box[0] + box[2]) / 2.0
    center_y = (box[1] + box[3]) / 2.0
    if len(region_box) == 4:
        x1, y1, x2, y2 = region_box
        return x1 <= center_x <= x2 and y1 <= center_y <= y2
    region_cx, region_cy, region_size = region_box
    half = region_size / 2.0
    return abs(center_x - region_cx) <= half and abs(center_y - region_cy) <= half


def box_in_regions(box, region_boxes_list):
    return any(_inside_region(box, region_box) for region_box in region_boxes_list)


def box_face_ratio(box, points):
    from dgcore.face_geometry import face_box

    _, _, size = face_box(points, 1.0)
    return max(box[2] - box[0], box[3] - box[1]) / max(size, 1e-6)


def detection_size_ok(detection, spec, observation=None):
    limit = spec.get("max_box_face_ratio", {}).get(detection["class_name"])
    if not limit or observation is None:
        return True
    return box_face_ratio(detection["box"], observation.points) <= float(limit)


def detection_signal_probabilities(detections, spec, observation=None):
    result = {}
    regions = spec.get("signal_region", {})
    without_face = spec.get("signal_region_without_face", {})
    cache = {}
    for detection in detections:
        signal = spec.get("class_to_signal", {}).get(detection["class_name"])
        if not signal:
            continue
        if not detection_size_ok(detection, spec, observation):
            continue
        region = regions.get(detection["class_name"], "any")
        if region != "any":
            if observation is None:
                if without_face.get(detection["class_name"], "skip") != "any":
                    continue
            else:
                if region not in cache:
                    cache[region] = signal_region_boxes(observation.points, region)
                if not box_in_regions(detection["box"], cache[region]):
                    continue
        result[signal] = max(result.get(signal, 0.0), detection["confidence"])
    return result


def detection_near_face_probabilities(detections, spec, observation=None):
    result = {near_face_signal(signal): 0.0 for signal in set(spec.get("class_to_signal", {}).values())}
    if observation is None:
        return result
    region = signal_region_boxes(observation.points, NEAR_FACE_REGION)
    for detection in detections:
        signal = spec.get("class_to_signal", {}).get(detection["class_name"])
        if not signal or not detection_size_ok(detection, spec, observation) or not box_in_regions(detection["box"], region):
            continue
        key = near_face_signal(signal)
        result[key] = max(result[key], detection["confidence"])
    return result
