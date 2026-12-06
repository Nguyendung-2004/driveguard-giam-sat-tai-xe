import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import numpy as np
import onnxruntime as ort

from common import MODELS_DIR, read_image
from dgcore.detection import decode_yolov8, detection_signal_probabilities, prepare_detection_input
from dgcore.preprocess import load_model_specs

OLD_VIDEOS = ["pexels_13802607", "pexels_3048162", "pexels_34279540", "pexels_4436481", "pexels_4975733", "pexels_8630309", "pexels_9531462", "pexels_9531463", "pexels_9531464"]
COLORS = {"phone": (40, 40, 230), "cigarette": (40, 200, 40), "drink": (230, 140, 20)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frames_dir")
    parser.add_argument("output_image")
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--conf", type=float, default=None)
    args = parser.parse_args()
    specs = load_model_specs(args.models_dir, tasks=("classification", "detection"))
    spec = specs["dms_objects"]
    if args.conf is not None:
        spec = dict(spec, conf_threshold=args.conf)
    session = ort.InferenceSession(str(Path(args.models_dir) / spec["onnx_fp32"]), providers=["CPUExecutionProvider"])
    from dgcore.face_geometry import FaceLandmarker

    landmarker = FaceLandmarker(static_image_mode=True)
    tiles = []
    report = []
    for name in OLD_VIDEOS:
        path = Path(args.frames_dir) / f"{name}_mid.jpg"
        frame = read_image(path)
        if frame is None:
            continue
        tensor, info = prepare_detection_input(frame, spec)
        output = session.run([spec["output_name"]], {spec["input_name"]: tensor})[0]
        detections = decode_yolov8(output, spec, info, frame.shape)
        observation = landmarker.detect(frame)
        signals = detection_signal_probabilities(detections, spec, observation)
        canvas = frame.copy()
        thickness = max(2, int(max(frame.shape[:2]) / 300))
        for detection in detections:
            x1, y1, x2, y2 = [int(v) for v in detection["box"]]
            color = COLORS.get(detection["class_name"], (200, 200, 200))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(canvas, f"{detection['class_name']} {detection['confidence']:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, thickness / 3, color, thickness)
        height, width = canvas.shape[:2]
        scale = 480 / max(height, width)
        canvas = cv2.resize(canvas, (int(width * scale), int(height * scale)))
        tile = np.full((480, 480, 3), 30, dtype=np.uint8)
        tile[:canvas.shape[0], :canvas.shape[1]] = canvas
        cv2.putText(tile, name, (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(tile)
        report.append({
            "video": name,
            "face_found": observation is not None,
            "detections": [{"class": d["class_name"], "confidence": round(d["confidence"], 3), "box": [round(v) for v in d["box"]]} for d in detections],
            "signals_after_region": {k: round(v, 3) for k, v in signals.items()},
        })
    while len(tiles) % 3:
        tiles.append(np.full((480, 480, 3), 30, dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(args.output_image, grid)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
