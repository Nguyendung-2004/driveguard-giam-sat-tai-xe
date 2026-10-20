import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

EDGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EDGE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import requests

from dgcore.face_geometry import FaceLandmarker, extract_features

ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset=c3rl/yawning-people&config=default&split=train&offset={offset}&length={length}"
SAMPLES_DIR = EDGE_ROOT / "data" / "samples"
IMAGES_DIR = SAMPLES_DIR / "images"
FPS = 15
WIDTH = 640
HEIGHT = 480


def download_rows(offset, length):
    response = requests.get(ROWS_URL.format(offset=offset, length=length), timeout=30)
    response.raise_for_status()
    return response.json()["rows"]


def download_images():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for offset in (0, 6000):
        for row in download_rows(offset, 12):
            index = row["row_idx"]
            label = row["row"]["label"]
            path = IMAGES_DIR / f"row_{index:05d}_label{label}.jpg"
            if not path.exists():
                image_response = requests.get(row["row"]["image"]["src"], timeout=30)
                image_response.raise_for_status()
                path.write_bytes(image_response.content)
            records.append({"path": path, "label": label, "row_idx": index})
    return records


def analyze_images(records):
    analyzed = []
    with FaceLandmarker(static_image_mode=True) as landmarker:
        for record in records:
            image = cv2.imread(str(record["path"]))
            if image is None:
                continue
            observation = landmarker.detect(image)
            if observation is None:
                print(f"{record['path'].name}: không thấy khuôn mặt")
                continue
            features = extract_features(observation)
            record = dict(record, **features)
            analyzed.append(record)
            print(f"{record['path'].name}: nhãn={record['label']} EAR={features['ear']:.3f} MAR={features['mar']:.3f} yaw={features['yaw']:.1f} pitch={features['pitch']:.1f}")
    return analyzed


def place_on_canvas(image, offset_x=0, offset_y=0):
    canvas = np.full((HEIGHT, WIDTH, 3), 96, dtype=np.uint8)
    side = HEIGHT - 20
    resized = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    x = (WIDTH - side) // 2 + offset_x
    y = 10 + offset_y
    canvas[y:y + side, x:x + side] = resized
    return canvas


def empty_cabin(frame_index):
    canvas = np.full((HEIGHT, WIDTH, 3), 70, dtype=np.uint8)
    cv2.rectangle(canvas, (60, 300), (580, 470), (52, 52, 52), -1)
    shade = 60 + (frame_index % 30)
    cv2.rectangle(canvas, (200, 40), (440, 200), (shade, shade, shade), -1)
    return canvas


def main():
    records = analyze_images(download_images())
    normal_candidates = sorted([r for r in records if r["mar"] < 0.1 and r["ear"] >= 0.26], key=lambda r: abs(r["yaw"]) + abs(r["pitch"]))
    if not normal_candidates:
        raise SystemExit("Không đủ ảnh phù hợp để tạo video mẫu")
    base = normal_candidates[0]

    def pose_distance(record):
        return abs(record["yaw"] - base["yaw"]) + abs(record["pitch"] - base["pitch"])

    yawn_candidates = sorted([r for r in records if r["mar"] >= 0.6 and r["ear"] >= 0.26 and pose_distance(r) < 20], key=pose_distance)
    closed_candidates = sorted([r for r in records if r["ear"] < 0.17 and r["mar"] < 0.3 and pose_distance(r) < 20], key=lambda r: r["ear"])
    if not yawn_candidates:
        raise SystemExit("Không đủ ảnh phù hợp để tạo video mẫu")
    normal = cv2.imread(str(normal_candidates[0]["path"]))
    yawn = cv2.imread(str(yawn_candidates[0]["path"]))
    closed = cv2.imread(str(closed_candidates[0]["path"])) if closed_candidates else None
    print(f"Ảnh bình thường: {normal_candidates[0]['path'].name}")
    print(f"Ảnh ngáp: {yawn_candidates[0]['path'].name}")
    print(f"Ảnh nhắm mắt: {closed_candidates[0]['path'].name if closed_candidates else 'không có'}")

    timeline = [
        (4.0, "normal"),
        (1.6, "yawn"),
        (1.0, "normal"),
        (1.6, "yawn"),
        (1.0, "normal"),
        (3.4, "closed" if closed is not None else "normal"),
        (0.8, "normal"),
        (5.6, "empty"),
        (1.0, "normal"),
    ]
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    output = SAMPLES_DIR / "sample_drive.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    rng = np.random.default_rng(7)
    frame_index = 0
    segments = []
    for seconds, kind in timeline:
        count = int(round(seconds * FPS))
        segments.append({"kind": kind, "start_frame": frame_index, "frames": count, "start_seconds": frame_index / FPS})
        for _ in range(count):
            if kind == "empty":
                frame = empty_cabin(frame_index)
            else:
                source = {"normal": normal, "yawn": yawn, "closed": closed}[kind]
                jitter_x = int(rng.integers(-2, 3))
                jitter_y = int(rng.integers(-2, 3))
                frame = place_on_canvas(source, jitter_x, jitter_y + 2)
            noise = rng.normal(0, 3, frame.shape)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            writer.write(frame)
            frame_index += 1
    writer.release()
    manifest = {"video": output.name, "fps": FPS, "frames": frame_index, "segments": segments}
    (SAMPLES_DIR / "sample_drive.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã tạo {output} ({frame_index} khung, {FPS} khung/giây)")


if __name__ == "__main__":
    main()
