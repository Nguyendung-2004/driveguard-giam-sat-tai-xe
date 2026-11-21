import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

PALETTE = [(40, 40, 230), (40, 200, 40), (230, 120, 20), (20, 200, 220), (200, 40, 200), (120, 120, 120), (0, 140, 255), (255, 255, 0)]


def read_yolo_labels(label_path):
    boxes = []
    if not Path(label_path).exists():
        return boxes
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        values = [float(v) for v in parts[1:]]
        if len(values) > 4:
            xs = values[0::2]
            ys = values[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            values = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        boxes.append((int(parts[0]), *values[:4]))
    return boxes


def draw_boxes(image, boxes, names, scores=None):
    height, width = image.shape[:2]
    thickness = max(2, int(round(max(height, width) / 300)))
    for index, (class_id, cx, cy, bw, bh) in enumerate(boxes):
        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)
        color = PALETTE[class_id % len(PALETTE)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = names[class_id] if class_id < len(names) else str(class_id)
        if scores is not None:
            label = f"{label} {scores[index]:.2f}"
        cv2.putText(image, label, (x1 + 2, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, thickness / 3), color, thickness)
    return image


def make_grid(items, names, tile=320, columns=4):
    tiles = []
    for image_path, boxes, scores in items:
        image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = draw_boxes(image, boxes, names, scores)
        height, width = image.shape[:2]
        scale = tile / max(height, width)
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
        canvas = np.full((tile, tile, 3), 30, dtype=np.uint8)
        canvas[:image.shape[0], :image.shape[1]] = image
        cv2.putText(canvas, Path(image_path).name[:40], (4, tile - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(canvas)
    while len(tiles) % columns:
        tiles.append(np.full((tile, tile, 3), 30, dtype=np.uint8))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows) if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images")
    parser.add_argument("labels")
    parser.add_argument("output")
    parser.add_argument("--names", default="")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    names = [n for n in args.names.split(",") if n]
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(args.seed).shuffle(images)
    items = []
    for image_path in images[:args.count]:
        items.append((image_path, read_yolo_labels(Path(args.labels) / f"{image_path.stem}.txt"), None))
    grid = make_grid(items, names)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), grid)
    print(args.output)


if __name__ == "__main__":
    sys.exit(main())
