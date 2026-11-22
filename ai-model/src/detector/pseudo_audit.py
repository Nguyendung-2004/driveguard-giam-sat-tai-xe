import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import CLASSES, PROCESSED, RAW, SEED, read_image
from prepare_dataset import THRESHOLDS, build_anyway, build_bigamma, build_kien, build_smoking_web, build_vibrant
from collections import Counter

AUDIT_DIR = PROCESSED / "audit"
COLORS = {"phone": (40, 40, 230), "cigarette": (40, 200, 40), "drink": (230, 140, 20)}


def draw_item(item, tile=320):
    image = read_image(RAW / item["path"])
    for class_id, box, origin in item["boxes"]:
        name = CLASSES[class_id]
        x1, y1, x2, y2 = [int(v) for v in box]
        thickness = max(2, int(max(image.shape[:2]) / 250))
        color = COLORS[name]
        if origin == "human":
            color = (200, 200, 200)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    height, width = image.shape[:2]
    scale = tile / max(height, width)
    image = cv2.resize(image, (int(width * scale), int(height * scale)))
    canvas = np.full((tile, tile, 3), 30, dtype=np.uint8)
    canvas[:image.shape[0], :image.shape[1]] = image
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--columns", type=int, default=6)
    args = parser.parse_args()
    builders = {
        "kien": lambda s: build_kien(s)[0],
        "anyway": lambda s: build_anyway(s)[0],
        "vibrant": lambda s: build_vibrant(s)[0],
        "smoking_web": lambda s: build_smoking_web(s)[0],
        "bigamma": build_bigamma,
    }
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for source in args.sources:
        stats = Counter()
        items = [item for item in builders[source](stats) if any(origin == "pseudo" for _, _, origin in item["boxes"])]
        rng = random.Random(SEED)
        rng.shuffle(items)
        chosen = items[:args.count]
        tiles = []
        for index, item in enumerate(chosen):
            tile = draw_item(item)
            cv2.putText(tile, str(index), (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(tile)
        while len(tiles) % args.columns:
            tiles.append(np.full_like(tiles[0], 30))
        grid = np.vstack([np.hstack(tiles[i:i + args.columns]) for i in range(0, len(tiles), args.columns)])
        output = AUDIT_DIR / f"audit_{source}.jpg"
        cv2.imwrite(str(output), grid)
        boxes = Counter(CLASSES[c] for item in chosen for c, _, o in item["boxes"] if o == "pseudo")
        print(f"{source}: {len(items)} ảnh có nhãn giả, mẫu {len(chosen)} ảnh, box giả trong mẫu {dict(boxes)}, thống kê {dict(stats)} → {output}", flush=True)
        for index, item in enumerate(chosen):
            print(f"  {index}: {Path(item['path']).name} " + ", ".join(f"{CLASSES[c]}" for c, _, o in item["boxes"] if o == "pseudo"))


if __name__ == "__main__":
    sys.exit(main())
