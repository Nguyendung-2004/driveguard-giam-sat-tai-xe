import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import PROCESSED, RAW, read_image

THUMB_FILE = PROCESSED / "thumbs32.npy"
THUMB_INDEX = PROCESSED / "thumbs32_index.txt"
SIZE = 32


def thumbnail(path):
    image = read_image(RAW / path)
    if image is None:
        return np.zeros((SIZE, SIZE), dtype=np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean()
    norm = np.linalg.norm(small)
    return small / norm if norm > 0 else small


def load_thumbnails():
    if not THUMB_FILE.exists():
        return {}
    paths = THUMB_INDEX.read_text(encoding="utf-8").splitlines()
    array = np.load(THUMB_FILE)
    return {path: array[i] for i, path in enumerate(paths)}


def compute_thumbnails(paths):
    existing = load_thumbnails()
    missing = [p for p in paths if p not in existing]
    print(f"Tính ảnh thu nhỏ cho {len(missing)} ảnh (đã có {len(existing)})", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (path, thumb) in enumerate(zip(missing, pool.map(thumbnail, missing))):
            existing[path] = thumb
            if (index + 1) % 4000 == 0:
                print(f"  {index + 1}/{len(missing)}", flush=True)
    ordered = sorted(existing)
    np.save(THUMB_FILE, np.stack([existing[p] for p in ordered]).astype(np.float32))
    THUMB_INDEX.write_text("\n".join(ordered), encoding="utf-8")
    return existing


def main():
    with open(PROCESSED / "hashes.csv", encoding="utf-8") as handle:
        paths = [row["path"] for row in csv.DictReader(handle)]
    compute_thumbnails(paths)
    print("Hoàn tất ảnh thu nhỏ", flush=True)


if __name__ == "__main__":
    sys.exit(main())
