import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

AI_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = AI_ROOT.parent
RAW = AI_ROOT / "data" / "raw"
PROCESSED = AI_ROOT / "data" / "processed" / "dms_objects"
MODELS_DIR = AI_ROOT / "models"
REPORTS = AI_ROOT / "reports"
METRICS_DIR = REPORTS / "metrics"
FIGURES_DIR = REPORTS / "figures"
WEIGHTS_DIR = AI_ROOT / "data" / "processed" / "detector_weights"
SEED = 20260914

CLASSES = ["phone", "cigarette", "drink"]
CLASS_LABELS_VI = {"phone": "Điện thoại", "cigarette": "Thuốc lá", "drink": "Đồ uống (cốc/chai/lon)"}
CLASS_TO_SIGNAL = {"phone": "phone_usage", "cigarette": "smoking", "drink": "drinking"}
SIGNAL_REGION = {"phone": "any", "cigarette": "any", "drink": "any"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write_image(path, image, quality=95):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    suffix = Path(path).suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix in {".jpg", ".jpeg"} else []
    ok, buffer = cv2.imencode(suffix, image, params)
    if not ok:
        raise RuntimeError(f"Không ghi được ảnh: {path}")
    buffer.tofile(str(path))


def dhash(image, size=8):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def phash(image, size=32, keep=8):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:keep, :keep].flatten()
    median = np.median(dct[1:])
    bits = dct > median
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def near_duplicate_pairs(hashes, threshold):
    array = np.array([[(h >> (63 - i)) & 1 for i in range(64)] for h in hashes], dtype=np.uint8)
    packed = np.packbits(array, axis=1)
    pairs = []
    for start in range(len(hashes)):
        if start + 1 >= len(hashes):
            break
        xor = np.bitwise_xor(packed[start + 1:], packed[start])
        distances = np.unpackbits(xor, axis=1).sum(axis=1)
        for offset in np.where(distances <= threshold)[0]:
            pairs.append((start, start + 1 + int(offset), int(distances[offset])))
    return pairs


def group_split(group_keys, weights=None, ratios=(0.7, 0.15, 0.15), seed=SEED, stratify=None):
    groups = defaultdict(list)
    for index, key in enumerate(group_keys):
        groups[key].append(index)
    names = ["train", "val", "test"]
    assignment = {}
    strata = defaultdict(list)
    for key, members in groups.items():
        stratum = stratify[members[0]] if stratify is not None else "_"
        strata[stratum].append(key)
    rng = random.Random(seed)
    for stratum, keys in sorted(strata.items(), key=lambda item: str(item[0])):
        rng.shuffle(keys)
        keys.sort(key=lambda k: -len(groups[k]))
        total = sum(len(groups[k]) for k in keys)
        filled = {name: 0 for name in names}
        for key in keys:
            deficits = {name: ratios[i] * total - filled[name] for i, name in enumerate(names)}
            chosen = max(names, key=lambda name: deficits[name])
            assignment[key] = chosen
            filled[chosen] += len(groups[key])
    return [assignment[key] for key in group_keys]


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
