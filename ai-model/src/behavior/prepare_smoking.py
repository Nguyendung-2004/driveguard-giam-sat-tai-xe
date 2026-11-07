import hashlib
import random
import re
import shutil
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

from common import DEMO_DIR, PROCESSED_DIR, RAW_DIR, SEED, write_json

OUTPUT_DIR = PROCESSED_DIR / "smoking"
SOURCES = ["smoking_img_final", "smoker_img_new", "qode_smoker"]
CLASSES = ["no_smoking", "smoking"]
FOLDER_TO_CLASS = {"not_smoking": "no_smoking", "smoking": "smoking"}
TRAIN_SIZE = 256
EVAL_SIZE = 224
HASH_DISTANCE = 6
CROP_PHASH_DISTANCE = 8
CROP_PHASH_WITH_DHASH_DISTANCE = 12
CROP_DHASH_CONFIRM_DISTANCE = 8
CROP_PHASH_LOOSE_DISTANCE = 10
CROP_DHASH_LOOSE_DISTANCE = 12
CROP_NCC_LOOSE_THRESHOLD = 0.6
CROP_NCC_SIZE = 24
CROP_NCC_THRESHOLD = 0.88
SPLIT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
DEMO_PER_CLASS = 25
POPCOUNT = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)

_landmarker = None


def init_worker():
    global _landmarker
    import os

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["GLOG_minloglevel"] = "2"
    from dgcore.face_geometry import FaceLandmarker

    _landmarker = FaceLandmarker(static_image_mode=True)


def original_name(relative):
    name = relative.split("/")[-1]
    return name.split("__", 1)[1] if "__" in name else name


def subset_of(relative):
    match = re.match(r"^([A-Za-z_]+|\d)", original_name(relative))
    return match.group(1).rstrip("_").lower() if match else "khac"


def difference_hash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).flatten())


def perceptual_hash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    return np.packbits(low > np.median(low))


def ncc_vector(gray):
    small = cv2.resize(gray, (CROP_NCC_SIZE, CROP_NCC_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-6)


def crop_signature(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return perceptual_hash(gray), difference_hash(gray), ncc_vector(gray)


def process_image(relative):
    from dgcore.face_geometry import crop_regions

    raw = (RAW_DIR / relative).read_bytes()
    digest = hashlib.md5(raw).hexdigest()
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return {"path": relative, "status": "unreadable", "md5": digest}
    dhash = difference_hash(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    crops = crop_regions(frame, _landmarker.detect(frame), "face_wide")
    if not crops:
        return {"path": relative, "status": "no_face", "md5": digest, "dhash": dhash}
    rgb = cv2.cvtColor(crops[0], cv2.COLOR_BGR2RGB)
    eval_image = cv2.resize(rgb, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_AREA)
    crop_phash, crop_dhash, crop_ncc = crop_signature(eval_image)
    return {
        "path": relative,
        "status": "ok",
        "md5": digest,
        "dhash": dhash,
        "crop_phash": crop_phash,
        "crop_dhash": crop_dhash,
        "crop_ncc": crop_ncc,
        "train": cv2.resize(rgb, (TRAIN_SIZE, TRAIN_SIZE), interpolation=cv2.INTER_AREA),
        "eval": eval_image,
    }


def hamming_to(hashes, reference):
    return POPCOUNT[np.bitwise_xor(hashes, reference)].sum(axis=1)


def duplicate_links(records):
    original = np.stack([record["dhash"] for record in records]).astype(np.uint8)
    phashes = np.stack([record["crop_phash"] for record in records]).astype(np.uint8)
    dhashes = np.stack([record["crop_dhash"] for record in records]).astype(np.uint8)
    vectors = np.stack([record["crop_ncc"] for record in records]).astype(np.float32)
    counts = Counter()
    links = []
    for index in range(len(records) - 1):
        rest = slice(index + 1, None)
        original_close = hamming_to(original[rest], original[index]) <= HASH_DISTANCE
        crop_p = hamming_to(phashes[rest], phashes[index])
        crop_d = hamming_to(dhashes[rest], dhashes[index])
        ncc = vectors[rest] @ vectors[index]
        rules = {
            "original_dhash": original_close,
            "crop_phash": crop_p <= CROP_PHASH_DISTANCE,
            "crop_phash_dhash": (crop_p <= CROP_PHASH_WITH_DHASH_DISTANCE) & (crop_d <= CROP_DHASH_CONFIRM_DISTANCE),
            "crop_phash_dhash_loose": (crop_p <= CROP_PHASH_LOOSE_DISTANCE) & (crop_d <= CROP_DHASH_LOOSE_DISTANCE) & (ncc >= CROP_NCC_LOOSE_THRESHOLD),
            "crop_ncc": ncc >= CROP_NCC_THRESHOLD,
        }
        combined = np.zeros(len(crop_p), dtype=bool)
        for name, mask in rules.items():
            counts[name] += int(mask.sum())
            combined |= mask
        for offset in np.nonzero(combined)[0]:
            links.append((index, index + 1 + int(offset)))
    return links, dict(counts)


def group_near_duplicates(records):
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    by_md5 = defaultdict(list)
    for index, record in enumerate(records):
        by_md5[record["md5"]].append(index)
    for indices in by_md5.values():
        for other in indices[1:]:
            union(indices[0], other)
    links, rule_counts = duplicate_links(records)
    for a, b in links:
        union(a, b)
    groups = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)
    return list(groups.values()), rule_counts


def leak_audit(splits):
    train = splits["train"]
    train_phash = np.stack([record["crop_phash"] for record in train]).astype(np.uint8)
    train_vectors = np.stack([record["crop_ncc"] for record in train]).astype(np.float32)
    audit = {}
    for name in ("val", "test"):
        nearest_phash = []
        nearest_ncc = []
        for record in splits[name]:
            nearest_phash.append(int(hamming_to(train_phash, record["crop_phash"]).min()))
            nearest_ncc.append(float((train_vectors @ record["crop_ncc"]).max()))
        nearest_phash = np.asarray(nearest_phash)
        nearest_ncc = np.asarray(nearest_ncc)
        audit[name] = {
            "images": len(splits[name]),
            "nearest_train_crop_phash_le": {str(t): int((nearest_phash <= t).sum()) for t in (0, 4, 6, 8, 10, 12)},
            "nearest_train_crop_ncc24_ge": {str(t): int((nearest_ncc >= t).sum()) for t in (0.8, 0.85, 0.88, 0.9)},
        }
    return audit


def assign_splits(records, groups):
    rng = random.Random(SEED)
    by_label = defaultdict(list)
    conflicting_groups = []
    for group in groups:
        labels = {records[index]["class"] for index in group}
        if len(labels) > 1:
            conflicting_groups.append(group)
            continue
        by_label[labels.pop()].append(group)
    assignment = {}
    for label in CLASSES:
        label_groups = sorted(by_label[label], key=lambda group: min(records[i]["path"] for i in group))
        rng.shuffle(label_groups)
        total = sum(len(group) for group in label_groups)
        targets = {"test": SPLIT_RATIOS["test"] * total, "val": SPLIT_RATIOS["val"] * total}
        filled = {"test": 0, "val": 0}
        for group in label_groups:
            if filled["test"] < targets["test"]:
                split = "test"
            elif filled["val"] < targets["val"]:
                split = "val"
            else:
                split = "train"
            if split in filled:
                filled[split] += len(group)
            for index in group:
                assignment[index] = split
    return assignment, conflicting_groups


def save_split(name, records):
    records = sorted(records, key=lambda record: record["path"])
    key = "train" if name == "train" else "eval"
    np.save(OUTPUT_DIR / f"{name}_images.npy", np.stack([record[key] for record in records]).astype(np.uint8))
    np.save(OUTPUT_DIR / f"{name}_labels.npy", np.asarray([CLASSES.index(record["class"]) for record in records], dtype=np.int64))
    np.save(OUTPUT_DIR / f"{name}_sources.npy", np.asarray([record["source"] for record in records]))
    return [record["path"] for record in records]


def build_demo(test_records):
    target = DEMO_DIR / "smoking"
    if target.exists():
        shutil.rmtree(target)
    rng = random.Random(SEED)
    for class_name in CLASSES:
        candidates = sorted([record for record in test_records if record["class"] == class_name], key=lambda record: record["path"])
        chosen = rng.sample(candidates, min(DEMO_PER_CLASS, len(candidates)))
        folder = target / class_name
        folder.mkdir(parents=True, exist_ok=True)
        for record in chosen:
            source = RAW_DIR / record["path"]
            shutil.copy2(source, folder / f"{record['source']}__{original_name(record['path'])}")


def main():
    for leftover in OUTPUT_DIR.glob("*.npy"):
        if not leftover.name.startswith("ood_"):
            leftover.unlink()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    relatives = []
    for source in SOURCES:
        for path in sorted((RAW_DIR / source / "images").glob("*/*/*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} and path.parent.name in FOLDER_TO_CLASS:
                relatives.append(path.relative_to(RAW_DIR).as_posix())
    with Pool(6, initializer=init_worker) as pool:
        results = list(pool.imap(process_image, relatives, chunksize=8))
    for result in results:
        parts = result["path"].split("/")
        result["source"] = parts[0]
        result["class"] = FOLDER_TO_CLASS[parts[-2]]
        result["subset"] = f"{parts[0]}:{subset_of(result['path'])}"
    detection = {
        source: {label: dict(Counter(r["status"] for r in results if r["source"] == source and r["class"] == label)) for label in CLASSES}
        for source in SOURCES
    }
    valid = [r for r in results if r["status"] == "ok"]
    groups, rule_counts = group_near_duplicates(valid)
    assignment, conflicting_groups = assign_splits(valid, groups)
    conflicting_indices = {index for group in conflicting_groups for index in group}
    group_sizes = Counter(len(group) for group in groups)
    cross_source_groups = sum(1 for group in groups if len({valid[i]["source"] for i in group}) > 1)
    splits = {name: [valid[i] for i in range(len(valid)) if assignment.get(i) == name] for name in ("train", "val", "test")}
    audit = leak_audit(splits)
    paths = {name: save_split(name, records) for name, records in splits.items()}
    build_demo(splits["test"])
    subset_labels = defaultdict(Counter)
    for record in valid:
        subset_labels[record["subset"]][record["class"]] += 1
    meta = {
        "dataset": "ccclllwww/smoking_img_final + ccclllwww/smoker_img_new + QoDe-5G/qode-smoker-detection (HuggingFace)",
        "sources": SOURCES,
        "classes": CLASSES,
        "total_images": len(results),
        "face_detection_by_source": detection,
        "removed_no_face": sum(1 for r in results if r["status"] == "no_face"),
        "removed_unreadable": sum(1 for r in results if r["status"] == "unreadable"),
        "face_detected": len(valid),
        "duplicate_rules": {
            "md5": "trùng tuyệt đối",
            "original_dhash_hamming_le": HASH_DISTANCE,
            "crop_phash_hamming_le": CROP_PHASH_DISTANCE,
            "crop_phash_hamming_le_with_crop_dhash": [
                [CROP_PHASH_WITH_DHASH_DISTANCE, CROP_DHASH_CONFIRM_DISTANCE],
                [CROP_PHASH_LOOSE_DISTANCE, CROP_DHASH_LOOSE_DISTANCE],
            ],
            "crop_phash_dhash_loose_requires_ncc_ge": CROP_NCC_LOOSE_THRESHOLD,
            "crop_ncc_gray_size": CROP_NCC_SIZE,
            "crop_ncc_ge": CROP_NCC_THRESHOLD,
            "pairs_matched_by_rule": rule_counts,
        },
        "leak_audit": audit,
        "near_duplicate_groups": len(groups),
        "groups_with_more_than_one_image": sum(count for size, count in group_sizes.items() if size > 1),
        "images_in_duplicate_groups": sum(size * count for size, count in group_sizes.items() if size > 1),
        "groups_spanning_multiple_sources": cross_source_groups,
        "removed_conflicting_label_groups": len(conflicting_groups),
        "removed_conflicting_label_images": len(conflicting_indices),
        "kept": sum(len(records) for records in splits.values()),
        "split_method": (
            "Gộp 3 nguồn ảnh cùng miền (ảnh người hút / không hút thuốc trên web); bỏ ảnh không phát hiện khuôn mặt bằng FaceMesh; "
            f"gom nhóm ảnh trùng (MD5) và gần trùng trên toàn bộ các nguồn bằng union-find, nối hai ảnh khi thỏa một trong các điều kiện: "
            f"dHash 64 bit ảnh gốc Hamming <= {HASH_DISTANCE}; pHash DCT 64 bit trên vùng cắt face_wide 224x224 (đúng đầu vào mô hình) Hamming <= {CROP_PHASH_DISTANCE}; "
            f"pHash vùng cắt <= {CROP_PHASH_WITH_DHASH_DISTANCE} kèm dHash vùng cắt <= {CROP_DHASH_CONFIRM_DISTANCE}; "
            f"pHash vùng cắt <= {CROP_PHASH_LOOSE_DISTANCE} kèm dHash vùng cắt <= {CROP_DHASH_LOOSE_DISTANCE} và tương quan chuẩn hóa >= {CROP_NCC_LOOSE_THRESHOLD}; "
            f"tương quan chuẩn hóa ảnh xám vùng cắt {CROP_NCC_SIZE}x{CROP_NCC_SIZE} >= {CROP_NCC_THRESHOLD}; "
            "bỏ các nhóm trùng có nhãn mâu thuẫn; chia theo nhóm (ảnh trùng luôn nằm cùng một tập), phân tầng theo nhãn, "
            f"tỷ lệ 70/15/15, seed {SEED}. Dữ liệu không có định danh người nên không chia theo người được"
        ),
        "counts": {name: len(records) for name, records in splits.items()},
        "class_counts": {name: dict(sorted(Counter(r["class"] for r in records).items())) for name, records in splits.items()},
        "source_counts": {name: {s: dict(sorted(Counter(r["class"] for r in records if r["source"] == s).items())) for s in SOURCES} for name, records in splits.items()},
        "subset_label_counts": {subset: dict(counter) for subset, counter in sorted(subset_labels.items())},
        "paths": paths,
        "demo_per_class": DEMO_PER_CLASS,
    }
    write_json(OUTPUT_DIR / "split_meta.json", meta)
    print({key: meta[key] for key in meta if key != "paths"})


if __name__ == "__main__":
    main()
