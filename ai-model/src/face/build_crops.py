import argparse
import json
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from common import manifest_path, read_json, task_dir, write_json
from paths import AI_MODEL_DIR, EYE_RAW_DIR, SEED, TASKS, YAWN_RAW_DIR

EYE_LABELS = {"closed_eyes": "closed", "open_eyes": "open"}
YAWN_LABELS = {"notyawning": "no_yawn", "yawning": "yawn"}
TASK_REGIONS = {"eye_state": ["eye"], "yawn": ["mouth", "face"]}

_landmarker = None


def perceptual_hash(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def init_worker():
    global _landmarker
    import paths
    from dgcore.face_geometry import FaceLandmarker

    paths.ensure_dirs()

    cv2.setNumThreads(1)
    _landmarker = FaceLandmarker(static_image_mode=True)


def process_record(job):
    from dgcore.face_geometry import crop_regions, extract_features

    record, regions, crops_root = job
    image = cv2.imread(str(AI_MODEL_DIR / record["raw_path"]), cv2.IMREAD_COLOR)
    result = dict(record)
    if image is None:
        result.update({"face_detected": 0, "read_error": 1})
        return result
    result["read_error"] = 0
    result["image_width"] = int(image.shape[1])
    result["image_height"] = int(image.shape[0])
    result["phash"] = perceptual_hash(image)
    observation = _landmarker.detect(image)
    if observation is None:
        result["face_detected"] = 0
        return result
    result["face_detected"] = 1
    for key, value in extract_features(observation).items():
        result[key] = round(float(value), 6)
    for region in regions:
        crops = crop_regions(image, observation, region)
        names = ["left", "right"] if region == "eye" else [None]
        for crop, name in zip(crops, names):
            column = f"crop_{region}" if name is None else f"crop_{region}_{name}"
            suffix = region if name is None else f"{region}_{name}"
            target = crops_root / region / record["label"] / f"{record['uid']}_{suffix}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(str(target), gray)
            result[column] = str(target.relative_to(AI_MODEL_DIR)).replace("\\", "/")
            result[f"{column}_size"] = int(crop.shape[0])
    return result


def eye_records():
    records = read_json(EYE_RAW_DIR / "records.json")
    rows = []
    for record in records:
        label = EYE_LABELS[record["label"]]
        rows.append({
            "uid": f"coe_{record['image_id']}",
            "label": label,
            "label_index": TASKS["eye_state"]["classes"].index(label),
            "raw_path": str((EYE_RAW_DIR / record["path"]).relative_to(AI_MODEL_DIR)).replace("\\", "/"),
            "source_group": f"shard_{record['shard']:04d}",
        })
    return rows


def yawn_records():
    rows = []
    for folder, label in YAWN_LABELS.items():
        for path in sorted((YAWN_RAW_DIR / "images" / folder).glob("*.png")):
            rows.append({
                "uid": f"yp_{path.stem}",
                "label": label,
                "label_index": TASKS["yawn"]["classes"].index(label),
                "raw_path": str(path.relative_to(AI_MODEL_DIR)).replace("\\", "/"),
                "source_group": f"img_{path.stem}",
            })
    return rows


def hamming_pairs(hashes, threshold, chunk=512):
    values = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    as_bytes = values.view(np.uint8).reshape(-1, 8)
    lookup = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    pairs = []
    for start in range(0, len(values), chunk):
        block = as_bytes[start:start + chunk]
        xor = np.bitwise_xor(block[:, None, :], as_bytes[None, :, :])
        distance = lookup[xor].sum(axis=2, dtype=np.uint16)
        rows, cols = np.nonzero(distance <= threshold)
        rows = rows + start
        keep = rows < cols
        pairs.extend(zip(rows[keep].tolist(), cols[keep].tolist()))
    return pairs


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def leakage_audit(detected, threshold):
    values = np.array([int(h, 16) for h in detected["phash"]], dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    lookup = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    train_bytes = values[(detected["split"] == "train").to_numpy()]
    audit = {}
    for split in ("val", "test"):
        subset = values[(detected["split"] == split).to_numpy()]
        minimum = np.full(len(subset), 64, dtype=np.int32)
        for start in range(0, len(subset), 256):
            block = subset[start:start + 256]
            distance = lookup[np.bitwise_xor(block[:, None, :], train_bytes[None, :, :])].sum(axis=2, dtype=np.uint16)
            minimum[start:start + 256] = distance.min(axis=1)
        audit[split] = {
            f"images_with_train_hamming_le_{threshold}": int((minimum <= threshold).sum()),
            "images_with_train_hamming_le_12": int((minimum <= 12).sum()),
            "min_hamming_to_train_median": float(np.median(minimum)),
        }
    return audit


def assign_splits(frame, threshold, use_source_groups, ratios=(0.70, 0.15, 0.15)):
    detected = frame[frame["face_detected"] == 1].reset_index()
    finder = UnionFind(len(detected))
    if use_source_groups:
        first_by_group = {}
        for position, group in enumerate(detected["source_group"]):
            if group in first_by_group:
                finder.union(first_by_group[group], position)
            else:
                first_by_group[group] = position
    pairs = hamming_pairs(detected["phash"].tolist(), threshold)
    cross_label_pairs = 0
    for left, right in pairs:
        if detected.at[left, "label"] != detected.at[right, "label"]:
            cross_label_pairs += 1
        finder.union(left, right)
    roots = np.array([finder.find(i) for i in range(len(detected))])
    detected["split_group"] = [f"g{root}" for root in roots]
    group_table = detected.groupby("split_group").agg(size=("uid", "size"), label=("label", lambda s: s.value_counts().index[0])).reset_index()
    rng = np.random.default_rng(SEED)
    split_names = ("train", "val", "test")
    split_of_group = {}
    for label, part in group_table.groupby("label"):
        part = part.iloc[rng.permutation(len(part))].sort_values("size", ascending=False, kind="stable")
        total = part["size"].sum()
        targets = np.array(ratios) * total
        current = np.zeros(3)
        for _, row in part.iterrows():
            deficit = (targets - current) / targets
            choice = int(np.argmax(deficit))
            split_of_group[row["split_group"]] = split_names[choice]
            current[choice] += row["size"]
    detected["split"] = detected["split_group"].map(split_of_group)
    frame["split"] = ""
    frame["split_group"] = ""
    frame.loc[detected["index"], "split"] = detected["split"].values
    frame.loc[detected["index"], "split_group"] = detected["split_group"].values
    sizes = group_table["size"].to_numpy()
    stats = {
        "source_groups_used": bool(use_source_groups),
        "phash_hamming_threshold": threshold,
        "leakage_audit": leakage_audit(detected, threshold),
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_cross_label_pairs": cross_label_pairs,
        "groups": int(len(group_table)),
        "largest_group": int(sizes.max()),
        "groups_larger_than_one": int((sizes > 1).sum()),
    }
    return frame, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--phash-threshold", type=int, default=10)
    parser.add_argument("--no-source-groups", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resplit-only", action="store_true")
    args = parser.parse_args()
    out_dir = task_dir(args.task)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = out_dir / "detections.csv"
    if not args.resplit_only:
        records = eye_records() if args.task == "eye_state" else yawn_records()
        if args.limit:
            records = records[:: max(1, len(records) // args.limit)][: args.limit]
        crops_root = out_dir / "crops"
        jobs = [(record, TASK_REGIONS[args.task], crops_root) for record in records]
        started = time.time()
        results = []
        with Pool(args.workers, initializer=init_worker) as pool:
            for index, result in enumerate(pool.imap(process_record, jobs, chunksize=16), 1):
                results.append(result)
                if index % 1000 == 0:
                    print(f"{index}/{len(jobs)} {time.time() - started:.0f}s", flush=True)
        pd.DataFrame(results).to_csv(raw_manifest, index=False)
        print(f"Đã xử lý {len(results)} ảnh trong {time.time() - started:.0f}s", flush=True)
    frame = pd.read_csv(raw_manifest)
    frame, stats = assign_splits(frame, args.phash_threshold, not args.no_source_groups)
    frame.to_csv(manifest_path(args.task), index=False)
    summary = {
        "task": args.task,
        "images_total": int(len(frame)),
        "read_errors": int(frame["read_error"].fillna(0).sum()),
        "no_face_dropped": int((frame["face_detected"] == 0).sum()),
        "no_face_by_label": {k: int(v) for k, v in frame[frame["face_detected"] == 0]["label"].value_counts().items()},
        "images_used": int((frame["face_detected"] == 1).sum()),
        "split_counts": {
            split: {k: int(v) for k, v in frame[frame["split"] == split]["label"].value_counts().items()}
            for split in ("train", "val", "test")
        },
        "grouping": stats,
    }
    write_json(out_dir / "split_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
