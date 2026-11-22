import argparse
import csv
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from common import (CLASSES, PROCESSED, RAW, SEED, UnionFind, dhash, group_split, hamming, load_json,
                    near_duplicate_pairs, phash, read_image, save_json, write_image)
from pseudo_run_io import load_pseudo
from viz import read_yolo_labels

DATASET = PROCESSED / "dataset"
HASH_CACHE = PROCESSED / "hashes.csv"
MAX_SIDE = 1280

THRESHOLDS = {
    "phone_in_region": 0.25,
    "drink_in_region": 0.25,
    "phone_vibrant": 0.4,
    "cigarette_web": 0.45,
    "extra_object": 0.5,
    "negative_drop": 0.3,
    "region_expand": 1.2,
    "bigamma_keep": 0.4,
    "ambiguous_low": 0.2,
}

CLASS_ID = {name: index for index, name in enumerate(CLASSES)}
NCC_THRESHOLD = 0.90
EXACT_PHASH = 8
EXACT_DHASH = 12


def rel(path):
    return str(Path(path).relative_to(RAW)).replace("\\", "/")


def strip_roboflow(name):
    name = re.sub(r"\.(jpg|jpeg|png|bmp|webp)$", "", name, flags=re.IGNORECASE)
    base = re.split(r"\.rf\.", name)[0]
    base = re.sub(r"_(jpg|jpeg|png)$", "", base)
    return base


GENERIC_PREFIXES = {"img", "image", "images", "im", "frame", "en", "smoke", "smoking", "danger", "eating", "drinking", "p", "pic", "photo", "screenshot", "maksssksksss", "istockphoto", "close", "open", "train", "test", "valid"}


def video_key(base):
    if re.search(r"_(mp4|mov|avi)-\d+$", base, flags=re.IGNORECASE):
        return re.sub(r"_(mp4|mov|avi)-\d+$", "", base, flags=re.IGNORECASE)
    match = re.match(r"^(.*?)[-_](\d{1,4})$", base)
    if not match:
        return base
    prefix = match.group(1)
    last_token = re.split(r"[-_]", prefix)[-1].lower()
    if last_token in GENERIC_PREFIXES or len(re.sub(r"[^A-Za-z]", "", prefix)) < 4:
        return base
    return prefix


def yolo_to_xyxy(box, width, height):
    _, cx, cy, bw, bh = box
    return [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height]


def center_in_expanded(box, region, expand):
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    rcx = (region[0] + region[2]) / 2
    rcy = (region[1] + region[3]) / 2
    half_w = (region[2] - region[0]) / 2 * expand
    half_h = (region[3] - region[1]) / 2 * expand
    return abs(cx - rcx) <= half_w and abs(cy - rcy) <= half_h


def pseudo_in_regions(detections, class_name, regions, threshold, expand):
    chosen = []
    for detection in detections:
        if detection["class_name"] != class_name or detection["confidence"] < threshold:
            continue
        if any(center_in_expanded(detection["box"], region, expand) for region in regions):
            box = detection["box"]
            area = (box[2] - box[0]) * (box[3] - box[1])
            region_area = max((r[2] - r[0]) * (r[3] - r[1]) for r in regions)
            if area <= region_area * 1.05:
                chosen.append(detection)
    return chosen[:3]


def make_item(source, path, width, height, boxes, origin, stratum, group_hint, extra=None):
    return {
        "source": source,
        "path": path,
        "width": width,
        "height": height,
        "boxes": boxes,
        "origin": origin,
        "stratum": stratum,
        "group_hint": group_hint,
        "extra": extra or {},
    }


def build_kien(stats):
    pseudo = load_pseudo("kien")
    root = RAW / "det_dms_kien" / "dataset"
    items = []
    region_eval = []
    for split in ["train", "valid", "test"]:
        for image_path in sorted((root / split / "image").iterdir()):
            key = rel(image_path)
            labels = read_yolo_labels(root / split / "label" / f"{image_path.stem}.txt")
            record = pseudo.get(key)
            if record is None:
                if any(label[0] == 3 for label in labels):
                    stats["kien_missing_pseudo"] += 1
                    continue
                image = read_image(image_path)
                if image is None:
                    continue
                record = {"width": image.shape[1], "height": image.shape[0], "detections": []}
            width, height = record["width"], record["height"]
            boxes = []
            for label in labels:
                if label[0] == 0:
                    boxes.append((CLASS_ID["cigarette"], yolo_to_xyxy(label, width, height), "human"))
                elif label[0] == 1:
                    boxes.append((CLASS_ID["drink"], yolo_to_xyxy(label, width, height), "human"))
            regions = [yolo_to_xyxy(label, width, height) for label in labels if label[0] == 3]
            base = strip_roboflow(image_path.name)
            classes_present = {label[0] for label in labels}
            if regions:
                phones = pseudo_in_regions(record["detections"], "phone", regions, THRESHOLDS["phone_in_region"], THRESHOLDS["region_expand"])
                region_eval.append({"source": "kien", "path": key, "regions": regions, "class": "phone", "base": base})
                if not phones:
                    stats["kien_region_without_pseudo"] += 1
                    continue
                boxes += [(CLASS_ID["phone"], p["box"], "pseudo") for p in phones]
                stratum = "phone"
            elif 0 in classes_present:
                stratum = "cigarette"
            elif 1 in classes_present:
                stratum = "drink"
            elif 2 in classes_present:
                stratum = "eating"
            else:
                stratum = "empty"
            origin = "mixed" if any(b[2] == "pseudo" for b in boxes) and any(b[2] == "human" for b in boxes) else ("pseudo" if any(b[2] == "pseudo" for b in boxes) else "human")
            items.append(make_item("kien", key, width, height, boxes, origin, stratum, "kien:" + video_key(base), {"has_region": bool(regions)}))
    return items, region_eval


def build_anyway(stats):
    pseudo = load_pseudo("anyway")
    root = RAW / "det_anywaylabs"
    names = ["drinking", "yawning", "calling", "texting"]
    items = []
    region_eval = []
    for label_path in sorted((root / "labels").glob("*.txt")):
        key = f"det_anywaylabs/images/{label_path.stem}.png"
        record = pseudo.get(key)
        if record is None:
            stats["anyway_missing_pseudo"] += 1
            continue
        width, height = record["width"], record["height"]
        labels = read_yolo_labels(label_path)
        boxes = []
        category = names[labels[0][0]]
        regions = [yolo_to_xyxy(label, width, height) for label in labels]
        group = "anyway:" + "_".join(label_path.stem.split("_")[:-1])
        if category in {"calling", "texting", "drinking"}:
            target = "drink" if category == "drinking" else "phone"
            threshold = THRESHOLDS["drink_in_region" if target == "drink" else "phone_in_region"]
            found = pseudo_in_regions(record["detections"], target, regions, threshold, THRESHOLDS["region_expand"])
            region_eval.append({"source": "anyway", "path": key, "regions": regions, "class": target, "behavior": category, "group": group})
            if not found:
                stats[f"anyway_{category}_without_pseudo"] += 1
                continue
            boxes += [(CLASS_ID[target], d["box"], "pseudo") for d in found]
        else:
            extra = [d for d in record["detections"] if d["confidence"] >= THRESHOLDS["negative_drop"]]
            if extra:
                stats["anyway_yawning_dropped_uncertain"] += 1
                continue
        items.append(make_item("anyway", key, width, height, boxes, "pseudo" if boxes else "human", category, group))
    return items, region_eval


MANUKA_PHONE_SESSIONS = {"train": ["20260415_193433", "20260415_192346", "20260415_191944"], "val": ["20260415_192901"], "test": ["20260415_190910", "20260415_191120"]}


def build_manuka(stats):
    root = RAW / "det_manuka" / "dataset"
    phone_pseudo = load_pseudo("manuka_phone")
    negative_pseudo = load_pseudo("manuka_neg")
    items = []
    for split in ["train", "val"]:
        index = {p.stem: p for p in (root / "images" / split).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        for label_path in sorted((root / "labels" / split).glob("*.txt")):
            labels = read_yolo_labels(label_path)
            classes_present = {label[0] for label in labels}
            image_path = index.get(label_path.stem)
            if image_path is None:
                continue
            key = rel(image_path)
            base = strip_roboflow(image_path.name)
            if 3 in classes_present:
                record = phone_pseudo.get(key)
                if record is None:
                    stats["manuka_phone_missing_pseudo"] += 1
                    continue
                width, height = record["width"], record["height"]
                boxes = [(CLASS_ID["phone"], yolo_to_xyxy(label, width, height), "human") for label in labels if label[0] == 3]
                session = re.sub(r"_img_\d+$", "", base)
                forced = next(name for name, sessions in MANUKA_PHONE_SESSIONS.items() if session in sessions)
                items.append(make_item("manuka_phone", key, width, height, boxes, "human", "phone", "manuka_phone:" + session, {"forced_split": forced}))
            else:
                record = negative_pseudo.get(key)
                if record is None:
                    continue
                if any(d["confidence"] >= THRESHOLDS["negative_drop"] for d in record["detections"]):
                    stats["manuka_neg_dropped_uncertain"] += 1
                    continue
                items.append(make_item("manuka_neg", key, record["width"], record["height"], [], "human", "empty", "manuka_neg:" + video_key(base)))
    return items


def build_vibrant(stats):
    pseudo = load_pseudo("vibrant")
    items = []
    image_eval = []
    for key, record in sorted(pseudo.items()):
        name = Path(key).name
        base = strip_roboflow(name)
        prefix = name.split("_")[0]
        group = "vibrant:" + prefix + ":" + video_key(re.sub(r"^[a-z]+_(train|test|valid)_", "", base))
        phones = [d for d in record["detections"] if d["class_name"] == "phone" and d["confidence"] >= THRESHOLDS["phone_vibrant"]]
        image_eval.append({"source": "vibrant", "path": key, "class": "phone", "group": group, "prefix": prefix})
        if not phones:
            stats["vibrant_without_pseudo"] += 1
            continue
        boxes = [(CLASS_ID["phone"], d["box"], "pseudo") for d in phones[:4]]
        items.append(make_item("vibrant", key, record["width"], record["height"], boxes, "pseudo", prefix, group))
    return items, image_eval


def build_smoking_web(stats):
    pseudo = load_pseudo("smoking_web")
    items = []
    image_eval = []
    for key, record in sorted(pseudo.items()):
        source_name = key.split("/")[0]
        group = "smoking_web:" + key
        cigarettes = [d for d in record["detections"] if d["class_name"] == "cigarette" and d["confidence"] >= THRESHOLDS["cigarette_web"]]
        image_eval.append({"source": "smoking_web", "path": key, "class": "cigarette", "group": group, "origin_dataset": source_name})
        if not cigarettes:
            stats["smoking_web_without_pseudo"] += 1
            continue
        boxes = [(CLASS_ID["cigarette"], d["box"], "pseudo") for d in cigarettes[:3]]
        items.append(make_item("smoking_web", key, record["width"], record["height"], boxes, "pseudo", source_name, group))
    return items, image_eval


def build_bigamma(stats):
    pseudo = load_pseudo("bigamma")
    keep_threshold = THRESHOLDS["bigamma_keep"]
    ambiguous_low = THRESHOLDS["ambiguous_low"]
    items = []
    for key, record in sorted(pseudo.items()):
        parts = key.split("/")
        dataset = parts[2]
        stem = Path(key).stem
        video = re.sub(r"_f\d+$", "", stem)
        detections = record["detections"]
        ambiguous = [d for d in detections if ambiguous_low <= d["confidence"] < keep_threshold]
        if ambiguous:
            stats["bigamma_dropped_ambiguous"] += 1
            continue
        kept = [d for d in detections if d["confidence"] >= keep_threshold]
        boxes = [(CLASS_ID[d["class_name"]], d["box"], "pseudo") for d in kept[:6]]
        stratum = dataset + (":object" if boxes else ":empty")
        items.append(make_item("bigamma", key, record["width"], record["height"], boxes, "pseudo" if boxes else "pseudo_negative", stratum, "bigamma:" + dataset + ":" + video, {"no_test": True}))
    return items


def load_hash_cache():
    cache = {}
    if HASH_CACHE.exists():
        with open(HASH_CACHE, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                cache[row["path"]] = (int(row["phash"]), int(row["dhash"]))
    return cache


def compute_hashes(paths):
    cache = load_hash_cache()
    missing = [p for p in paths if p not in cache]
    print(f"Tính hash cho {len(missing)} ảnh (đã có {len(cache)})", flush=True)
    for index, path in enumerate(missing):
        image = read_image(RAW / path)
        cache[path] = (phash(image), dhash(image)) if image is not None else (0, 0)
        if (index + 1) % 2000 == 0:
            print(f"  hash {index + 1}/{len(missing)}", flush=True)
    HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(HASH_CACHE, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "phash", "dhash"])
        for path, (p, d) in cache.items():
            writer.writerow([path, p, d])
    return cache


def link_groups(all_paths, group_hints, sources, hashes, within_threshold, cross_threshold, cross_dhash_threshold=None, within_dhash_threshold=None):
    if cross_dhash_threshold is None:
        cross_dhash_threshold = cross_threshold
    if within_dhash_threshold is None:
        within_dhash_threshold = within_threshold
    index_of = {path: i for i, path in enumerate(all_paths)}
    union = UnionFind(len(all_paths))
    by_hint = defaultdict(list)
    for i, hint in enumerate(group_hints):
        by_hint[hint].append(i)
    for members in by_hint.values():
        for other in members[1:]:
            union.union(members[0], other)
    phashes = [hashes[p][0] for p in all_paths]
    pairs = near_duplicate_pairs(phashes, max(within_threshold, cross_threshold))
    from thumbnails import compute_thumbnails

    thumbs = compute_thumbnails(all_paths)
    matrix = np.stack([thumbs[p] for p in all_paths]).reshape(len(all_paths), -1)
    candidates = []
    for a, b, distance in pairs:
        d_distance = hamming(hashes[all_paths[a]][1], hashes[all_paths[b]][1])
        same_source_family = sources[a].split("_")[0] == sources[b].split("_")[0]
        p_limit = within_threshold if same_source_family else cross_threshold
        d_limit = within_dhash_threshold if same_source_family else cross_dhash_threshold
        if distance <= p_limit and d_distance <= d_limit:
            candidates.append((a, b, distance, d_distance, same_source_family))
    linked = Counter()
    if candidates:
        left = np.array([c[0] for c in candidates])
        right = np.array([c[1] for c in candidates])
        ncc = np.einsum("ij,ij->i", matrix[left], matrix[right])
        for (a, b, distance, d_distance, same_family), value in zip(candidates, ncc):
            exact = distance <= EXACT_PHASH and d_distance <= EXACT_DHASH
            if exact or value >= NCC_THRESHOLD:
                union.union(a, b)
                linked[("cùng nguồn" if same_family else "khác nguồn") + (" (gần y hệt)" if exact else " (NCC)")] += 1
            else:
                linked["bỏ qua do NCC thấp"] += 1
    return [union.find(i) for i in range(len(all_paths))], linked, len(pairs)


def write_dataset(items, splits):
    if DATASET.exists():
        shutil.rmtree(DATASET)
    manifest = []
    for item, split in zip(items, splits):
        stem = item["source"] + "__" + re.sub(r"[^A-Za-z0-9_.-]", "_", Path(item["path"]).stem)[:150]
        image = read_image(RAW / item["path"])
        height, width = image.shape[:2]
        scale = min(1.0, MAX_SIDE / max(height, width))
        if scale < 1.0:
            image = cv2.resize(image, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)
        image_out = DATASET / "images" / split / f"{stem}.jpg"
        write_image(image_out, image, quality=95)
        lines = []
        for class_id, box, _ in item["boxes"]:
            x1, y1, x2, y2 = box
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
        label_out = DATASET / "labels" / split / f"{stem}.txt"
        label_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.write_text("\n".join(lines), encoding="utf-8")
        counts = Counter(CLASSES[b[0]] for b in item["boxes"])
        manifest.append({
            "file": f"images/{split}/{stem}.jpg",
            "source": item["source"],
            "raw_path": item["path"],
            "split": split,
            "group": item["group"],
            "stratum": item["stratum"],
            "origin": item["origin"],
            "phone": counts.get("phone", 0),
            "cigarette": counts.get("cigarette", 0),
            "drink": counts.get("drink", 0),
        })
    return manifest


def write_yamls(manifest):
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    base = DATASET.as_posix()
    (DATASET / "data.yaml").write_text(f"path: {base}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names_block}\n", encoding="utf-8")
    lists = DATASET / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    by_source = defaultdict(list)
    for row in manifest:
        if row["split"] in {"val", "test"}:
            by_source[(row["split"], row["source"])].append(row["file"])
            if row["origin"] == "human":
                by_source[(row["split"], row["source"] + "_human")].append(row["file"])
    for (split, source), files in sorted(by_source.items()):
        list_file = lists / f"{split}_{source}.txt"
        list_file.write_text("\n".join((DATASET / f).as_posix() for f in files), encoding="utf-8")
        (lists / f"{split}_{source}.yaml").write_text(f"path: {base}\ntrain: images/train\nval: lists/{split}_{source}.txt\ntest: lists/{split}_{source}.txt\nnames:\n{names_block}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--within", type=int, default=12)
    parser.add_argument("--within-dhash", type=int, default=15)
    parser.add_argument("--cross", type=int, default=12)
    parser.add_argument("--cross-dhash", type=int, default=15)
    parser.add_argument("--skip-sources", nargs="*", default=[])
    args = parser.parse_args()
    stats = Counter()
    items = []
    region_eval = []
    image_eval = []
    kien_items, kien_regions = build_kien(stats)
    items += kien_items
    region_eval += kien_regions
    anyway_items, anyway_regions = build_anyway(stats)
    items += anyway_items
    region_eval += anyway_regions
    items += build_manuka(stats)
    if "vibrant" not in args.skip_sources:
        vibrant_items, vibrant_eval = build_vibrant(stats)
        items += vibrant_items
        image_eval += vibrant_eval
    if "smoking_web" not in args.skip_sources:
        web_items, web_eval = build_smoking_web(stats)
        items += web_items
        image_eval += web_eval
    if "bigamma" not in args.skip_sources:
        items += build_bigamma(stats)
    eval_only = {entry["path"]: entry for entry in region_eval + image_eval}
    item_paths = {item["path"] for item in items}
    extra_entries = []
    for path, entry in eval_only.items():
        if path in item_paths:
            continue
        hint = entry.get("group") or (entry["source"] + ":" + video_key(entry.get("base", path)))
        extra_entries.append(make_item(entry["source"], path, 0, 0, [], "eval_only", entry["class"], hint))
    all_entries = items + extra_entries
    all_paths = [entry["path"] for entry in all_entries]
    hashes = compute_hashes(all_paths)
    hints = [entry["group_hint"] for entry in all_entries]
    sources = [entry["source"] for entry in all_entries]
    roots, linked, candidate_pairs = link_groups(all_paths, hints, sources, hashes, args.within, args.cross, args.cross_dhash, args.within_dhash)
    group_sizes = Counter(roots)
    for entry, root in zip(all_entries, roots):
        entry["group"] = f"g{root}"
    forced = {}
    for entry, root in zip(all_entries, roots):
        if "forced_split" in entry["extra"]:
            forced[root] = entry["extra"]["forced_split"]
    free_indices = [i for i, root in enumerate(roots) if root not in forced]
    strata = [all_entries[i]["source"] + ":" + str(all_entries[i]["stratum"]) for i in free_indices]
    free_splits = group_split([roots[i] for i in free_indices], stratify=strata, seed=SEED)
    splits = [None] * len(all_entries)
    for i, split in zip(free_indices, free_splits):
        splits[i] = split
    for i, root in enumerate(roots):
        if root in forced:
            splits[i] = forced[root]
    no_test_roots = {root for entry, root in zip(all_entries, roots) if entry["extra"].get("no_test")}
    for i, root in enumerate(roots):
        if root in no_test_roots and splits[i] == "test":
            splits[i] = "val"
    group_split_check = defaultdict(set)
    for root, split in zip(roots, splits):
        group_split_check[root].add(split)
    conflicting = sum(1 for s in group_split_check.values() if len(s) > 1)
    if conflicting:
        for i, root in enumerate(roots):
            if len(group_split_check[root]) > 1:
                splits[i] = forced.get(root, "train")
    n_items = len(items)
    manifest = write_dataset(items, splits[:n_items])
    write_yamls(manifest)
    split_of_path = {entry["path"]: split for entry, split in zip(all_entries, splits)}
    for entry in region_eval + image_eval:
        entry["split"] = split_of_path[entry["path"]]
        entry["used_in_dataset"] = entry["path"] in item_paths
    save_json(DATASET / "region_eval.json", region_eval)
    save_json(DATASET / "image_eval.json", image_eval)
    with open(DATASET / "manifest.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    summary = defaultdict(lambda: defaultdict(Counter))
    for row in manifest:
        summary[row["source"]][row["split"]]["images"] += 1
        for name in CLASSES:
            summary[row["source"]][row["split"]][name] += row[name]
        summary[row["source"]][row["split"]]["origin_" + row["origin"]] += 1
    totals = defaultdict(Counter)
    for row in manifest:
        totals[row["split"]]["images"] += 1
        for name in CLASSES:
            totals[row["split"]][name] += row[name]
        if not any(row[name] for name in CLASSES):
            totals[row["split"]]["background"] += 1
    audit = cross_split_audit(all_paths, splits, hashes)
    audit.update(cross_split_audit(all_paths, splits, hashes, threshold=8, dhash_threshold=12))
    audit.update(cross_split_audit(all_paths, splits, hashes, threshold=10, dhash_threshold=64))
    audit.update(cross_split_audit(all_paths, splits, hashes, threshold=12, dhash_threshold=15))
    payload = {
        "classes": CLASSES,
        "thresholds": THRESHOLDS,
        "grouping": {
            "within_source_threshold_bits": args.within,
            "within_source_dhash_threshold_bits": args.within_dhash,
            "threshold_evidence": "Xem tận mắt cặp DMS_dataset ↔ ảnh web hút thuốc theo dải pHash: 0–6, 7–8, 9–10 (dHash ≤ 15) đều là cùng một ảnh bị cắt/đổi màu; 11–12 phần lớn cùng ảnh khi dHash ≤ 14, khác người khi dHash ≥ 20",
            "cross_source_threshold_bits": args.cross,
            "cross_source_dhash_threshold_bits": args.cross_dhash,
            "rule": "Nối 2 ảnh khi cùng gợi ý nhóm (tên video/phiên/cảnh), hoặc (pHash ≤ 12 VÀ dHash ≤ 15 VÀ NCC ảnh xám 32×32 ≥ 0,90), hoặc (pHash ≤ 8 VÀ dHash ≤ 12)",
            "ncc_threshold": NCC_THRESHOLD,
            "exact_duplicate_rule": {"phash": EXACT_PHASH, "dhash": EXACT_DHASH},
            "ncc_evidence": "Xem tận mắt cặp ứng viên vibrant–vibrant và DMS_dataset–vibrant (ảnh cabin góc hông kiểu State Farm): NCC 0,80–0,90 phần lớn là người khác nhau cùng bố cục xe; 0,90–0,95 phần lớn cùng tài xế khác hành động; ≥ 0,95 cùng phiên. Hai nguồn này chứa cùng các tài xế nên phải nối liên nguồn để tránh rò rỉ theo người",
            "candidate_pairs": candidate_pairs,
            "linked_pairs": dict(linked),
            "groups": len(group_sizes),
            "largest_groups": [size for _, size in group_sizes.most_common(10)],
            "groups_with_conflicting_forced_split": conflicting,
        },
        "stats": dict(stats),
        "per_source": {source: {split: dict(counter) for split, counter in splits_.items()} for source, splits_ in summary.items()},
        "totals": {split: dict(counter) for split, counter in totals.items()},
        "leak_audit": audit,
    }
    payload["region_eval_counts"] = {f"{s}|{c}|{sp}": n for (s, c, sp), n in Counter((e["source"], e["class"], e["split"]) for e in region_eval).items()}
    payload["image_eval_counts"] = {f"{s}|{c}|{sp}": n for (s, c, sp), n in Counter((e["source"], e["class"], e["split"]) for e in image_eval).items()}
    save_json(DATASET / "split_summary.json", payload)
    print(f"Tổng: {dict((k, dict(v)) for k, v in totals.items())}")
    print(f"Nhóm lớn nhất: {payload['grouping']['largest_groups']}")
    print(f"Kiểm tra rò rỉ: {audit}")
    print(f"Thống kê: {dict(stats)}")


def cross_split_audit(paths, splits, hashes, threshold=6, dhash_threshold=None):
    if dhash_threshold is None:
        dhash_threshold = threshold
    train_idx = [i for i, s in enumerate(splits) if s == "train"]
    result = {}
    train_hashes = np.array([[hashes[paths[i]][0] >> (63 - b) & 1 for b in range(64)] for i in train_idx], dtype=np.uint8)
    train_packed = np.packbits(train_hashes, axis=1)
    train_d = np.array([[hashes[paths[i]][1] >> (63 - b) & 1 for b in range(64)] for i in train_idx], dtype=np.uint8)
    train_d_packed = np.packbits(train_d, axis=1)
    for split in ["val", "test"]:
        near = 0
        indices = [i for i, s in enumerate(splits) if s == split]
        for i in indices:
            p = np.packbits(np.array([hashes[paths[i]][0] >> (63 - b) & 1 for b in range(64)], dtype=np.uint8))
            d = np.packbits(np.array([hashes[paths[i]][1] >> (63 - b) & 1 for b in range(64)], dtype=np.uint8))
            pd = np.unpackbits(np.bitwise_xor(train_packed, p), axis=1).sum(axis=1)
            dd = np.unpackbits(np.bitwise_xor(train_d_packed, d), axis=1).sum(axis=1)
            if np.any((pd <= threshold) & (dd <= dhash_threshold)):
                near += 1
        result[f"{split}_images_with_train_neighbor_p{threshold}_d{dhash_threshold}"] = near
        result[f"{split}_images"] = len(indices)
    return result


if __name__ == "__main__":
    sys.exit(main())
