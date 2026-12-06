import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from common import CLASSES, PROCESSED, RAW, SEED, read_image, save_json, write_image

DATASET = PROCESSED / "dataset"
PSEUDO = PROCESSED / "pseudo" / "dmd.jsonl"
FRAMES_CSV = RAW / "det_dmd" / "frames.csv"
SPLIT_FILE = RAW / "det_dmd" / "subject_split.json"
MAX_SIDE = 1280
KEEP = 0.4
AMBIGUOUS_LOW = 0.2
MAX_BOXES = 3
HOLDOUT_SUBJECTS = 3
VAL_SUBJECTS = 2
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}


def choose_subjects(subjects):
    if SPLIT_FILE.exists():
        saved = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
        if sorted(saved["train"] + saved["val"] + saved["holdout"]) == sorted(subjects):
            return saved
    order = sorted(subjects)
    random.Random(SEED).shuffle(order)
    split = {"holdout": sorted(order[:HOLDOUT_SUBJECTS]), "val": sorted(order[HOLDOUT_SUBJECTS:HOLDOUT_SUBJECTS + VAL_SUBJECTS]), "train": sorted(order[HOLDOUT_SUBJECTS + VAL_SUBJECTS:])}
    SPLIT_FILE.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    return split


def decide(row, detections, stats):
    expected = row["expected"]
    if expected:
        kept = [d for d in detections if d["class_name"] == expected and d["confidence"] >= KEEP][:MAX_BOXES]
        ambiguous = [d for d in detections if d["class_name"] == expected and AMBIGUOUS_LOW <= d["confidence"] < KEEP]
        others = [d for d in detections if d["class_name"] != expected and d["confidence"] >= AMBIGUOUS_LOW]
        if not kept:
            stats[f"bo_khong_thay_vat:{row['action']}"] += 1
            return None
        if ambiguous or others:
            stats[f"bo_mo_ho:{row['action']}"] += 1
            return None
        return [(CLASS_ID[d["class_name"]], d["box"], "pseudo") for d in kept]
    if any(d["confidence"] >= AMBIGUOUS_LOW for d in detections):
        stats[f"bo_am_co_phat_hien:{row['action']}"] += 1
        return None
    return []


def main():
    rows = {row["path"]: row for row in csv.DictReader(open(FRAMES_CSV, encoding="utf-8"))}
    pseudo = {}
    for line in PSEUDO.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        pseudo[record["path"]] = record
    subjects = sorted({row["subject"] for row in rows.values()})
    split_of = {}
    chosen = choose_subjects(subjects)
    for split, names in chosen.items():
        for name in names:
            split_of[name] = split
    manifest_path = DATASET / "manifest.csv"
    backup = DATASET / "manifest_before_dmd.csv"
    if not backup.exists():
        shutil.copyfile(manifest_path, backup)
    with open(backup, encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    fieldnames = list(manifest[0].keys())
    for path in DATASET.glob("images/*/dmd__*.jpg"):
        path.unlink()
    for path in DATASET.glob("labels/*/dmd__*.txt"):
        path.unlink()
    stats = Counter()
    added = []
    holdout_rows = []
    for path, row in sorted(rows.items()):
        split = split_of[row["subject"]]
        if split == "holdout":
            holdout_rows.append(row)
            continue
        record = pseudo.get(path)
        if record is None:
            stats["chua_gan_nhan"] += 1
            continue
        boxes = decide(row, record["detections"], stats)
        if boxes is None:
            continue
        image = read_image(RAW / path)
        height, width = image.shape[:2]
        scale = min(1.0, MAX_SIDE / max(height, width))
        if scale < 1.0:
            image = cv2.resize(image, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)
        stem = "dmd__" + Path(path).stem
        write_image(DATASET / "images" / split / f"{stem}.jpg", image, quality=95)
        lines = []
        for class_id, box, _ in boxes:
            x1, y1, x2, y2 = [float(v) for v in box]
            lines.append(f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
        (DATASET / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts = Counter(CLASSES[b[0]] for b in boxes)
        added.append({
            "file": f"images/{split}/{stem}.jpg", "source": "dmd", "raw_path": path, "split": split, "group": "dmd:" + row["subject"],
            "stratum": row["role"], "origin": "pseudo" if boxes else "pseudo_negative",
            "phone": counts.get("phone", 0), "cigarette": counts.get("cigarette", 0), "drink": counts.get("drink", 0),
        })
        stats[f"them:{split}:{row['role']}"] += 1
    with open(manifest_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest + added)
    lists = DATASET / "lists"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    val_files = [(DATASET / row["file"]).as_posix() for row in added if row["split"] == "val"]
    (lists / "val_dmd.txt").write_text("\n".join(val_files), encoding="utf-8")
    (lists / "val_dmd.yaml").write_text(f"path: {DATASET.as_posix()}\ntrain: images/train\nval: lists/val_dmd.txt\ntest: lists/val_dmd.txt\nnames:\n{names_block}\n", encoding="utf-8")
    with open(RAW / "det_dmd" / "holdout_frames.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(rows.values())).keys()))
        writer.writeheader()
        writer.writerows(holdout_rows)
    per_split = defaultdict(Counter)
    for row in added:
        per_split[row["split"]]["images"] += 1
        for name in CLASSES:
            per_split[row["split"]][name] += row[name]
        if not any(row[name] for name in CLASSES):
            per_split[row["split"]]["background"] += 1
    summary = {
        "source": "DMD Distraction (Vicomtech) camera mặt rgb_face, tài xế thật; giấy phép CC BY-NC-ND 4.0",
        "rule": f"Khung gọi điện/nhắn tin/uống nước: giữ box OWLv2 đúng lớp mong đợi ≥ {KEEP} (tối đa {MAX_BOXES}), bỏ khung không thấy vật hoặc có box mơ hồ {AMBIGUOUS_LOW}–{KEEP} / box lớp khác ≥ {AMBIGUOUS_LOW}; khung lái bình thường và hành động khó (chỉnh radio, với tay, chải tóc, nói chuyện với khách) làm ảnh nền khi không có box ≥ {AMBIGUOUS_LOW}",
        "split": f"Theo tài xế: {chosen}; tập test cũ của dms_objects giữ nguyên, DMD chỉ thêm vào train/val (nhãn giả không vào test), {HOLDOUT_SUBJECTS} tài xế giữ riêng để chấm theo nhãn hành động người gán",
        "subjects": chosen,
        "added": {split: dict(counter) for split, counter in per_split.items()},
        "holdout_frames": len(holdout_rows),
        "stats": dict(stats),
        "seed": SEED,
    }
    save_json(RAW / "det_dmd" / "dataset_summary.json", summary)
    print(json.dumps(summary["added"], ensure_ascii=False), json.dumps(dict(stats), ensure_ascii=False), sep="\n")


if __name__ == "__main__":
    main()
