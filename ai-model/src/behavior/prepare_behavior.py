import csv
import random
import shutil
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np

from common import DEMO_DIR, PROCESSED_DIR, RAW_DIR, SEED, write_json

STATEFARM_DIR = RAW_DIR / "statefarm"
OUTPUT_DIR = PROCESSED_DIR / "behavior"
CLASSES = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"]
TRAIN_SIZE = 256
EVAL_SIZE = 224
VAL_SUBJECTS = 4
TEST_SUBJECTS = 4
DEMO_PER_CLASS = 20


def load_train_image(relative):
    image = cv2.imread(str(STATEFARM_DIR / relative), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (TRAIN_SIZE, TRAIN_SIZE), interpolation=cv2.INTER_AREA)


def load_eval_image(relative):
    image = cv2.imread(str(STATEFARM_DIR / relative), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_AREA)


def split_subjects(subjects):
    ordered = sorted(subjects)
    rng = random.Random(SEED)
    rng.shuffle(ordered)
    test = sorted(ordered[:TEST_SUBJECTS])
    val = sorted(ordered[TEST_SUBJECTS:TEST_SUBJECTS + VAL_SUBJECTS])
    train = sorted(ordered[TEST_SUBJECTS + VAL_SUBJECTS:])
    return train, val, test


def cache_split(name, rows, loader, size, pool):
    images = np.lib.format.open_memmap(OUTPUT_DIR / f"{name}_images.npy", mode="w+", dtype=np.uint8, shape=(len(rows), size, size, 3))
    for index, array in enumerate(pool.imap(loader, [row["path"] for row in rows], chunksize=32)):
        images[index] = array
    images.flush()
    del images
    labels = np.asarray([CLASSES.index(row["class"]) for row in rows], dtype=np.int64)
    np.save(OUTPUT_DIR / f"{name}_labels.npy", labels)
    np.save(OUTPUT_DIR / f"{name}_subjects.npy", np.asarray([row["subject"] for row in rows]))


def build_demo(test_rows):
    target = DEMO_DIR / "behavior"
    if target.exists():
        shutil.rmtree(target)
    rng = random.Random(SEED)
    for class_name in CLASSES:
        candidates = [row for row in test_rows if row["class"] == class_name]
        chosen = rng.sample(candidates, min(DEMO_PER_CLASS, len(candidates)))
        folder = target / class_name
        folder.mkdir(parents=True, exist_ok=True)
        for row in sorted(chosen, key=lambda item: item["path"]):
            source = STATEFARM_DIR / row["path"]
            shutil.copy2(source, folder / f"{row['subject']}_{source.name}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(STATEFARM_DIR / "driver_imgs_list.csv", "r", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            relative = f"imgs/train/{record['classname']}/{record['img']}"
            if (STATEFARM_DIR / relative).exists():
                rows.append({"subject": record["subject"], "class": record["classname"], "path": relative})
    subjects = sorted({row["subject"] for row in rows})
    train_subjects, val_subjects, test_subjects = split_subjects(subjects)
    splits = {
        "train": [row for row in rows if row["subject"] in train_subjects],
        "val": [row for row in rows if row["subject"] in val_subjects],
        "test": [row for row in rows if row["subject"] in test_subjects],
    }
    for split_rows in splits.values():
        split_rows.sort(key=lambda row: row["path"])
    with Pool(6) as pool:
        cache_split("train", splits["train"], load_train_image, TRAIN_SIZE, pool)
        cache_split("val", splits["val"], load_eval_image, EVAL_SIZE, pool)
        cache_split("test", splits["test"], load_eval_image, EVAL_SIZE, pool)
    build_demo(splits["test"])
    meta = {
        "dataset": "State Farm Distracted Driver Detection (gymprathap/Driver-Distracted-Dataset, HuggingFace)",
        "classes": CLASSES,
        "split_method": f"Chia theo tài xế (subject), seed {SEED}: {len(train_subjects)} tài xế train, {len(val_subjects)} tài xế val, {len(test_subjects)} tài xế test; không tài xế nào xuất hiện ở hai tập",
        "subjects": {"train": train_subjects, "val": val_subjects, "test": test_subjects},
        "total_images": len(rows),
        "counts": {name: len(split_rows) for name, split_rows in splits.items()},
        "class_counts": {name: dict(sorted(Counter(row["class"] for row in split_rows).items())) for name, split_rows in splits.items()},
        "paths": {name: [row["path"] for row in split_rows] for name, split_rows in splits.items()},
        "train_cache_size": TRAIN_SIZE,
        "eval_cache_size": EVAL_SIZE,
        "demo_per_class": DEMO_PER_CLASS,
    }
    write_json(OUTPUT_DIR / "split_meta.json", meta)
    print({key: meta[key] for key in ("subjects", "counts", "class_counts", "total_images")})


if __name__ == "__main__":
    main()
