import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import IMAGE_EXTENSIONS, PROCESSED, RAW, SEED, read_image
from viz import read_yolo_labels

PSEUDO_DIR = PROCESSED / "pseudo"


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def image_index(folder):
    return {p.stem: p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}


def source_images(source):
    if source == "kien":
        result = []
        for image_path in list_images(RAW / "det_dms_kien" / "dataset"):
            label_path = image_path.parents[1] / "label" / f"{image_path.stem}.txt"
            if any(b[0] == 3 for b in read_yolo_labels(label_path)):
                result.append(image_path)
        return result
    if source == "anyway":
        return list_images(RAW / "det_anywaylabs" / "images")
    if source == "manuka_phone":
        root = RAW / "det_manuka" / "dataset"
        result = []
        for split in ["train", "val"]:
            index = image_index(root / "images" / split)
            for label in sorted((root / "labels" / split).glob("*.txt")):
                if any(b[0] == 3 for b in read_yolo_labels(label)) and label.stem in index:
                    result.append(index[label.stem])
        return result
    if source == "manuka_neg":
        root = RAW / "det_manuka" / "dataset"
        candidates = []
        for split in ["train", "val"]:
            index = image_index(root / "images" / split)
            for label in sorted((root / "labels" / split).glob("*.txt")):
                classes = {b[0] for b in read_yolo_labels(label)}
                if classes and 3 not in classes and label.stem in index:
                    candidates.append(index[label.stem])
        random.Random(SEED).shuffle(candidates)
        return sorted(candidates[:2000])
    if source == "vibrant":
        result = [p for p in list_images(RAW / "det_vibrant" / "images") if not p.name.startswith("pplphone_")]
        random.Random(SEED).shuffle(result)
        return sorted(result[:3000])
    if source == "smoking_web":
        result = []
        for name in ["qode_smoker", "smoker_img_new", "smoking_img_final"]:
            result += list_images(RAW / name / "images")
        result = [p for p in result if "smoking" in p.parent.name and not p.parent.name.startswith("not")]
        random.Random(SEED).shuffle(result)
        return sorted(result[:3000])
    if source == "kien_quality":
        cigarettes, drinks = [], []
        for image_path in list_images(RAW / "det_dms_kien" / "dataset"):
            classes = {b[0] for b in read_yolo_labels(image_path.parents[1] / "label" / f"{image_path.stem}.txt")}
            if 3 in classes:
                continue
            if 0 in classes:
                cigarettes.append(image_path)
            elif 1 in classes:
                drinks.append(image_path)
        rng = random.Random(SEED)
        rng.shuffle(cigarettes)
        rng.shuffle(drinks)
        return sorted(cigarettes[:300] + drinks[:300])
    if source == "bigamma":
        return list_images(RAW / "det_bigamma" / "frames")
    if source == "dmd":
        return list_images(RAW / "det_dmd" / "frames")
    raise ValueError(source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--threshold", type=float, default=0.08)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    from owl_labeler import OwlLabeler

    labeler = OwlLabeler()
    PSEUDO_DIR.mkdir(parents=True, exist_ok=True)
    for source in args.sources:
        images = source_images(source)
        if args.limit:
            images = images[:args.limit]
        output = PSEUDO_DIR / f"{source}.jsonl"
        done = set()
        if output.exists():
            for line in output.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(line)["path"])
                except Exception:
                    pass
        todo = [p for p in images if str(p.relative_to(RAW)).replace("\\", "/") not in done]
        print(f"== {source}: {len(images)} ảnh, đã có {len(done)}, còn {len(todo)}", flush=True)
        start = time.time()
        from concurrent.futures import ThreadPoolExecutor

        processed = 0
        with open(output, "a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=4) as pool:
            for offset in range(0, len(todo), args.batch):
                chunk = todo[offset:offset + args.batch]
                loaded = list(pool.map(read_image, chunk))
                pairs = [(p, im) for p, im in zip(chunk, loaded) if im is not None]
                if not pairs:
                    continue
                results = labeler.predict_batch([im for _, im in pairs], threshold=args.threshold)
                for (path, _), result in zip(pairs, results):
                    result["path"] = str(path.relative_to(RAW)).replace("\\", "/")
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                processed += len(chunk)
                if processed % 400 < args.batch:
                    handle.flush()
                    rate = (time.time() - start) / processed
                    print(f"  {source}: {processed}/{len(todo)} — {rate:.2f} s/ảnh", flush=True)
        print(f"Xong {source} trong {time.time() - start:.0f}s", flush=True)
    print("Hoàn tất gán nhãn giả", flush=True)


if __name__ == "__main__":
    sys.exit(main())
