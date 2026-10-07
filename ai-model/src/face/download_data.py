import argparse
import json
import time

import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download

from paths import EYE_RAW_DIR, EYE_REPO, MRL_RAW_DIR, SEED, YAWN_RAW_DIR, YAWN_REPO, ensure_dirs

TOTAL_EYE_SHARDS = 1266
MRL_URL = "https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
MRL_SIZE = 341866898
YAWN_PARQUET_API = "https://datasets-server.huggingface.co/parquet?dataset=" + YAWN_REPO
YAWN_LABEL_NAMES = ["notyawning", "yawning"]


def with_retry(action, attempts=40):
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:
            text = str(error)
            if attempt == attempts - 1:
                raise
            wait = 30 if "429" in text or "LocalEntryNotFound" in type(error).__name__ else 5
            print(f"Thử lại sau {wait}s: {type(error).__name__}", flush=True)
            time.sleep(wait)


def shard_name(index):
    return f"data/dataset_{index:03d}.parquet"


def fetch_shard(index):
    local = EYE_RAW_DIR / shard_name(index)
    if local.exists() and local.stat().st_size > 0:
        return str(local)
    return with_retry(lambda: hf_hub_download(EYE_REPO, shard_name(index), repo_type="dataset", local_dir=str(EYE_RAW_DIR)))


def shard_labels(index):
    table = pq.read_table(fetch_shard(index), columns=["Label"])
    return set(table.column("Label").to_pylist())


def find_boundary():
    low, high = 1, TOTAL_EYE_SHARDS
    while high - low > 1:
        middle = (low + high) // 2
        labels = shard_labels(middle)
        if labels == {"closed_eyes"}:
            low = middle
        else:
            high = middle
    return low, high


def download_eye(shards_per_class):
    ensure_dirs()
    last_closed, first_open = find_boundary()
    boundary_labels = {"last_closed": sorted(shard_labels(last_closed)), "first_open": sorted(shard_labels(first_open))}
    rng = np.random.default_rng(SEED)
    closed_pool = np.arange(1, last_closed)
    open_pool = np.arange(first_open + 1, TOTAL_EYE_SHARDS)
    closed_pick = sorted(rng.choice(closed_pool, size=shards_per_class, replace=False).tolist())
    open_pick = sorted(rng.choice(open_pool, size=shards_per_class, replace=False).tolist())
    images_dir = EYE_RAW_DIR / "images"
    records = []
    label_counts = {}
    for index in closed_pick + open_pick:
        table = pq.read_table(fetch_shard(index))
        ids = table.column("Image_id").to_pylist()
        labels = table.column("Label").to_pylist()
        blobs = table.column("Image_data").to_pylist()
        for image_id, label, blob in zip(ids, labels, blobs):
            label_counts[label] = label_counts.get(label, 0) + 1
            data = blob["file"]
            extension = "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
            target_dir = images_dir / label
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"{image_id}.{extension}"
            if not target.exists():
                target.write_bytes(data)
            records.append({"image_id": int(image_id), "label": label, "shard": int(index), "path": str(target.relative_to(EYE_RAW_DIR)).replace("\\", "/")})
    summary = {
        "repo": EYE_REPO,
        "total_shards": TOTAL_EYE_SHARDS,
        "rows_per_shard": 100,
        "last_closed_shard": int(last_closed),
        "first_open_shard": int(first_open),
        "boundary_labels": boundary_labels,
        "shards_per_class": shards_per_class,
        "closed_shards": closed_pick,
        "open_shards": open_pick,
        "label_counts": label_counts,
        "images": len(records),
    }
    with open(EYE_RAW_DIR / "selection.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(EYE_RAW_DIR / "records.json", "w", encoding="utf-8") as handle:
        json.dump(records, handle)
    print(json.dumps({key: value for key, value in summary.items() if not key.endswith("_shards")}, ensure_ascii=False))


def download_file(url, target, expected_size):
    if target.exists() and target.stat().st_size == expected_size:
        return
    partial = target.with_suffix(target.suffix + ".part")

    def attempt():
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with open(partial, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    handle.write(chunk)
        if partial.stat().st_size != expected_size:
            raise IOError(f"Kích thước không khớp: {partial}")
        partial.replace(target)

    with_retry(attempt)


def download_yawn():
    ensure_dirs()
    listing = with_retry(lambda: requests.get(YAWN_PARQUET_API, timeout=60).json())
    parquet_dir = YAWN_RAW_DIR / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    counts = {name: 0 for name in YAWN_LABEL_NAMES}
    for item in listing["parquet_files"]:
        target = parquet_dir / item["filename"]
        download_file(item["url"], target, item["size"])
        print(f"Đã tải {item['filename']}", flush=True)
        parquet = pq.ParquetFile(target)
        for batch in parquet.iter_batches(batch_size=200):
            images = batch.column("image").to_pylist()
            labels = batch.column("label").to_pylist()
            for image, label in zip(images, labels):
                name = YAWN_LABEL_NAMES[label]
                filename = image["path"].replace("\\", "/").split("/")[-1]
                out_dir = YAWN_RAW_DIR / "images" / name
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / filename
                if not out_path.exists() or out_path.stat().st_size != len(image["bytes"]):
                    out_path.write_bytes(image["bytes"])
                counts[name] += 1
    with open(YAWN_RAW_DIR / "selection.json", "w", encoding="utf-8") as handle:
        json.dump({"repo": YAWN_REPO, "source": "refs/convert/parquet", "files": listing["parquet_files"], "counts": counts}, handle, ensure_ascii=False, indent=2)
    print(json.dumps(counts))


def download_mrl():
    import zipfile

    MRL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = MRL_RAW_DIR / "mrlEyes_2018_01.zip"
    download_file(MRL_URL, archive, MRL_SIZE)
    extract_dir = MRL_RAW_DIR / "images"
    if not any(extract_dir.rglob("*.png")) if extract_dir.exists() else True:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extract_dir)
    count = len(list(extract_dir.rglob("*.png")))
    print(json.dumps({"mrl_png": count}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["eye_state", "yawn", "mrl"], required=True)
    parser.add_argument("--shards-per-class", type=int, default=110)
    args = parser.parse_args()
    if args.task == "eye_state":
        download_eye(args.shards_per_class)
    elif args.task == "mrl":
        download_mrl()
    else:
        download_yawn()
