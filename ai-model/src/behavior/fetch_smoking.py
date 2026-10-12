import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

AI_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = AI_ROOT / "data" / "raw"
CONVERT = "refs/convert/parquet"

SOURCES = {
    "smoking_img_final": {
        "repo": "ccclllwww/smoking_img_final",
        "revision": CONVERT,
        "files": ["default/train/0000.parquet", "default/train/0001.parquet", "default/test/0000.parquet"],
    },
    "smoker_img_new": {
        "repo": "ccclllwww/smoker_img_new",
        "revision": CONVERT,
        "files": ["default/train/0000.parquet", "default/test/0000.parquet"],
    },
    "qode_smoker": {
        "repo": "QoDe-5G/qode-smoker-detection",
        "revision": None,
        "files": [f"data/train-0000{i}-of-00006.parquet" for i in range(6)],
    },
}


def label_names(schema):
    metadata = schema.metadata or {}
    info = json.loads(metadata.get(b"huggingface", b"{}").decode("utf-8"))
    names = info.get("info", {}).get("features", {}).get("label", {}).get("names")
    if not names:
        raise RuntimeError("Không đọc được tên nhãn")
    return names


def split_name(filename):
    parts = filename.split("/")
    if parts[0] == "default":
        return parts[1]
    return "train"


def fetch(name):
    source = SOURCES[name]
    target = RAW_DIR / name
    parquet_dir = target / "_parquet"
    counts = Counter()
    for filename in source["files"]:
        local = hf_hub_download(source["repo"], filename, repo_type="dataset", revision=source["revision"], local_dir=str(parquet_dir))
        split = split_name(filename)
        parquet = pq.ParquetFile(local)
        names = label_names(parquet.schema_arrow)
        stem = Path(filename).stem
        for group_index in range(parquet.num_row_groups):
            table = parquet.read_row_group(group_index, columns=["image", "label"])
            images = table.column("image").to_pylist()
            labels = table.column("label").to_pylist()
            for row_index, (item, label) in enumerate(zip(images, labels)):
                original = Path(item.get("path") or f"{stem}_{group_index}_{row_index}.jpg").name
                if name == "smoking_img_final":
                    output = target / "images" / split / names[label] / original
                else:
                    output = target / "images" / split / names[label] / f"{stem}_{group_index}_{row_index}__{original}"
                if not output.exists():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(item["bytes"])
                counts[(split, names[label])] += 1
        print(f"{name} {filename}: nhãn {names}", flush=True)
    for key, value in sorted(counts.items()):
        print(name, key, value, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=list(SOURCES))
    args = parser.parse_args()
    for name in args.names:
        fetch(name)


if __name__ == "__main__":
    sys.exit(main())
