import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

AI_ROOT = Path(__file__).resolve().parents[2]
RAW = AI_ROOT / "data" / "raw"


def retry(action, attempts=8):
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:
            wait = min(60 * (attempt + 1), 300)
            print(f"  lỗi {type(error).__name__}: {str(error)[:160]} — thử lại sau {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Hết số lần thử")


def fetch_anywaylabs():
    target = RAW / "det_anywaylabs"
    done_flag = target / "_done.json"
    if done_flag.exists():
        print("anywaylabs đã có", flush=True)
        return
    images_dir = target / "images"
    labels_dir = target / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq

    repo = "anywaylabs/synthetic-driver-monitoring-detection"
    for filename in ["metadata_train.jsonl", "data.yaml", "README.md"]:
        path = retry(lambda: hf_hub_download(repo, filename, repo_type="dataset"))
        (target / filename).write_bytes(Path(path).read_bytes())
    total = 0
    for index in range(4):
        name = f"default/train/{index:04d}.parquet"
        path = retry(lambda: hf_hub_download(repo, name, repo_type="dataset", revision="refs/convert/parquet"))
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            label_file = Path(row["label_file"]).name
            stem = Path(label_file).stem
            image_bytes = row["image"]["bytes"]
            (images_dir / f"{stem}.png").write_bytes(image_bytes)
            objects = json.loads(row["objects"]) if isinstance(row["objects"], str) else row["objects"]
            lines = []
            for box, category in zip(objects["bbox"], objects["category"]):
                lines.append(f"{int(category)} " + " ".join(f"{float(v):.6f}" for v in box))
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            total += 1
        print(f"anywaylabs parquet {index}: {len(rows)} dòng", flush=True)
    done_flag.write_text(json.dumps({"images": total}), encoding="utf-8")
    print(f"anywaylabs xong: {total} ảnh", flush=True)


def fetch_zip(repo, filename, folder):
    target = RAW / folder
    done_flag = target / "_done.json"
    if done_flag.exists():
        print(f"{repo} đã có", flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    path = retry(lambda: hf_hub_download(repo, filename, repo_type="dataset"))
    count = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir() or info.filename.startswith("__MACOSX") or "/._" in info.filename:
                continue
            output = target / info.filename
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(info))
            count += 1
    done_flag.write_text(json.dumps({"files": count, "source": f"{repo}/{filename}"}), encoding="utf-8")
    print(f"{repo} xong: {count} file", flush=True)


def fetch_snapshot(repo, folder):
    target = RAW / folder
    done_flag = target / "_done.json"
    if done_flag.exists():
        print(f"{repo} đã có", flush=True)
        return
    retry(lambda: snapshot_download(repo, repo_type="dataset", local_dir=str(target), max_workers=4))
    done_flag.write_text(json.dumps({"source": repo}), encoding="utf-8")
    print(f"{repo} xong", flush=True)


def fetch_vibrant():
    target = RAW / "det_vibrant"
    done_flag = target / "_done.json"
    if done_flag.exists():
        print("vibrant đã có", flush=True)
        return
    import pyarrow.parquet as pq

    repo = "vibrantturtle/phone-detection-data"
    counts = {}
    for split in ["train", "validation", "test"]:
        name = f"default/{split}/0000.parquet"
        path = retry(lambda: hf_hub_download(repo, name, repo_type="dataset", revision="refs/convert/parquet"))
        parquet = pq.ParquetFile(path)
        output_dir = target / "images" / split
        output_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for batch in parquet.iter_batches(batch_size=256, columns=["image"]):
            for row in batch.column("image").to_pylist():
                filename = Path(row["path"] or f"{split}_{written:06d}.jpg").name
                (output_dir / filename).write_bytes(row["bytes"])
                written += 1
        counts[split] = written
        print(f"vibrant {split}: {written} ảnh", flush=True)
    done_flag.write_text(json.dumps({"images": counts, "source": f"{repo} (refs/convert/parquet, thư mục dashcam_phone)"}), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="*", default=["anywaylabs", "phone_harsh", "phone_mahek", "dms_kien", "manuka"])
    args = parser.parse_args()
    actions = {
        "anywaylabs": fetch_anywaylabs,
        "phone_harsh": lambda: fetch_snapshot("harshdadiya-wappnet/phone_detection", "det_phone_harsh"),
        "phone_mahek": lambda: fetch_zip("MahekDharod/cellphone-detection-dataset", "annotated_data.zip", "det_phone_mahek"),
        "dms_kien": lambda: fetch_zip("KienNgyuen/DMS_dataset", "dataset.zip", "det_dms_kien"),
        "manuka": lambda: fetch_zip("Manuka0329/driver-behavior-dataset", "dataset.zip", "det_manuka"),
        "vibrant": fetch_vibrant,
    }
    for source in args.sources:
        print(f"== {source}", flush=True)
        actions[source]()
    print("Hoàn tất tải", flush=True)


if __name__ == "__main__":
    sys.exit(main())
