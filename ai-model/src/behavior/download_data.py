import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

AI_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = AI_ROOT / "data" / "raw"

SOURCES = {
    "qode": ("QoDe-5G/qode-driver-behaviors", ["data/*.parquet", "README.md"]),
}


def download(name):
    repo_id, patterns = SOURCES[name]
    target = RAW_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải {repo_id} -> {target}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=patterns,
        max_workers=8,
    )
    print(f"Hoàn tất {name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=list(SOURCES))
    args = parser.parse_args()
    for name in args.names:
        download(name)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    sys.exit(main())
