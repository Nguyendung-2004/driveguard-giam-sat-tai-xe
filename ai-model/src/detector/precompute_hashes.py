import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RAW
from prepare_dataset import compute_hashes
from run_pseudo import source_images


def main():
    paths = []
    for source in ["kien", "anyway", "manuka_phone", "manuka_neg", "vibrant", "smoking_web", "bigamma"]:
        images = source_images(source)
        print(f"{source}: {len(images)} ảnh", flush=True)
        paths += [str(p.relative_to(RAW)).replace("\\", "/") for p in images]
    compute_hashes(sorted(set(paths)))
    print("Hoàn tất tính hash", flush=True)


if __name__ == "__main__":
    sys.exit(main())
