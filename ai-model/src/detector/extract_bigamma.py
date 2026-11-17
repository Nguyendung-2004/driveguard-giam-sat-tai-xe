import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RAW

SOURCE = RAW / "det_bigamma"
FRAMES = SOURCE / "frames"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=float, default=1.0)
    args = parser.parse_args()
    videos = sorted(p for p in SOURCE.rglob("*.mp4") if "frames" not in p.parts)
    total = 0
    for video in videos:
        dataset = video.relative_to(SOURCE).parts[0]
        output_dir = FRAMES / dataset
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{video.parent.name}_{video.stem}"
        if any(output_dir.glob(f"{stem}_f*.jpg")):
            total += len(list(output_dir.glob(f"{stem}_f*.jpg")))
            continue
        pattern = str(output_dir / f"{stem}_f%02d.jpg")
        command = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={args.fps},scale=1280:-2", "-q:v", "2", pattern]
        subprocess.run(command, check=True)
        total += len(list(output_dir.glob(f"{stem}_f*.jpg")))
    print(f"Đã có {total} khung từ {len(videos)} video", flush=True)


if __name__ == "__main__":
    sys.exit(main())
