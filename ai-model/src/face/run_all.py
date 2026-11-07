import argparse
import subprocess
import sys
import time

from paths import FACE_DIR

ARCHS = ["small_cnn", "mobilenet_v3_small", "resnet18", "efficientnet_b0"]


def step(arguments):
    command = [sys.executable, *arguments]
    print(f"\n==> {' '.join(arguments)}", flush=True)
    started = time.time()
    completed = subprocess.run(command, cwd=str(FACE_DIR))
    if completed.returncode != 0:
        raise SystemExit(f"Bước thất bại ({completed.returncode}): {' '.join(arguments)}")
    print(f"<== xong sau {time.time() - started:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-mrl", action="store_true")
    args = parser.parse_args()
    if not args.skip_download:
        step(["download_data.py", "--task", "eye_state", "--shards-per-class", "110"])
        step(["download_data.py", "--task", "yawn"])
        if not args.skip_mrl:
            step(["download_data.py", "--task", "mrl"])
    if not args.skip_crops:
        step(["build_crops.py", "--task", "eye_state", "--no-source-groups", "--phash-threshold", "10"])
        step(["build_crops.py", "--task", "yawn", "--phash-threshold", "10"])
    if not args.skip_train:
        for arch in ARCHS:
            step(["train.py", "--task", "eye_state", "--crop", "eye", "--arch", arch, "--batch-size", "256"])
        for crop in ("mouth", "face"):
            for arch in ARCHS:
                step(["train.py", "--task", "yawn", "--crop", crop, "--arch", arch, "--batch-size", "128"])
    step(["export_eval.py", "--task", "eye_state", "--crops", "eye", "--force"])
    step(["export_eval.py", "--task", "yawn", "--crops", "mouth", "face", "--force"])
    step(["approach_compare.py", "--task", "eye_state"])
    step(["approach_compare.py", "--task", "yawn"])
    if not args.skip_mrl:
        step(["evaluate_mrl.py"])
    step(["make_demo.py", "--task", "eye_state", "--per-class", "25"])
    step(["make_demo.py", "--task", "yawn", "--per-class", "25"])
    step(["verify_specs.py"])


if __name__ == "__main__":
    main()
