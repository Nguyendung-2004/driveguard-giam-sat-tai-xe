import argparse

from run_all import step

ARCHS = ["mobilenet_v3_small", "small_cnn", "resnet18", "efficientnet_b0"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    if not args.skip_build:
        step(["build_eye_v2.py", "--workers", "6"])
    if not args.skip_train:
        for arch in ARCHS:
            step(["train_eye_v2.py", "--arch", arch, "--batch-size", "256"])
    step(["export_eval_eye_v2.py", "--force", "--publish"])
    step(["eval_gaze_down.py", "--per-bin", "700"])
    step(["verify_eye_v2.py"])


if __name__ == "__main__":
    main()
