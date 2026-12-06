import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable


def run(arguments, env_extra=None):
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    env.setdefault("GLOG_minloglevel", "2")
    env.setdefault("USE_TF", "0")
    if env_extra:
        env.update(env_extra)
    command = [PYTHON, "-u", str(HERE / arguments[0])] + arguments[1:]
    print(">>", " ".join(command[2:]), flush=True)
    subprocess.run(command, check=True, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-pseudo", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--selected", default="")
    parser.add_argument("--selected-arch", default="")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--cache", default="disk", choices=["ram", "disk", "none"])
    args = parser.parse_args()
    schedule = ["--epochs", str(args.epochs), "--patience", str(args.patience), "--cache", args.cache]
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if not args.skip_download:
        run(["download_sources.py", "anywaylabs", "dms_kien", "manuka", "vibrant"])
        run(["download_bigamma.py"])
        run(["extract_bigamma.py"])
    if not args.skip_pseudo:
        run(["run_pseudo.py", "manuka_phone", "kien", "anyway", "manuka_neg", "vibrant", "smoking_web", "bigamma", "kien_quality", "--batch", "2"], offline)
        run(["pseudo_quality.py"])
        run(["pseudo_audit.py", "kien", "anyway", "vibrant", "smoking_web", "bigamma"])
    if not args.skip_prepare:
        run(["precompute_hashes.py"])
        run(["prepare_dataset.py"])
    if not args.skip_train:
        run(["train_candidates.py", "--models", "yolov8n", "yolo11n", "--batch", "16"] + schedule)
        run(["train_candidates.py", "--models", "yolo11s", "--batch", "12"] + schedule)
        run(["evaluate_detector.py", "--models", "yolov8n", "yolo11n", "yolo11s", "--full"])
    if not args.skip_export:
        if not args.selected:
            raise SystemExit("Cần --selected (tên run) và --selected-arch sau khi xem dms_objects_eval_raw.json")
        run(["make_report.py", "--selected", args.selected])
        run(["export_onnx.py", "--run", args.selected, "--arch", args.selected_arch or args.selected, "--conf", str(args.conf)])
    print("Hoàn tất toàn bộ", flush=True)


if __name__ == "__main__":
    sys.exit(main())
