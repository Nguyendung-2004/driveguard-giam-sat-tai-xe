import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*arguments):
    command = [sys.executable, "-u", *arguments]
    print("$ " + " ".join(command), flush=True)
    environment = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", GLOG_minloglevel="2", PYTHONIOENCODING="utf-8")
    subprocess.run(command, cwd=HERE, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--tasks", nargs="*", default=["behavior", "smoking"])
    args = parser.parse_args()
    if not args.skip_download:
        run("fetch_statefarm.py")
        run("download_data.py", "qode")
        run("fetch_smoking.py")
    if not args.skip_prepare:
        run("analyze_qode.py")
        if "behavior" in args.tasks:
            run("prepare_behavior.py")
        if "smoking" in args.tasks:
            run("prepare_smoking.py")
            run("smoking_ood.py", "build")
    for task in args.tasks:
        if not args.skip_train:
            run("train_candidates.py", task, *(["--force"] if args.force_train else []))
        if task == "smoking":
            run("smoking_ood.py", "evaluate")
        run("finalize.py", task)
        if task == "behavior":
            run("record_qode_decision.py")
    run("verify_specs.py", *args.tasks)


if __name__ == "__main__":
    main()
