import sys
from pathlib import Path

from huggingface_hub import snapshot_download

AI_ROOT = Path(__file__).resolve().parents[2]
TARGET = AI_ROOT / "data" / "raw" / "det_bigamma"
REPOS = [
    "bigamma/Driver_Videos_Phone-Device_Distraction",
    "bigamma/In_Cabin_Behavior_Driver_safe_drive",
    "bigamma/In_Cabin_Human_Behavior_Video",
    "bigamma/Yawning_due_to_fatigue_while_driving_inside_the_car",
]


def main():
    for repo in REPOS:
        local = TARGET / repo.split("/")[1]
        snapshot_download(repo, repo_type="dataset", local_dir=str(local), max_workers=4)
        print(f"Xong {repo}", flush=True)
    print("Hoàn tất tải bigamma", flush=True)


if __name__ == "__main__":
    sys.exit(main())
