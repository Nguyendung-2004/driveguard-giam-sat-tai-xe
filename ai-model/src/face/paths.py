import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

FACE_DIR = Path(__file__).resolve().parent
AI_MODEL_DIR = FACE_DIR.parent.parent
PROJECT_DIR = AI_MODEL_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_DIR = AI_MODEL_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DEMO_DIR = DATA_DIR / "demo"
MODELS_DIR = AI_MODEL_DIR / "models"
REPORTS_DIR = AI_MODEL_DIR / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"

EYE_REPO = "MichalMlodawski/closed-open-eyes"
YAWN_REPO = "c3rl/yawning-people"
EYE_RAW_DIR = RAW_DIR / "closed_open_eyes"
YAWN_RAW_DIR = RAW_DIR / "yawning_people"
MRL_RAW_DIR = RAW_DIR / "mrl_eye"

SEED = 20260914

TASKS = {
    "eye_state": {
        "classes": ["closed", "open"],
        "class_to_signal": {"closed": "eye_closed"},
        "run_every_n_frames": 1,
        "dataset": "MichalMlodawski/closed-open-eyes (HuggingFace)",
        "crops": {"eye": {"input_size": [64, 64], "color": "gray", "mean": [0.5], "std": [0.5]}},
        "default_crop": "eye",
    },
    "yawn": {
        "classes": ["no_yawn", "yawn"],
        "class_to_signal": {"yawn": "yawn"},
        "run_every_n_frames": 2,
        "dataset": "c3rl/yawning-people (HuggingFace)",
        "crops": {
            "mouth": {"input_size": [96, 96], "color": "gray", "mean": [0.5], "std": [0.5]},
            "face": {"input_size": [112, 112], "color": "gray", "mean": [0.5], "std": [0.5]},
        },
        "default_crop": "mouth",
    },
}


def ensure_dirs():
    for directory in (RAW_DIR, PROCESSED_DIR, DEMO_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
