import re

import numpy as np

from common import task_dir
from paths import AI_MODEL_DIR, MRL_RAW_DIR, PROCESSED_DIR, RAW_DIR

V2_DIR = PROCESSED_DIR / "eye_state_v2"
CACHE_DIR = V2_DIR / "cache"
EZRA_REPO = "Ezra23/eye_closed_data"
EZRA_RAW_DIR = RAW_DIR / "ezra23_eye_closed"
MPII_RAW_DIR = RAW_DIR / "mpiigaze"
MRL_IMAGES_DIR = MRL_RAW_DIR / "images" / "mrlEyes_2018_01"
V1_ARCHIVE_DIR = AI_MODEL_DIR / "models" / "_archive"

SOURCES = ["coe", "mrl", "ezra"]
SOURCE_LABELS = {
    "coe": "closed-open-eyes (ảnh AI, cắt FaceMesh)",
    "mrl": "MRL Eye (hồng ngoại thật, người chưa thấy)",
    "ezra": "Ezra23/eye_closed_data (ảnh thật)",
}
SOURCE_SHORT = {"coe": "closed-open-eyes", "mrl": "MRL (IR thật)", "ezra": "Ezra23"}
VAL_WEIGHTS = {"coe": 0.35, "mrl": 0.45, "ezra": 0.20}
TRAIN_MIX = {"coe": 0.40, "mrl": 0.45, "ezra": 0.15}
SPLITS = ("train", "val", "test")


def parse_mrl_name(name):
    parts = name.split("_")
    return {
        "subject": parts[0],
        "gender": int(parts[2]),
        "glasses": int(parts[3]),
        "eye_state": int(parts[4]),
        "reflections": int(parts[5]),
        "lighting": int(parts[6]),
        "sensor": parts[7],
    }


def ezra_base(name):
    return re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", name)


def cache_path(source, split):
    return CACHE_DIR / f"{source}_{split}_64x64.npz"


def load_source_split(source, split):
    if source == "coe":
        from data_arrays import load_split_arrays

        data = load_split_arrays("eye_state", "eye", split)
        return {
            "x": data["x"],
            "image_index": data["image_index"],
            "labels": data["labels"],
            "uids": data["uids"],
        }
    data = np.load(cache_path(source, split), allow_pickle=True)
    payload = {key: data[key] for key in data.files}
    payload["image_index"] = np.arange(len(payload["labels"]), dtype=np.int64)
    return payload


def coe_manifest_dir():
    return task_dir("eye_state")
