import argparse
import csv
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RAW, SEED, save_json

ARCHIVE_DIR = Path(r"D:\DMD")
EXTRACT_DIR = ARCHIVE_DIR / "x"
OUT_DIR = RAW / "det_dmd"
FRAMES_DIR = OUT_DIR / "frames"
OBJECT_ACTIONS = {
    "driver_actions/phonecall_right": "phone",
    "driver_actions/phonecall_left": "phone",
    "driver_actions/texting_right": "phone",
    "driver_actions/texting_left": "phone",
    "driver_actions/drinking": "drink",
}
HARD_NEGATIVE_ACTIONS = {"driver_actions/hair_and_makeup", "driver_actions/reach_side", "driver_actions/radio", "driver_actions/talking_to_passenger"}
SAFE_ACTION = "driver_actions/safe_drive"
OBJECT_TYPES = {"cellphone": "phone", "bottle": "drink", "hair_comb": "hair_comb"}
STEP_OBJECT = 15
STEP_HARD = 45
STEP_SAFE = 90
JPEG_QUALITY = 92


def extract_archives():
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    for archive in sorted(ARCHIVE_DIR.glob("dmd-dataset-distraction-*.tar.gz")):
        marker = EXTRACT_DIR / f".{archive.name}.done"
        if marker.exists():
            continue
        print(f"Giải nén {archive.name}", flush=True)
        with tarfile.open(archive) as handle:
            handle.extractall(EXTRACT_DIR, filter="data")
        marker.write_text("ok", encoding="utf-8")


def intervals_to_mask(intervals, total, shift=0):
    mask = np.zeros(total + 1, dtype=bool)
    for interval in intervals:
        start = max(0, int(interval["frame_start"]) - shift)
        end = min(total, int(interval["frame_end"]) - shift)
        if end >= start:
            mask[start:end + 1] = True
    return mask


def session_labels(annotation_path):
    openlabel = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
    face = openlabel["streams"]["face_camera"]["stream_properties"]
    total = int(face["total_frames"])
    shift = int(face.get("sync", {}).get("frame_shift", 0))
    actions = {}
    for action in openlabel["actions"].values():
        name = (action.get("type") or action.get("name") or "").strip()
        actions.setdefault(name, np.zeros(total + 1, dtype=bool))
        actions[name] |= intervals_to_mask(action["frame_intervals"], total, shift)
    objects = {}
    for item in openlabel.get("objects", {}).values():
        kind = OBJECT_TYPES.get(item.get("type"))
        if kind:
            objects.setdefault(kind, np.zeros(total + 1, dtype=bool))
            objects[kind] |= intervals_to_mask(item.get("frame_intervals", []), total, shift)
    return total, actions, objects


def frame_plan(total, actions, objects):
    plan = {}
    for index in range(total):
        active = [name for name, mask in actions.items() if mask[index] and name.startswith("driver_actions/")]
        present = sorted(kind for kind, mask in objects.items() if mask[index])
        object_action = next((name for name in active if name in OBJECT_ACTIONS), None)
        if object_action and index % STEP_OBJECT == 0:
            plan[index] = (object_action, present, "object")
        elif any(name in HARD_NEGATIVE_ACTIONS for name in active) and not set(present) & {"phone", "drink"} and index % STEP_HARD == 0:
            plan[index] = (next(name for name in active if name in HARD_NEGATIVE_ACTIONS), present, "hard_negative")
        elif active == [SAFE_ACTION] and not set(present) & {"phone", "drink"} and index % STEP_SAFE == 0:
            plan[index] = (SAFE_ACTION, present, "safe")
    return plan


def process_session(annotation_path, writer, stats):
    video_path = Path(str(annotation_path).replace("_rgb_ann_distraction.json", "_rgb_face.mp4"))
    if not video_path.exists():
        return
    parts = annotation_path.parts
    group, subject, session = parts[-4], parts[-3], parts[-2]
    total, actions, objects = session_labels(annotation_path)
    plan = frame_plan(total, actions, objects)
    capture = cv2.VideoCapture(str(video_path))
    index = -1
    target = FRAMES_DIR / f"{group}_{subject}"
    target.mkdir(parents=True, exist_ok=True)
    while plan:
        ok, frame = capture.read()
        if not ok:
            break
        index += 1
        if index not in plan:
            continue
        action, present, role = plan.pop(index)
        name = f"{group}_{subject}_{session}_{index:06d}.jpg"
        cv2.imwrite(str(target / name), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        writer.writerow({
            "path": str((target / name).relative_to(RAW)).replace("\\", "/"),
            "subject": f"{group}_{subject}",
            "session": session,
            "frame": index,
            "action": action,
            "role": role,
            "expected": OBJECT_ACTIONS.get(action, ""),
            "objects_in_scene": ";".join(present),
        })
        stats[f"{role}:{action}"] += 1
    capture.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()
    if not args.skip_extract:
        extract_archives()
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    annotations = sorted(EXTRACT_DIR.glob("dmd/*/*/s*/*_rgb_ann_distraction.json"))
    print(f"{len(annotations)} phiên có nhãn", flush=True)
    with open(OUT_DIR / "frames.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "subject", "session", "frame", "action", "role", "expected", "objects_in_scene"])
        writer.writeheader()
        for annotation in annotations:
            process_session(annotation, writer, stats)
            print(f"  {annotation.parent.relative_to(EXTRACT_DIR)}: tổng {sum(stats.values())} khung", flush=True)
    save_json(OUT_DIR / "summary.json", {
        "source": "DMD Distraction (Vicomtech, RGB, camera mặt rgb_face 1280×720), giấy phép CC BY-NC-ND 4.0, chỉ dùng học thuật",
        "sampling": {"object_actions_every_n": STEP_OBJECT, "hard_negative_every_n": STEP_HARD, "safe_drive_every_n": STEP_SAFE},
        "object_actions": OBJECT_ACTIONS,
        "hard_negative_actions": sorted(HARD_NEGATIVE_ACTIONS),
        "sessions": len(annotations),
        "counts": dict(stats),
        "seed": SEED,
    })
    print(json.dumps(dict(stats), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
