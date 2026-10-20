import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

EDGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EDGE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd

from dgcore.constants import EVENT_TYPES, default_settings_values

AI_ROOT = PROJECT_ROOT / "ai-model"
DEMO_DIR = AI_ROOT / "data" / "demo"
PROCESSED_DIR = AI_ROOT / "data" / "processed"
OUTPUT_DIR = EDGE_ROOT / "data" / "demo"
FPS = 15
WIDTH = 640
HEIGHT = 480
PAD_COLOR = (28, 28, 28)
SEED = 42

BEHAVIOR_CLASSES = {
    "c0": "safe_driving",
    "c1": "texting_right",
    "c2": "phone_right",
    "c3": "texting_left",
    "c4": "phone_left",
    "c6": "drinking",
    "c7": "reaching_behind",
}


def letterbox(image):
    height, width = image.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    canvas = np.full((HEIGHT, WIDTH, 3), PAD_COLOR, dtype=np.uint8)
    top = (HEIGHT - new_height) // 2
    left = (WIDTH - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Không đọc được ảnh {path}")
    return image


def load_manifest(name):
    manifest = pd.read_csv(PROCESSED_DIR / name / "manifest.csv")
    test = manifest[(manifest["split"] == "test") & (manifest["face_detected"] == 1)].copy()
    demo = json.loads((DEMO_DIR / name / "demo_manifest.json").read_text(encoding="utf-8"))
    demo_uids = {item["uid"] for item in demo["images"]}
    test["in_demo"] = test["uid"].isin(demo_uids)
    test["path"] = test["raw_path"].map(lambda raw: str(AI_ROOT / raw))
    return test


def ordered_pool(frame, limit, rng):
    frame = frame.sort_values(["in_demo", "uid"], ascending=[False, True])
    demo = frame[frame["in_demo"]]
    rest = frame[~frame["in_demo"]]
    demo_rows = demo.to_dict("records")
    rest_rows = rest.to_dict("records")
    rng.shuffle(demo_rows)
    rng.shuffle(rest_rows)
    rows = (demo_rows + rest_rows)[:limit]
    return [
        {
            "path": row["path"],
            "uid": row["uid"],
            "label": row["label"],
            "from_demo": bool(row["in_demo"]),
            "static_yaw": round(float(row["yaw"]), 2),
            "static_pitch": round(float(row["pitch"]), 2),
            "static_ear": round(float(row["ear"]), 3),
            "static_mar": round(float(row["mar"]), 3),
        }
        for row in rows
    ]


def face_pools(rng):
    eye = load_manifest("eye_state")
    yawn = load_manifest("yawn")
    normal_eye = eye[(eye["label"] == "open") & (eye["ear"] >= 0.27) & (eye["mar"] < 0.08) & (eye["yaw"].abs() < 7) & eye["pitch"].between(0, 9)]
    normal_yawn = yawn[(yawn["label"] == "no_yawn") & (yawn["ear"] >= 0.27) & (yawn["mar"] < 0.08) & (yawn["yaw"].abs() < 7) & yawn["pitch"].between(0, 9)]
    closed = eye[(eye["label"] == "closed") & (eye["ear"] < 0.08) & (eye["mar"] < 0.1) & (eye["yaw"].abs() < 8) & eye["pitch"].between(-4, 10)]
    yawning = yawn[(yawn["label"] == "yawn") & (yawn["mar"] >= 0.8) & (yawn["ear"] >= 0.2) & (yawn["yaw"].abs() < 10) & yawn["pitch"].between(-10, 10)]
    turned = eye[(eye["label"] == "open") & (eye["yaw"].abs() >= 38) & (eye["ear"] >= 0.2) & (eye["mar"] < 0.15) & (eye["pitch"].abs() < 12)]
    turned_yawn = yawn[(yawn["label"] == "no_yawn") & (yawn["yaw"].abs() >= 38) & (yawn["ear"] >= 0.2) & (yawn["mar"] < 0.15) & (yawn["pitch"].abs() < 15)]
    normal_rows = ordered_pool(normal_eye, 20, rng) + ordered_pool(normal_yawn, 20, rng)
    rng.shuffle(normal_rows)
    return {
        "normal_face": normal_rows,
        "eyes_closed": ordered_pool(closed, 10, rng),
        "yawn": ordered_pool(yawning, 8, rng),
        "head_turned": ordered_pool(pd.concat([turned, turned_yawn]), 10, rng),
    }


def folder_pool(relative, rng, label):
    directory = DEMO_DIR / relative
    files = sorted(path for path in directory.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng.shuffle(files)
    return [{"path": str(path), "uid": path.stem, "label": label, "from_demo": True} for path in files]


class Cycler:
    def __init__(self, items):
        self.items = list(items)
        self.cursor = 0

    def take(self, count):
        chosen = []
        for _ in range(count):
            chosen.append(self.items[self.cursor % len(self.items)])
            self.cursor += 1
        return chosen


def build_plan(rng):
    faces = face_pools(rng)
    normal = Cycler(faces["normal_face"])
    closed = Cycler(faces["eyes_closed"])
    yawn = Cycler(faces["yawn"])
    turned = Cycler(faces["head_turned"])
    safe = Cycler(folder_pool("behavior/c0", rng, "safe_driving"))
    phone_items = []
    for folder in ("c1", "c2", "c3", "c4"):
        phone_items.extend(folder_pool(f"behavior/{folder}", rng, BEHAVIOR_CLASSES[folder]))
    rng.shuffle(phone_items)
    phone = Cycler(phone_items)
    drinking = Cycler(folder_pool("behavior/c6", rng, "drinking"))
    reaching = Cycler(folder_pool("behavior/c7", rng, "reaching_behind"))
    smoking = Cycler(folder_pool("smoking/smoking", rng, "smoking"))

    face_hold = 1.0
    behavior_hold = 0.5
    segments = []

    def add(name, kind, seconds, cycler, hold, expected_event=None, expected_level=None, note=None):
        frames = int(round(seconds * FPS))
        hold_frames = max(1, int(round(hold * FPS)))
        count = -(-frames // hold_frames)
        segments.append(
            {
                "name": name,
                "kind": kind,
                "seconds": seconds,
                "frames": frames,
                "hold_frames": hold_frames,
                "hold_seconds": round(hold_frames / FPS, 4),
                "images": cycler.take(count),
                "expected_event": expected_event,
                "expected_level": expected_level,
                "note": note,
            }
        )

    add("normal_face_calibration", "face_normal", 10.0, normal, face_hold, note="Mắt mở, miệng khép, nhìn thẳng; 3 giây đầu là hiệu chỉnh tư thế trung tính")
    add("eyes_closed", "behavior", 5.0, closed, face_hold, "drowsiness", 3, "Nhắm mắt liên tục 5 giây")
    add("normal_face_after_eyes", "face_normal", 6.0, normal, face_hold)
    for index in range(4):
        add(f"yawn_{index + 1}", "behavior", 2.0, yawn, 2.0, "yawning", 1 if index < 3 else 2, "Một lần ngáp 2 giây")
        add(f"yawn_gap_{index + 1}", "face_normal", 4.0, normal, face_hold)
    add("head_turned", "behavior", 7.0, turned, face_hold, "head_turned", 3, "Quay mặt ngang |yaw| ≥ 38° trong 7 giây")
    add("normal_face_before_behavior", "face_normal", 4.0, normal, face_hold)
    add("behavior_safe_1", "behavior_normal", 5.0, safe, behavior_hold, note="Ảnh State Farm lớp c0 lái xe an toàn (camera đặt bên hông)")
    add("phone_usage", "behavior", 6.0, phone, behavior_hold, "phone_usage", 3, "Ảnh State Farm lớp c1–c4")
    add("behavior_safe_2", "behavior_normal", 4.0, safe, behavior_hold)
    add("drinking", "behavior", 5.0, drinking, behavior_hold, "drinking", 1, "Ảnh State Farm lớp c6")
    add("behavior_safe_3", "behavior_normal", 4.0, safe, behavior_hold)
    add("reaching_behind", "behavior", 7.0, reaching, behavior_hold, "hands_off_wheel", 3, "Ảnh State Farm lớp c7 với tay ra sau")
    add("behavior_safe_4", "behavior_normal", 4.0, safe, behavior_hold)
    add("smoking", "behavior", 5.0, smoking, face_hold, "smoking", 1, "Ảnh web lớp smoking, cắt vùng face_wide")
    add("normal_face_end", "face_normal", 6.0, normal, face_hold)
    return segments


def write_video(segments, video_path):
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Không tạo được video {video_path}")
    frame_index = 0
    cache = {}
    try:
        for segment in segments:
            segment["start_frame"] = frame_index
            segment["start_seconds"] = round(frame_index / FPS, 4)
            remaining = segment["frames"]
            for image in segment["images"]:
                path = image["path"]
                if path not in cache:
                    cache[path] = letterbox(read_image(path))
                for _ in range(min(segment["hold_frames"], remaining)):
                    writer.write(cache[path])
                    frame_index += 1
                    remaining -= 1
            segment["end_frame"] = frame_index
            segment["end_seconds"] = round(frame_index / FPS, 4)
    finally:
        writer.release()
    return frame_index


def relative_path(path):
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def behavior_episodes(segments):
    episodes = []
    yawn_segments = [segment for segment in segments if segment["expected_event"] == "yawning"]
    for segment in segments:
        if segment["kind"] != "behavior" or segment["expected_event"] == "yawning":
            continue
        episodes.append(
            {
                "name": segment["name"],
                "event_type": segment["expected_event"],
                "event_label": EVENT_TYPES[segment["expected_event"]],
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
                "expected_max_level": segment["expected_level"],
            }
        )
    if yawn_segments:
        episodes.append(
            {
                "name": "yawning_series",
                "event_type": "yawning",
                "event_label": EVENT_TYPES["yawning"],
                "start_seconds": yawn_segments[0]["start_seconds"],
                "end_seconds": yawn_segments[-1]["end_seconds"],
                "expected_max_level": 2,
                "yawns": [{"start_seconds": item["start_seconds"], "end_seconds": item["end_seconds"]} for item in yawn_segments],
            }
        )
    return sorted(episodes, key=lambda item: item["start_seconds"])


def design_minimum_seconds():
    settings = default_settings_values()
    return {
        "drowsiness": {"level": 2, "seconds": settings["eye_closed_seconds_level2"], "rule": "eye_closed_seconds_level2 (nhắm mắt liên tục)"},
        "yawning": {"level": 1, "seconds": settings["yawn_min_seconds"] * settings["yawn_count_level1"] + settings["episode_gap_tolerance_seconds"], "rule": "yawn_count_level1 × yawn_min_seconds + episode_gap_tolerance_seconds (lần ngáp chỉ được đếm khi đợt há miệng kết thúc); thực tế tính từ đầu chuỗi phụ thuộc khoảng cách giữa hai lần ngáp"},
        "head_turned": {"level": 1, "seconds": settings["head_turn_seconds_level1"], "rule": "head_turn_seconds_level1"},
        "phone_usage": {"level": 2, "seconds": settings["phone_seconds_level2"], "rule": "phone_seconds_level2 (không có mức 1)"},
        "drinking": {"level": 1, "seconds": settings["drinking_seconds_level1"], "rule": "drinking_seconds_level1"},
        "hands_off_wheel": {"level": 2, "seconds": settings["hands_off_seconds_level2"], "rule": "hands_off_seconds_level2 (không có mức 1)"},
        "smoking": {"level": 1, "seconds": settings["smoking_seconds_level1"], "rule": "smoking_seconds_level1"},
        "no_face": {"level": 1, "seconds": settings["no_face_seconds_level1"], "rule": "no_face_seconds_level1"},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dựng video kịch bản DriveGuard có mốc thời gian đã biết từ ảnh tập test")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    rng = random.Random(SEED)
    segments = build_plan(rng)
    video_path = output_dir / "scenario.mp4"
    total_frames = write_video(segments, video_path)
    capture = cv2.VideoCapture(str(video_path))
    readable_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    for segment in segments:
        for image in segment["images"]:
            image["path"] = relative_path(image["path"])
    report = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "video": relative_path(video_path),
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "total_frames": total_frames,
        "readable_frames": readable_frames,
        "duration_seconds": round(total_frames / FPS, 3),
        "seed": SEED,
        "time_base": "Giây mô phỏng = chỉ số khung / 15 (edge client dùng đúng quy ước này với nguồn video)",
        "limitations": [
            "Video ghép từ ảnh tĩnh của nhiều nguồn khác nhau, không phải video lái xe thật: mỗi ảnh được lặp lại để đủ thời lượng, danh tính người thay đổi giữa các ảnh.",
            "Ảnh khuôn mặt (MichalMlodawski/closed-open-eyes, c3rl/yawning-people) là ảnh sinh bằng AI chụp chính diện cận mặt; ảnh hành vi State Farm chụp từ camera đặt bên hông xe, góc nhìn và kích thước khuôn mặt khác hẳn.",
            "Ảnh khuôn mặt và State Farm được đặt vào khung 640×480; ảnh vuông 512×512 được thu nhỏ còn 480×480 và thêm viền tối hai bên.",
            "Mô hình hành vi (full_frame) vẫn chạy trên các đoạn cận mặt và mô hình khuôn mặt chạy trên ảnh State Farm khi Face Mesh tìm thấy mặt — đây là các tổ hợp không có trong dữ liệu huấn luyện.",
            "Ảnh quay mặt, ảnh nhắm mắt và ảnh ngáp được lọc thêm theo EAR/MAR/yaw/pitch đo ở chế độ ảnh tĩnh (static_image_mode=True) trong manifest; Face Mesh chế độ video trong edge client có thể cho giá trị khác đôi chút.",
            "Ảnh mặt ưu tiên lấy từ ai-model/data/demo; khi bộ demo không đủ ảnh thỏa điều kiện (đặc biệt ảnh quay mặt ≥ 38°) thì bổ sung ảnh khác cùng tập test trong manifest, không dùng ảnh train/val.",
            "Không có đoạn 'không thấy mặt' riêng; các đoạn State Farm có thể làm Face Mesh mất mặt nên sự kiện no_face trong khối hành vi là hệ quả của góc camera, không phải hành vi trong kịch bản.",
        ],
        "design_minimum_latency": design_minimum_seconds(),
        "behaviors": behavior_episodes(segments),
        "segments": [
            {
                "name": segment["name"],
                "kind": segment["kind"],
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
                "start_frame": segment["start_frame"],
                "end_frame": segment["end_frame"],
                "hold_seconds": segment["hold_seconds"],
                "expected_event": segment["expected_event"],
                "expected_level": segment["expected_level"],
                "note": segment["note"],
                "images": segment["images"],
            }
            for segment in segments
        ],
    }
    (output_dir / "scenario.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {video_path} ({total_frames} khung, {total_frames / FPS:.1f} giây, OpenCV đọc được {readable_frames} khung)")
    for segment in segments:
        print(f"  {segment['start_seconds']:6.2f}–{segment['end_seconds']:6.2f}s  {segment['name']:<28} {len(segment['images'])} ảnh  {segment['expected_event'] or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
