import argparse
import json
import time
from multiprocessing import Pool

import cv2
import numpy as np

import paths
from common import write_json
from paths import PROCESSED_DIR, RAW_DIR

DMD_REPO = "nyvantran/drowsy_dataset"
DMD_DOWNLOAD_DIR = RAW_DIR / "dmd_drowsiness"
DMD_RAW_DIR = DMD_DOWNLOAD_DIR / "DMD" / "Drowsiness" / "dmd"
DMD_PATTERNS = ["DMD/Drowsiness/dmd/*/*/s5/*_rgb_face.mp4", "DMD/Drowsiness/dmd/*/*/s5/*_rgb_ann_drowsiness.json"]
EXPECTED_SESSIONS = 16
DMD_DIR = PROCESSED_DIR / "dmd"
DETECT_MAX_SIDE = 640
MOUTH_SIZE = 96
EYE_SIZE = 64
BACKGROUND_STEP = 3
YAWN_CODES = {"none": 0, "Yawning without hand": 1, "Yawning with hand": 2}
EYE_CODES = {"none": 0, "open": 1, "close": 2, "opening": 3, "closing": 4, "undefined": 5}


def find_sessions():
    sessions = []
    for annotation in sorted(DMD_RAW_DIR.glob("*/*/s5/*_rgb_ann_drowsiness.json")):
        video = annotation.with_name(annotation.name.replace("_rgb_ann_drowsiness.json", "_rgb_face.mp4"))
        if video.exists():
            sessions.append((annotation, video))
    return sessions


def download():
    from huggingface_hub import snapshot_download

    print(f"Tải DMD Drowsiness (16 video mặt + nhãn, khoảng 5,8 GB) từ HuggingFace {DMD_REPO} ...", flush=True)
    snapshot_download(DMD_REPO, repo_type="dataset", allow_patterns=DMD_PATTERNS, local_dir=str(DMD_DOWNLOAD_DIR), max_workers=4)


def frame_labels(annotation_path):
    openlabel = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
    total = int(openlabel["streams"]["face_camera"]["stream_properties"]["total_frames"])
    shift = int(openlabel["streams"]["face_camera"]["stream_properties"].get("sync", {}).get("frame_shift", 0))
    yawn = np.zeros(total + 1, dtype=np.int8)
    eye = np.zeros(total + 1, dtype=np.int8)
    for action in openlabel["actions"].values():
        group, _, value = (action.get("type") or action.get("name") or "").strip().partition("/")
        if group == "yawning" and value in YAWN_CODES:
            target, code = yawn, YAWN_CODES[value]
        elif group == "eyes_state" and value in EYE_CODES:
            target, code = eye, EYE_CODES[value]
        else:
            continue
        for interval in action["frame_intervals"]:
            start = max(0, int(interval["frame_start"]) - shift)
            end = min(total, int(interval["frame_end"]) - shift)
            if end >= start:
                target[start:end + 1] = code
    driver = next(iter(openlabel["objects"].values()))
    attributes = {}
    for kind in ("num", "text", "boolean"):
        for item in driver.get("object_data", {}).get(kind, []):
            attributes[item["name"]] = item["val"]
    return yawn, eye, attributes


def init_worker():
    paths.ensure_dirs()
    cv2.setNumThreads(1)


def process_session(job):
    from dgcore.face_geometry import FaceLandmarker, FaceObservation, crop_regions, extract_features, mouth_box

    annotation_path, video_path = job
    yawn, eye, attributes = frame_labels(annotation_path)
    parts = video_path.parts
    group, subject = parts[-4], parts[-3]
    session_id = video_path.name.replace("_rgb_face.mp4", "")
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    rows = {key: [] for key in ("frame", "yawn", "eye", "mar", "ear", "mouth_px", "yaw", "pitch")}
    mouths, eyes = [], []
    index = -1
    started = time.time()
    with FaceLandmarker(static_image_mode=False, max_num_faces=1) as landmarker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            if index >= len(yawn):
                break
            interesting = yawn[index] > 0 or eye[index] in (EYE_CODES["close"], EYE_CODES["closing"])
            if not interesting and index % BACKGROUND_STEP:
                continue
            height, width = frame.shape[:2]
            scale = min(1.0, DETECT_MAX_SIDE / max(height, width))
            small = cv2.resize(frame, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
            observation = landmarker.detect(small)
            if observation is None:
                continue
            points = observation.points / scale
            full = FaceObservation(points=points, image_width=width, image_height=height)
            features = extract_features(full)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mouth_crop = crop_regions(gray, full, "mouth")[0]
            eye_crops = crop_regions(gray, full, "eye")
            mouths.append(cv2.resize(mouth_crop, (MOUTH_SIZE, MOUTH_SIZE), interpolation=cv2.INTER_AREA))
            eyes.append(np.stack([cv2.resize(crop, (EYE_SIZE, EYE_SIZE), interpolation=cv2.INTER_AREA) for crop in eye_crops]))
            rows["frame"].append(index)
            rows["yawn"].append(int(yawn[index]))
            rows["eye"].append(int(eye[index]))
            rows["mar"].append(float(features["mar"]))
            rows["ear"].append(float(features["ear"]))
            rows["mouth_px"].append(float(mouth_box(points)[2]))
            rows["yaw"].append(float(features["yaw"]))
            rows["pitch"].append(float(features["pitch"]))
    capture.release()
    DMD_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DMD_DIR / f"{session_id}.npz",
        mouth=np.stack(mouths).astype(np.uint8),
        eyes=np.stack(eyes).astype(np.uint8),
        **{key: np.asarray(values, dtype=np.int32 if key in ("frame", "yawn", "eye") else np.float32) for key, values in rows.items()},
    )
    return {
        "session": session_id,
        "group": group,
        "subject": f"{group}_{subject}",
        "fps": round(float(fps), 3),
        "frames_total": int(index + 1),
        "frames_with_face": len(rows["frame"]),
        "yawn_frames_labeled": {name: int((yawn == code).sum()) for name, code in YAWN_CODES.items() if code},
        "yawn_events": {name: int(np.sum(np.diff(np.concatenate([[0], (yawn == code).astype(np.int8), [0]])) == 1)) for name, code in YAWN_CODES.items() if code},
        "attributes": attributes,
        "seconds": round(time.time() - started, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    sessions = find_sessions()
    if len(sessions) < EXPECTED_SESSIONS:
        download()
        sessions = find_sessions()
    print(f"Tìm thấy {len(sessions)} phiên DMD có video mặt + nhãn", flush=True)
    summaries = []
    with Pool(args.workers, initializer=init_worker) as pool:
        for summary in pool.imap_unordered(process_session, sessions):
            summaries.append(summary)
            print(f"{summary['session']}: {summary['frames_with_face']}/{summary['frames_total']} khung có mặt, ngáp {summary['yawn_events']}, {summary['seconds']} s", flush=True)
    summaries.sort(key=lambda item: item["session"])
    write_json(DMD_DIR / "sessions.json", {
        "source": "DMD - Driver Monitoring Dataset (Vicomtech), phần Drowsiness s5, camera rgb_face Intel RealSense D415 1280×720; bản sao trên HuggingFace nyvantran/drowsy_dataset; giấy phép gốc CC BY-NC-ND 4.0 (chỉ dùng học thuật, phi thương mại, không phân phối bản sửa đổi)",
        "real_data": True,
        "sampling": f"mọi khung trong khoảng ngáp hoặc mắt nhắm/đang nhắm, các khung khác lấy 1/{BACKGROUND_STEP}",
        "detection": f"MediaPipe Face Mesh (dgcore.FaceLandmarker, chế độ video) trên khung thu nhỏ cạnh dài {DETECT_MAX_SIDE} px, landmark nhân lại theo tỷ lệ, vùng cắt bằng dgcore.face_geometry.crop_regions trên khung gốc giống edge client (--full-res-crops)",
        "yawn_codes": YAWN_CODES,
        "eye_codes": EYE_CODES,
        "sessions": summaries,
    })


if __name__ == "__main__":
    main()
