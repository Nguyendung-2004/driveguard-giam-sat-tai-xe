import argparse
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import paths
from paths import AI_MODEL_DIR, PROCESSED_DIR, RAW_DIR

BIGAMMA_DIR = RAW_DIR / "bigamma"
BIGAMMA_MOVED_DIR = RAW_DIR / "det_bigamma"
YAWN_V2_DIR = PROCESSED_DIR / "yawn_v2"


def resolve_video(relative_video):
    path = AI_MODEL_DIR / relative_video
    if path.exists():
        return path
    normalized = relative_video.replace("\\", "/")
    prefix = "data/raw/bigamma/"
    if normalized.startswith(prefix):
        moved = BIGAMMA_MOVED_DIR / normalized[len(prefix):]
        if moved.exists():
            return moved
    return path
SOURCES = {
    "bigamma_yawn": ("Yawning_due_to_fatigue_while_driving_inside_the_car", 1),
    "bigamma_safe_drive": ("In_Cabin_Behavior_Driver_safe_drive", 6),
    "bigamma_phone": ("Driver_Videos_Phone-Device_Distraction", 6),
    "bigamma_behavior": ("In_Cabin_Human_Behavior_Video", 6),
}

_mesh = None


def init_worker():
    global _mesh
    import mediapipe as mp

    paths.ensure_dirs()
    cv2.setNumThreads(1)
    _mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2, refine_landmarks=True, min_detection_confidence=0.5)


def scan_video(job):
    from dgcore.face_geometry import FaceObservation, crop_regions, extract_features, face_box, mouth_box

    source, relative_video, step = job
    capture = cv2.VideoCapture(str(resolve_video(relative_video)))
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    video_id = relative_video.replace("\\", "/").split("/")[-2] + "_" + relative_video.replace("\\", "/").split("/")[-1][:-4]
    crops_root = YAWN_V2_DIR / "crops" / source / video_id
    crops_root.mkdir(parents=True, exist_ok=True)
    rows = []
    index = -1
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        index += 1
        if index % step:
            continue
        height, width = frame.shape[:2]
        result = _mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces = []
        for landmarks in result.multi_face_landmarks or []:
            points = np.array([(lm.x * width, lm.y * height, lm.z * width) for lm in landmarks.landmark], dtype=np.float32)
            faces.append(FaceObservation(points=points, image_width=width, image_height=height))
        faces.sort(key=lambda item: face_box(item.points)[0])
        base = {"source": source, "video": relative_video, "video_id": video_id, "frame": index, "time_s": round(index / fps, 4), "faces": len(faces)}
        if not faces:
            rows.append({**base, "face_rank_x": -1})
            continue
        for rank, observation in enumerate(faces):
            features = extract_features(observation)
            center_x, center_y, size = face_box(observation.points)
            crop = crop_regions(frame, observation, "mouth")[0]
            target = crops_root / f"{index:05d}_f{rank}_mouth.png"
            cv2.imwrite(str(target), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            rows.append({
                **base,
                "face_rank_x": rank,
                "face_cx": round(center_x / width, 4),
                "face_cy": round(center_y / height, 4),
                "face_size_px": round(size, 1),
                "mouth_size_px": round(mouth_box(observation.points)[2], 1),
                "crop_mouth": str(target.relative_to(AI_MODEL_DIR)).replace("\\", "/"),
                **{key: round(float(value), 6) for key, value in features.items()},
            })
    capture.release()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sources", nargs="+", default=list(SOURCES))
    args = parser.parse_args()
    YAWN_V2_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for source in args.sources:
        folder, step = SOURCES[source]
        for video in sorted((BIGAMMA_DIR / folder).rglob("*.mp4")):
            if ".cache" in video.parts:
                continue
            jobs.append((source, str(video.relative_to(AI_MODEL_DIR)).replace("\\", "/"), step))
    started = time.time()
    rows = []
    with Pool(args.workers, initializer=init_worker) as pool:
        for count, result in enumerate(pool.imap_unordered(scan_video, jobs), 1):
            rows.extend(result)
            if count % 10 == 0:
                print(f"{count}/{len(jobs)} video {time.time() - started:.0f}s", flush=True)
    frame = pd.DataFrame(rows).sort_values(["source", "video_id", "frame", "face_rank_x"]).reset_index(drop=True)
    out = YAWN_V2_DIR / ("frames.csv" if len(args.sources) == len(SOURCES) else f"frames_{'_'.join(args.sources)}.csv")
    frame.to_csv(out, index=False)
    print(f"Đã quét {len(jobs)} video, {len(frame)} dòng trong {time.time() - started:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
