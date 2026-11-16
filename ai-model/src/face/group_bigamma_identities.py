import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from build_crops import UnionFind
from paths import AI_MODEL_DIR, PROCESSED_DIR

OUT_DIR = PROCESSED_DIR / "yawn_v2"
SAMPLE_TIMES = (0.2, 5.0, 5.8)
RECOGNITION_MODEL = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
LEFT_IRIS, RIGHT_IRIS, NOSE_TIP, MOUTH_LEFT, MOUTH_RIGHT = 468, 473, 1, 61, 291
MIN_FACE_PX = 80

_mesh = None


def init_worker():
    global _mesh
    import mediapipe as mp

    cv2.setNumThreads(1)
    _mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2, refine_landmarks=True, min_detection_confidence=0.5)


def aligned_faces(relative_video):
    from insightface.utils import face_align

    from dgcore.face_geometry import face_box

    from scan_yawn_videos import resolve_video

    capture = cv2.VideoCapture(str(resolve_video(relative_video)))
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    output = []
    for seconds in SAMPLE_TIMES:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(seconds * fps))
        ok, frame = capture.read()
        if not ok:
            continue
        height, width = frame.shape[:2]
        result = _mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces = []
        for landmarks in result.multi_face_landmarks or []:
            points = np.array([(lm.x * width, lm.y * height) for lm in landmarks.landmark], dtype=np.float32)
            faces.append(points)
        faces.sort(key=lambda p: face_box(p)[0])
        for rank, points in enumerate(faces[:2]):
            if face_box(points)[2] < MIN_FACE_PX:
                continue
            first_eye, second_eye = sorted([points[LEFT_IRIS], points[RIGHT_IRIS]], key=lambda p: p[0])
            first_mouth, second_mouth = sorted([points[MOUTH_LEFT], points[MOUTH_RIGHT]], key=lambda p: p[0])
            five = np.array([first_eye, second_eye, points[NOSE_TIP], first_mouth, second_mouth], dtype=np.float32)
            output.append({"rank": rank, "crop": face_align.norm_crop(frame, five, image_size=112)})
    capture.release()
    return output


def embed(session, crops):
    batch = np.stack([cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops]).astype(np.float32)
    batch = ((batch - 127.5) / 127.5).transpose(0, 3, 1, 2)
    vectors = np.concatenate([session.run(None, {session.get_inputs()[0].name: batch[i:i + 64]})[0] for i in range(0, len(batch), 64)])
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    scenes = pd.read_csv(OUT_DIR / "scene_groups.csv")
    videos = scenes[scenes["nested_copy"] == 0].reset_index(drop=True)
    with Pool(args.workers, initializer=init_worker) as pool:
        per_video = pool.map(aligned_faces, videos["video"].tolist(), chunksize=4)
    print("Đã căn chỉnh khuôn mặt", sum(len(v) for v in per_video), flush=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    session = ort.InferenceSession(str(RECOGNITION_MODEL), sess_options=options, providers=["CPUExecutionProvider"])
    flat = [(video_index, face["rank"], face["crop"]) for video_index, faces in enumerate(per_video) for face in faces]
    embeddings = embed(session, [item[2] for item in flat])
    identity_vectors, owners, thumbs = [], [], {}
    for video_index in range(len(videos)):
        for rank in (0, 1):
            rows = [i for i, item in enumerate(flat) if item[0] == video_index and item[1] == rank]
            if not rows:
                continue
            mean = embeddings[rows].mean(axis=0)
            identity_vectors.append(mean / (np.linalg.norm(mean) + 1e-9))
            owners.append((video_index, rank))
            if rank == 0:
                thumbs[video_index] = cv2.resize(cv2.cvtColor(flat[rows[0]][2], cv2.COLOR_BGR2GRAY), (72, 72))
    matrix = np.stack(identity_vectors)
    similarity = matrix @ matrix.T
    finder = UnionFind(len(videos))
    upper_rows, upper_cols = np.triu_indices(len(owners), 1)
    cross = []
    for a, b in zip(upper_rows.tolist(), upper_cols.tolist()):
        if owners[a][0] == owners[b][0]:
            continue
        cross.append(similarity[a, b])
        if similarity[a, b] >= args.threshold:
            finder.union(owners[a][0], owners[b][0])
    videos["identity_group"] = [f"i{finder.find(i)}" for i in range(len(videos))]
    videos["driver_face_found"] = [int(i in thumbs) for i in range(len(videos))]
    videos.to_csv(OUT_DIR / "identity_groups.csv", index=False)
    histogram = np.histogram(np.asarray(cross), bins=[-1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 1.01])
    sizes = videos.groupby("identity_group").size().sort_values(ascending=False)
    summary = {
        "method": "FaceMesh (static, tối đa 2 mặt) lấy 5 điểm mốc (tâm 2 mống mắt, đỉnh mũi, 2 khóe miệng) → insightface face_align.norm_crop 112×112 → w600k_r50 (buffalo_l, ArcFace) onnxruntime CPU; mỗi video 3 khung ở 0,2 / 5,0 / 5,8 s (tránh pha tay che mặt), vector danh tính = trung bình theo vị trí ghế (f0 lái, f1 khách); gộp video nếu bất kỳ cặp danh tính khác video có cosine ≥ ngưỡng",
        "videos": int(len(videos)),
        "threshold_cosine": args.threshold,
        "identity_vectors": int(len(identity_vectors)),
        "videos_without_driver_face": int((videos["driver_face_found"] == 0).sum()),
        "groups": int(len(sizes)),
        "largest_group": int(sizes.max()),
        "cross_video_similarity_histogram": {f"{histogram[1][i]:.2f}–{histogram[1][i + 1]:.2f}": int(histogram[0][i]) for i in range(len(histogram[0]))},
        "groups_detail": {group: videos[videos["identity_group"] == group]["source"].value_counts().to_dict() for group in sizes.index},
    }
    with open(OUT_DIR / "identity_groups_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    lines = []
    for group in sizes.index:
        members = videos.index[videos["identity_group"] == group].tolist()
        strip = [thumbs.get(i, np.zeros((72, 72), np.uint8)) for i in members[:24]]
        while len(strip) < 24:
            strip.append(np.zeros((72, 72), np.uint8))
        line = np.hstack(strip)
        cv2.putText(line, f"{group} n={len(members)}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 255, 1)
        lines.append(line)
    cv2.imwrite(str(OUT_DIR / "identity_groups_sheet.png"), np.vstack(lines))
    print(json.dumps({k: v for k, v in summary.items() if k != "groups_detail"}, ensure_ascii=False, indent=2), flush=True)
    for group in sizes.index:
        print(group, int(sizes[group]), summary["groups_detail"][group])


if __name__ == "__main__":
    main()
