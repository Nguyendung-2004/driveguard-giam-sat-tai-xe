import argparse
import json
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from build_crops import UnionFind
from paths import AI_MODEL_DIR, PROCESSED_DIR, RAW_DIR

BIGAMMA_DIR = RAW_DIR / "bigamma"
OUT_DIR = PROCESSED_DIR / "yawn_v2"
DATASETS = {
    "Yawning_due_to_fatigue_while_driving_inside_the_car": "bigamma_yawn",
    "In_Cabin_Behavior_Driver_safe_drive": "bigamma_safe_drive",
    "Driver_Videos_Phone-Device_Distraction": "bigamma_phone",
    "In_Cabin_Human_Behavior_Video": "bigamma_behavior",
}
SAMPLE_FRAMES = (0, 36, 72, 108, 144)


def describe(relative_video):
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(AI_MODEL_DIR / relative_video))
    thumbs = []
    index = -1
    while True:
        ok = capture.grab()
        if not ok:
            break
        index += 1
        if index in SAMPLE_FRAMES:
            _, frame = capture.retrieve()
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
            thumbs.append(gray)
        if index >= max(SAMPLE_FRAMES):
            break
    capture.release()
    mean = np.mean(thumbs, axis=0)
    left = mean[:, :48]
    vectors = []
    for part in (mean, left):
        flat = part.flatten()
        flat = (flat - flat.mean()) / (flat.std() + 1e-6)
        vectors.append(flat / np.sqrt(len(flat)))
    first = thumbs[0].flatten()
    first = (first - first.mean()) / (first.std() + 1e-6)
    return vectors[0], vectors[1], first / np.sqrt(len(first)), mean.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.80)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = []
    for folder, source in DATASETS.items():
        for path in sorted((BIGAMMA_DIR / folder).rglob("*.mp4")):
            if ".cache" in path.parts:
                continue
            relative = str(path.relative_to(AI_MODEL_DIR)).replace("\\", "/")
            videos.append({"source": source, "video": relative, "nested_copy": int("task_files" in path.parts), "file_name": path.name})
    with Pool(args.workers) as pool:
        results = pool.map(describe, [item["video"] for item in videos])
    full = np.stack([r[0] for r in results])
    left = np.stack([r[1] for r in results])
    first = np.stack([r[2] for r in results])
    corr_full = full @ full.T
    corr_left = left @ left.T
    corr_first = first @ first.T
    score = np.maximum(corr_full, corr_left)
    np.fill_diagonal(score, -1)
    finder = UnionFind(len(videos))
    rows, cols = np.nonzero(np.triu(score >= args.threshold, 1))
    for a, b in zip(rows.tolist(), cols.tolist()):
        finder.union(a, b)
    frame = pd.DataFrame(videos)
    frame["scene_group"] = [f"s{finder.find(i)}" for i in range(len(videos))]
    frame["max_similarity"] = score.max(axis=1).round(4)
    frame["nearest"] = [videos[int(j)]["video"] for j in score.argmax(axis=1)]
    duplicates = []
    for i, item in enumerate(videos):
        if item["nested_copy"]:
            twins = [j for j, other in enumerate(videos) if not other["nested_copy"] and other["file_name"] == item["file_name"] and other["source"] == item["source"]]
            for j in twins:
                duplicates.append({"nested": item["video"], "top": videos[j]["video"], "corr_first_frame": round(float(corr_first[i, j]), 4), "corr_mean": round(float(corr_full[i, j]), 4)})
    frame.to_csv(OUT_DIR / "scene_groups.csv", index=False)
    upper = score[np.triu_indices(len(videos), 1)]
    histogram = np.histogram(upper, bins=[-1, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01])
    sizes = frame.groupby("scene_group").size()
    summary = {
        "videos": len(videos),
        "threshold": args.threshold,
        "groups": int(len(sizes)),
        "largest_group": int(sizes.max()),
        "group_size_counts": {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        "pair_similarity_histogram": {f"{histogram[1][i]:.2f}–{histogram[1][i + 1]:.2f}": int(histogram[0][i]) for i in range(len(histogram[0]))},
        "nested_copy_pairs": duplicates,
        "groups_by_source": {g: part["source"].value_counts().to_dict() for g, part in frame.groupby("scene_group") if len(part) > 1},
    }
    with open(OUT_DIR / "scene_groups_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    means = np.stack([r[3] for r in results])
    np.save(OUT_DIR / "scene_thumbs.npy", means)
    order = np.argsort(-upper)
    pairs = np.array(np.triu_indices(len(videos), 1)).T
    near = [tuple(pairs[k]) for k in order if args.threshold - 0.12 <= upper[k] < args.threshold + 0.08][:40]
    tiles = []
    for a, b in near:
        pair = np.hstack([means[a], means[b]])
        pair = cv2.cvtColor(pair, cv2.COLOR_GRAY2BGR)
        cv2.putText(pair, f"{score[a, b]:.2f}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        tiles.append(cv2.resize(pair, (384, 108)))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(OUT_DIR / "scene_pairs_near_threshold.png"), sheet)
    print(json.dumps({k: v for k, v in summary.items() if k != "groups_by_source"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
