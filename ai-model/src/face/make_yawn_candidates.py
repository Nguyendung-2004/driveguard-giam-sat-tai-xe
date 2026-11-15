import argparse

import cv2
import numpy as np
import pandas as pd

from paths import AI_MODEL_DIR, PROCESSED_DIR

YAWN_V2_DIR = PROCESSED_DIR / "yawn_v2"
RUN_MAR = 0.45
PEAK_MAR = 0.5
MIN_RUN = 3


def candidates(frames):
    frames = frames[~frames["video"].str.contains("task_files") & (frames["faces"] > 0)]
    drivers = frames[(frames["source"] == "bigamma_yawn") & (frames["face_rank_x"] == 0)].sort_values(["video_id", "frame"])
    selected = []
    for _, video in drivers.groupby("video_id"):
        video = video.reset_index()
        high = (video["mar"] >= RUN_MAR).to_numpy()
        run_id = np.cumsum(np.r_[1, np.diff(high.astype(int)) != 0])
        for run in np.unique(run_id[high]):
            positions = np.where(run_id == run)[0]
            if len(positions) >= MIN_RUN and video.loc[positions, "mar"].max() >= PEAK_MAR:
                selected.extend(video.loc[position, "index"] for position in positions if video.loc[position, "mar"] >= PEAK_MAR)
    result = frames.loc[selected].reset_index().rename(columns={"index": "row_id"})
    result["review_id"] = range(len(result))
    return result


def review_sheets(result, out_dir, per_sheet=100):
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(result), per_sheet):
        tiles = []
        for row in result.iloc[start:start + per_sheet].itertuples():
            image = cv2.resize(cv2.imread(str(AI_MODEL_DIR / row.crop_mouth), cv2.IMREAD_GRAYSCALE), (96, 96))
            cv2.putText(image, f"{row.review_id} {row.mar:.2f}", (1, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, 255, 1)
            tiles.append(image)
        while len(tiles) % 10:
            tiles.append(np.zeros((96, 96), np.uint8))
        cv2.imwrite(str(out_dir / f"review_{start // per_sheet}.png"), np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(YAWN_V2_DIR / "yawn_candidates.csv"))
    parser.add_argument("--sheets-dir", default="")
    args = parser.parse_args()
    result = candidates(pd.read_csv(YAWN_V2_DIR / "frames.csv"))
    result.to_csv(args.out, index=False)
    if args.sheets_dir:
        from pathlib import Path

        review_sheets(result, Path(args.sheets_dir))
    print(f"Ứng viên ngáp: {len(result)} khung trong {result['video_id'].nunique()} video → {args.out}")


if __name__ == "__main__":
    main()
