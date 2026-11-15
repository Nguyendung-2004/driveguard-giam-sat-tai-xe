import argparse
import json

import cv2
import numpy as np
import pandas as pd

from common import read_json, write_json
from paths import AI_MODEL_DIR, PROCESSED_DIR, SEED

YAWN_V2_DIR = PROCESSED_DIR / "yawn_v2"
CACHE_DIR = YAWN_V2_DIR / "cache"
INPUT_SIZE = [96, 96]
MIN_MOUTH_PX = 40
NEG_EARLY_S = 0.8
NEG_LATE_S = 4.3
POSITIVE_GUARD_S = 0.5
COVERED_WINDOW = (2.0, 3.6)
YAWN_VIDEO_NEG_STEP = 3
NEGATIVE_MAR_MAX_YAWN_VIDEO = 0.30
NEGATIVE_MAR_MAX_OTHER = 0.50
PASSENGER_MAR_MAX = 0.45
SPLIT_TARGET = {"train": 0.60, "val": 0.20, "test": 0.20}


def label_rows(frames, candidates, rejects):
    frames = frames[~frames["video"].str.contains("task_files")].copy()
    frames = frames[(frames["faces"] > 0) & (frames["mouth_size_px"] >= MIN_MOUTH_PX)].copy()
    accepted = candidates[~candidates["review_id"].isin(rejects)]
    positive_rows = set(accepted["row_id"].tolist())
    frames["role"] = "excluded"
    frames["label_index"] = -1
    frames.loc[frames.index.isin(positive_rows), ["role", "label_index"]] = ["yawn_visible", 1]
    positive_times = accepted.groupby("video_id")["time_s"].apply(lambda s: np.asarray(s.tolist())).to_dict()
    rejected_times = candidates[candidates["review_id"].isin(rejects)].groupby("video_id")["time_s"].apply(lambda s: np.asarray(s.tolist())).to_dict()
    is_yawn_video = frames["source"] == "bigamma_yawn"
    for index, row in frames[is_yawn_video & (frames["role"] == "excluded")].iterrows():
        guard_times = np.concatenate([positive_times.get(row["video_id"], np.zeros(0)), rejected_times.get(row["video_id"], np.zeros(0))])
        near = guard_times.size and np.min(np.abs(guard_times - row["time_s"])) <= POSITIVE_GUARD_S
        if row["face_rank_x"] == 0:
            if near:
                continue
            if (row["time_s"] <= NEG_EARLY_S or row["time_s"] >= NEG_LATE_S) and row["mar"] < NEGATIVE_MAR_MAX_YAWN_VIDEO and row["frame"] % YAWN_VIDEO_NEG_STEP == 0:
                frames.loc[index, ["role", "label_index"]] = ["no_yawn_yawn_video_driver", 0]
            elif COVERED_WINDOW[0] <= row["time_s"] <= COVERED_WINDOW[1]:
                frames.loc[index, "role"] = "covered_yawn_diagnostic"
        elif row["mar"] < PASSENGER_MAR_MAX and row["frame"] % YAWN_VIDEO_NEG_STEP == 0:
            frames.loc[index, ["role", "label_index"]] = ["no_yawn_passenger", 0]
    other = (~is_yawn_video) & (frames["mar"] < NEGATIVE_MAR_MAX_OTHER)
    frames.loc[other, "role"] = "no_yawn_" + frames.loc[other, "source"].str.replace("bigamma_", "", regex=False)
    frames.loc[other, "label_index"] = 0
    return frames


def assign_groups(frames, identities):
    frames = frames.merge(identities[["video", "identity_group", "driver_face_found"]], on="video", how="left")
    missing = frames["identity_group"].isna()
    frames.loc[missing, "identity_group"] = "novid_" + frames.loc[missing, "video_id"]
    frames.loc[frames["source"] == "bigamma_phone", "identity_group"] = "phone_all"
    frames.loc[frames["source"] == "bigamma_phone", "driver_face_found"] = 1
    frames["driver_face_found"] = frames["driver_face_found"].fillna(0).astype(int)
    unverified = set(frames.groupby("identity_group")["driver_face_found"].max().loc[lambda s: s == 0].index)
    table = frames[frames["label_index"] >= 0].groupby("identity_group").agg(
        positives=("label_index", "sum"),
        negatives=("label_index", lambda s: int((s == 0).sum())),
        positive_videos=("video_id", lambda s: 0),
    ).reset_index()
    positive_videos = frames[frames["label_index"] == 1].groupby("identity_group")["video_id"].nunique()
    table["positive_videos"] = table["identity_group"].map(positive_videos).fillna(0).astype(int)
    totals = table[["positives", "negatives"]].sum()
    rng = np.random.default_rng(SEED)
    best = None
    names = np.array(["train", "val", "test"])
    for _ in range(20000):
        choice = names[rng.choice(3, size=len(table), p=[0.6, 0.2, 0.2])]
        choice[table["identity_group"].isin(unverified).to_numpy()] = "train"
        cost = 0.0
        for split in ("val", "test"):
            chosen = table[choice == split]
            share = SPLIT_TARGET[split]
            cost += abs(chosen["positives"].sum() / max(1, totals["positives"]) - share) * 3
            cost += abs(chosen["negatives"].sum() / max(1, totals["negatives"]) - share)
            if chosen["positive_videos"].sum() < 3:
                cost += 5
        if best is None or cost < best[0]:
            best = (cost, choice.copy())
    table["split"] = best[1]
    frames["split"] = frames["identity_group"].map(dict(zip(table["identity_group"], table["split"])))
    return frames, table, float(best[0])


def build_cache(frames, split):
    from dgcore.preprocess import prepare_array

    part = frames[(frames["split"] == split) & (frames["label_index"] >= 0)].reset_index(drop=True)
    arrays = [prepare_array(cv2.imread(str(AI_MODEL_DIR / path), cv2.IMREAD_GRAYSCALE), INPUT_SIZE, "gray", [0.5], [0.5]) for path in part["crop_mouth"]]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_DIR / f"bigamma_{split}_96x96.npz",
        x=np.stack(arrays).astype(np.float32),
        labels=part["label_index"].to_numpy(dtype=np.int64),
        uids=(part["video_id"] + "_" + part["frame"].astype(str) + "_f" + part["face_rank_x"].astype(str)).to_numpy(dtype=object),
        roles=part["role"].to_numpy(dtype=object),
        videos=part["video_id"].to_numpy(dtype=object),
        mar=part["mar"].to_numpy(dtype=np.float32),
    )
    return part


def build_covered_cache(frames):
    from dgcore.preprocess import prepare_array

    part = frames[frames["role"] == "covered_yawn_diagnostic"].reset_index(drop=True)
    arrays = [prepare_array(cv2.imread(str(AI_MODEL_DIR / path), cv2.IMREAD_GRAYSCALE), INPUT_SIZE, "gray", [0.5], [0.5]) for path in part["crop_mouth"]]
    np.savez(
        CACHE_DIR / "bigamma_covered_96x96.npz",
        x=np.stack(arrays).astype(np.float32),
        splits=part["split"].to_numpy(dtype=object),
        videos=part["video_id"].to_numpy(dtype=object),
    )
    return part


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    frames = pd.read_csv(YAWN_V2_DIR / "frames.csv")
    candidates = pd.read_csv(YAWN_V2_DIR / "yawn_candidates.csv")
    review = read_json(YAWN_V2_DIR / "review_rejects.json")
    identities = pd.read_csv(YAWN_V2_DIR / "identity_groups.csv")
    labeled = label_rows(frames, candidates, set(review["rejected_review_ids"]))
    labeled, table, cost = assign_groups(labeled, identities)
    labeled.to_csv(YAWN_V2_DIR / "manifest_bigamma.csv", index=False)
    counts = {}
    for split in ("train", "val", "test"):
        part = build_cache(labeled, split)
        counts[split] = {
            "frames": int(len(part)),
            "yawn": int((part["label_index"] == 1).sum()),
            "no_yawn": int((part["label_index"] == 0).sum()),
            "videos": int(part["video_id"].nunique()),
            "videos_with_yawn": int(part.loc[part["label_index"] == 1, "video_id"].nunique()),
            "identity_groups": int(part["identity_group"].nunique()),
            "roles": {k: int(v) for k, v in part["role"].value_counts().items()},
        }
    covered = build_covered_cache(labeled)
    summary = {
        "source": "bigamma (HuggingFace, gated) — VIDEO TỔNG HỢP DO AI SINH (VWU AI), không phải quay thật",
        "datasets": {
            "bigamma_yawn": "Yawning_due_to_fatigue_while_driving_inside_the_car: 93 video 6 s 1920×1080 24 fps; thư mục 1288 = video màu, 1295 = video xám kiểu hồng ngoại, cả hai đều là cảnh ngáp (không phải 2 lớp)",
            "bigamma_safe_drive": "In_Cabin_Behavior_Driver_safe_drive: 49 video, chỉ làm mẫu âm",
            "bigamma_phone": "Driver_Videos_Phone-Device_Distraction: 30 video (bỏ 30 bản mã hóa lại trùng lặp trong videos_20260817141018/task_files, tương quan khung ≈ 0,993), chỉ làm mẫu âm",
            "bigamma_behavior": "In_Cabin_Human_Behavior_Video: 50 video, chỉ làm mẫu âm",
        },
        "face_selection": "MediaPipe FaceMesh static_image_mode, tối đa 2 mặt, sắp theo tâm x (f0 = mặt bên trái = ghế lái); vùng miệng cắt bằng dgcore.face_geometry.crop_regions('mouth'); bỏ vùng miệng < 40 px",
        "labeling": {
            "yawn_visible": f"Ứng viên: khung người lái trong video ngáp có MAR ≥ 0,5 thuộc chuỗi ≥ 3 khung liên tiếp MAR ≥ 0,45; DUYỆT TẬN MẮT toàn bộ {len(candidates)} ứng viên, loại {len(review['rejected_review_ids'])} khung (lý do trong review_rejects.json)",
            "no_yawn_yawn_video_driver": f"Người lái trong video ngáp, t ≤ {NEG_EARLY_S} s hoặc t ≥ {NEG_LATE_S} s, MAR < {NEGATIVE_MAR_MAX_YAWN_VIDEO}, cách mọi ứng viên > {POSITIVE_GUARD_S} s, lấy 1/{YAWN_VIDEO_NEG_STEP} khung",
            "no_yawn_passenger": f"Hành khách (f1) trong video ngáp, MAR < {PASSENGER_MAR_MAX}, lấy 1/{YAWN_VIDEO_NEG_STEP} khung",
            "no_yawn_other_datasets": f"Mọi mặt trong 3 dataset cabin còn lại (lấy 1/6 khung), MAR < {NEGATIVE_MAR_MAX_OTHER}",
            "covered_yawn_diagnostic": f"Người lái trong video ngáp, {COVERED_WINDOW[0]}–{COVERED_WINDOW[1]} s, không gần ứng viên: pha lấy tay che miệng khi ngáp. KHÔNG huấn luyện (miệng không nhìn thấy, gán 'ngáp' sẽ dạy mô hình coi tay che miệng là ngáp → báo nhầm khi hút thuốc/điện thoại); chỉ báo cáo tỷ lệ mô hình báo ngáp",
            "excluded": "Các khung còn lại (vùng chuyển tiếp, MAR mơ hồ) không dùng",
        },
        "split": "Chia THEO NHÓM DANH TÍNH: nhúng khuôn mặt insightface buffalo_l (w600k_r50) trên 5 khung mỗi video, gộp video có mặt (lái hoặc khách) cosine ≥ ngưỡng bằng union-find; tìm ngẫu nhiên 20.000 phương án gán nhóm cho train/val/test gần 60/20/20 số khung ngáp và không ngáp, val/test mỗi tập ≥ 3 video có ngáp",
        "split_cost": round(cost, 6),
        "identity_groups": table.to_dict(orient="records"),
        "split_counts": counts,
        "covered_yawn_diagnostic_frames": {split: int((covered["split"] == split).sum()) for split in ("train", "val", "test")},
        "seed": SEED,
    }
    write_json(YAWN_V2_DIR / "split_summary.json", summary)
    print(json.dumps({"split_counts": counts, "covered": summary["covered_yawn_diagnostic_frames"], "cost": cost}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
