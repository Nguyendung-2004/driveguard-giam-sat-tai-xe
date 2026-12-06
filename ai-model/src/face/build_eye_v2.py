import argparse
import json
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import paths
from build_crops import UnionFind, hamming_pairs, perceptual_hash
from common import read_json, write_json
from eye_v2_common import CACHE_DIR, EZRA_RAW_DIR, MRL_IMAGES_DIR, V2_DIR, ezra_base, parse_mrl_name
from paths import AI_MODEL_DIR, MODELS_DIR, SEED

INPUT_SIZE = [64, 64]
MRL_TEST_SHARE = 0.22
MRL_VAL_SHARE = 0.15
MRL_TRAIN_CAP_PER_SUBJECT = 3500
EZRA_RATIOS = (0.70, 0.15, 0.15)
FRAMING_FACTORS = (0.7, 0.8, 0.9, 1.0, 1.15, 1.3)


def relative(path):
    return str(path.relative_to(AI_MODEL_DIR)).replace("\\", "/")


def mrl_frame():
    rows = []
    for path in sorted(MRL_IMAGES_DIR.rglob("*.png")):
        info = parse_mrl_name(path.stem)
        info.update({"uid": f"mrl_{path.stem}", "path": relative(path), "label_index": 0 if info["eye_state"] == 0 else 1})
        rows.append(info)
    return pd.DataFrame(rows)


def split_cost(assignment, table, totals):
    cost = 0.0
    for split, share in (("test", MRL_TEST_SHARE), ("val", MRL_VAL_SHARE)):
        chosen = table[assignment == split]
        for column in ("closed", "open"):
            cost += abs(chosen[column].sum() / totals[column] - share) * 4.0
        cost += abs(chosen["glasses_images"].sum() / totals["glasses_images"] - share)
        if not chosen["has_sensor_02"].any():
            cost += 1.0
        if not chosen["female"].any():
            cost += 0.5
        if chosen["images"].max() > 7000:
            cost += 2.0
    return cost


def split_mrl_subjects(frame):
    table = frame.groupby("subject").agg(
        images=("uid", "size"),
        closed=("label_index", lambda s: int((s == 0).sum())),
        open=("label_index", lambda s: int((s == 1).sum())),
        glasses_images=("glasses", "sum"),
        has_sensor_02=("sensor", lambda s: bool((s == "02").any())),
        female=("gender", lambda s: bool((s == 1).any())),
    ).reset_index()
    totals = table[["closed", "open", "glasses_images"]].sum()
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(40000):
        order = rng.permutation(len(table))
        assignment = np.array(["train"] * len(table), dtype=object)
        test_count = rng.integers(6, 10)
        val_count = rng.integers(5, 8)
        assignment[order[:test_count]] = "test"
        assignment[order[test_count:test_count + val_count]] = "val"
        cost = split_cost(assignment, table, totals)
        if best is None or cost < best[0]:
            best = (cost, assignment.copy())
    table["split"] = best[1]
    return table, float(best[0])


def ezra_frame():
    rows = []
    for folder, label_index in (("Closed", 0), ("Open", 1)):
        for path in sorted((EZRA_RAW_DIR / folder).glob("*.jpg")):
            rows.append({
                "uid": f"ezra_{folder.lower()}_{path.stem}",
                "path": relative(path),
                "label_index": label_index,
                "base_group": f"{folder}/{ezra_base(path.name)}",
            })
    return pd.DataFrame(rows)


def hash_job(relative_path):
    image = cv2.imread(str(AI_MODEL_DIR / relative_path), cv2.IMREAD_COLOR)
    return perceptual_hash(image) if image is not None else None


def split_ezra(frame, workers):
    with Pool(workers) as pool:
        frame["phash"] = pool.map(hash_job, frame["path"].tolist(), chunksize=64)
    frame = frame[frame["phash"].notna()].reset_index(drop=True)
    finder = UnionFind(len(frame))
    first = {}
    for position, group in enumerate(frame["base_group"]):
        if group in first:
            finder.union(first[group], position)
        else:
            first[group] = position
    pairs = hamming_pairs(frame["phash"].tolist(), 8)
    cross_label = 0
    for left, right in pairs:
        if frame.at[left, "label_index"] != frame.at[right, "label_index"]:
            cross_label += 1
        finder.union(left, right)
    frame["split_group"] = [f"g{finder.find(i)}" for i in range(len(frame))]
    groups = frame.groupby("split_group").agg(size=("uid", "size"), label=("label_index", lambda s: int(s.value_counts().index[0]))).reset_index()
    rng = np.random.default_rng(SEED)
    split_of = {}
    for _, part in groups.groupby("label"):
        part = part.iloc[rng.permutation(len(part))].sort_values("size", ascending=False, kind="stable")
        targets = np.array(EZRA_RATIOS) * part["size"].sum()
        current = np.zeros(3)
        for _, row in part.iterrows():
            choice = int(np.argmax((targets - current) / targets))
            split_of[row["split_group"]] = ("train", "val", "test")[choice]
            current[choice] += row["size"]
    frame["split"] = frame["split_group"].map(split_of)
    base_names = frame["base_group"].str.split("/").str[1]
    shared_base = set(base_names[frame["label_index"] == 0]) & set(base_names[frame["label_index"] == 1])
    stats = {
        "images": int(len(frame)),
        "base_groups": int(frame["base_group"].nunique()),
        "copies_per_base": {str(k): int(v) for k, v in frame.groupby("base_group").size().value_counts().sort_index().items()},
        "phash_hamming_threshold": 8,
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_cross_label_pairs": cross_label,
        "split_groups": int(len(groups)),
        "base_names_in_both_classes": len(shared_base),
    }
    return frame, stats


def load_array(job):
    from dgcore.preprocess import prepare_array

    relative_path, grayscale = job
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(AI_MODEL_DIR / relative_path), flag)
    return prepare_array(image, INPUT_SIZE, "gray", [0.5], [0.5]).astype(np.float32)


def init_worker():
    cv2.setNumThreads(1)


def build_cache(frame, source, split, workers, extra_columns):
    part = frame[frame["split"] == split].reset_index(drop=True)
    grayscale = source == "mrl"
    with Pool(workers, initializer=init_worker) as pool:
        arrays = pool.map(load_array, [(p, grayscale) for p in part["path"]], chunksize=256)
    payload = {
        "x": np.stack(arrays).astype(np.float32),
        "labels": part["label_index"].to_numpy(dtype=np.int64),
        "uids": part["uid"].to_numpy(dtype=object),
    }
    for column in extra_columns:
        payload[column] = part[column].to_numpy()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_DIR / f"{source}_{split}_64x64.npz", **payload)
    return {"images": int(len(part)), "closed": int((part["label_index"] == 0).sum()), "open": int((part["label_index"] == 1).sum())}


def framing_probe(frame, source, grayscale, limit=6000):
    from dgcore.preprocess import prepare_array
    from onnx_tools import make_session, run_session

    v1_path = MODELS_DIR / "_archive" / "eye_state_v1_fp32.onnx"
    if not v1_path.exists():
        v1_path = MODELS_DIR / "eye_state_fp32.onnx"
    part = frame[frame["split"] == "train"]
    part = part.sample(n=min(limit, len(part)), random_state=SEED)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    images = [cv2.imread(str(AI_MODEL_DIR / p), flag) for p in part["path"]]
    labels = part["label_index"].to_numpy()
    session = make_session(v1_path, threads=6)
    result = {}
    for factor in FRAMING_FACTORS:
        batch = []
        for image in images:
            height, width = image.shape[:2]
            if factor < 1.0:
                side = int(round(min(height, width) * factor))
                top, left = (height - side) // 2, (width - side) // 2
                view = image[top:top + side, left:left + side]
            elif factor > 1.0:
                pad = int(round(min(height, width) * (factor - 1.0) / 2))
                view = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            else:
                view = image
            batch.append(prepare_array(view, INPUT_SIZE, "gray", [0.5], [0.5]))
        logits = run_session(session, np.stack(batch).astype(np.float32), batch_size=512)
        result[str(factor)] = round(float((logits.argmax(axis=1) == labels).mean()), 6)
    return {"model": v1_path.name, "images": int(len(part)), "accuracy_by_factor": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    paths.ensure_dirs()
    V2_DIR.mkdir(parents=True, exist_ok=True)
    mrl = mrl_frame()
    table, cost = split_mrl_subjects(mrl)
    mrl = mrl.merge(table[["subject", "split"]], on="subject")
    rng = np.random.default_rng(SEED)
    keep = np.ones(len(mrl), dtype=bool)
    capped = {}
    for subject, index in mrl[mrl["split"] == "train"].groupby("subject").groups.items():
        index = np.asarray(list(index))
        if len(index) > MRL_TRAIN_CAP_PER_SUBJECT:
            drop = rng.choice(index, size=len(index) - MRL_TRAIN_CAP_PER_SUBJECT, replace=False)
            keep[drop] = False
            capped[subject] = int(len(index))
    mrl["used_for_training"] = np.where(mrl["split"] == "train", keep, True)
    mrl.to_csv(V2_DIR / "manifest_mrl.csv", index=False)
    mrl_used = mrl[mrl["used_for_training"]].reset_index(drop=True)
    ezra, ezra_stats = split_ezra(ezra_frame(), args.workers)
    ezra.to_csv(V2_DIR / "manifest_ezra.csv", index=False)
    counts = {"mrl": {}, "ezra": {}}
    for split in ("train", "val", "test"):
        counts["mrl"][split] = build_cache(mrl_used, "mrl", split, args.workers, ["subject", "glasses", "reflections", "lighting", "sensor", "gender"])
        counts["ezra"][split] = build_cache(ezra, "ezra", split, args.workers, ["base_group"])
        print(split, counts["mrl"][split], counts["ezra"][split], flush=True)
    coe_split = read_json(AI_MODEL_DIR / "data" / "processed" / "eye_state" / "split_summary.json")
    summary = {
        "sources": {
            "coe": {
                "dataset": "MichalMlodawski/closed-open-eyes",
                "split": "Giữ nguyên chia tập của v1 (nhóm gần trùng pHash ≤ 10) để tập test closed-open-eyes giống hệt v1",
                "split_counts": coe_split["split_counts"],
            },
            "mrl": {
                "dataset": "MRL Eye Dataset mrlEyes_2018_01",
                "split": "Chia THEO NGƯỜI (37 người). Tìm ngẫu nhiên 40.000 phương án (seed cố định) gán 6–9 người vào test và 5–7 người vào val, chọn phương án có tỷ lệ ảnh closed/open/có kính gần 22%/15% nhất, test và val đều có cảm biến 02 và người nữ, không người nào > 7.000 ảnh trong test/val",
                "split_cost": round(cost, 6),
                "subjects": {split: sorted(table.loc[table["split"] == split, "subject"].tolist()) for split in ("train", "val", "test")},
                "train_cap_per_subject": MRL_TRAIN_CAP_PER_SUBJECT,
                "train_subjects_capped": capped,
                "framing": "Ảnh MRL là vùng mắt vuông cắt sẵn (54–248 px, trung vị 87 px). Kiểm tra trực quan: khoảng cách hai khóe mắt chiếm khoảng 50–65% cạnh ảnh, tương đương eye_box scale 1,8 (1/1,8 ≈ 56%). Vì vậy dùng nguyên khung, chỉ áp dụng prepare_array; tăng cường tỷ lệ ±30% khi huấn luyện để bù sai khác khung.",
                "split_counts": counts["mrl"],
            },
            "ezra": {
                "dataset": "Ezra23/eye_closed_data (apache-2.0)",
                "split": "Mỗi ảnh gốc có 3 bản tăng cường Roboflow (tên *_jpg.rf.<hash>.jpg): nhóm theo tên gốc + gộp gần trùng pHash ≤ 8 bằng union-find, chia 70/15/15 theo nhóm trong từng lớp",
                "label_check": "Xem tận mắt 80 ảnh ngẫu nhiên (40 Closed, 40 Open): nhãn đúng với mọi ảnh nhìn rõ; khoảng 2/80 ảnh tối gần như đen không xác định được. Ảnh là vùng mắt người thật cắt sát (mắt chiếm ~70–80% cạnh ảnh, chặt hơn eye_box 1,8), đã bị Roboflow xoay/nhiễu muối tiêu/làm tối.",
                "stats": ezra_stats,
                "split_counts": counts["ezra"],
            },
        },
        "framing_probe_v1_on_train": {
            "mô_tả": "Độ chính xác của mô hình v1 (chưa từng thấy MRL/Ezra) khi cắt tâm (<1) hoặc đệm biên (>1) ảnh, chỉ trên tập train. Dùng để phân tích độ nhạy khung cắt, không dùng để chọn tiền xử lý cho test.",
            "mrl": framing_probe(mrl[mrl["split"] == "train"].assign(split="train"), "mrl", True),
            "ezra": framing_probe(ezra, "ezra", False),
        },
        "seed": SEED,
    }
    write_json(V2_DIR / "split_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
