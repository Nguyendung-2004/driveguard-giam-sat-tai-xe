import json

import numpy as np

from common import read_json, write_json
from paths import SEED
from prepare_dmd import DMD_DIR, EYE_CODES, YAWN_CODES

MIN_MOUTH_PX = 40
YAWN_MAR_MIN = 0.35
NEGATIVE_GUARD_FRAMES = 15
SPLIT_TARGET = {"train": 0.60, "val": 0.20, "test": 0.20}
MIN_HELDOUT_SUBJECTS = 2


def label_session(data):
    frames = data["frame"]
    yawn = data["yawn"]
    labels = np.full(len(frames), -1, dtype=np.int64)
    roles = np.full(len(frames), "excluded", dtype=object)
    near_yawn = np.zeros(len(frames), dtype=bool)
    yawn_frames = frames[yawn > 0]
    if yawn_frames.size:
        position = np.searchsorted(yawn_frames, frames)
        left = np.abs(frames - yawn_frames[np.clip(position - 1, 0, yawn_frames.size - 1)])
        right = np.abs(frames - yawn_frames[np.clip(position, 0, yawn_frames.size - 1)])
        near_yawn = np.minimum(left, right) <= NEGATIVE_GUARD_FRAMES
    visible = data["mouth_px"] >= MIN_MOUTH_PX
    positive = visible & (yawn == YAWN_CODES["Yawning without hand"]) & (data["mar"] >= YAWN_MAR_MIN)
    negative = visible & (yawn == 0) & ~near_yawn
    labels[positive] = 1
    roles[positive] = "yawn_visible"
    labels[negative] = 0
    roles[negative] = "no_yawn"
    roles[visible & (yawn == YAWN_CODES["Yawning without hand"]) & (data["mar"] < YAWN_MAR_MIN)] = "yawn_onset_offset_low_mar"
    roles[yawn == YAWN_CODES["Yawning with hand"]] = "yawn_hand_covered"
    return labels, roles


def eye_labels(data):
    labels = np.full(len(data["eye"]), -1, dtype=np.int64)
    labels[data["eye"] == EYE_CODES["close"]] = 0
    labels[data["eye"] == EYE_CODES["open"]] = 1
    return labels


def choose_split(subjects):
    names = sorted(subjects)
    table = np.array([[subjects[name]["yawn"], subjects[name]["no_yawn"], subjects[name]["eye_closed"]] for name in names], dtype=np.float64)
    totals = table.sum(axis=0)
    rng = np.random.default_rng(SEED)
    splits = np.array(["train", "val", "test"])
    best = None
    for _ in range(40000):
        choice = splits[rng.choice(3, size=len(names), p=[0.6, 0.2, 0.2])]
        cost = 0.0
        for split in ("val", "test"):
            mask = choice == split
            if mask.sum() < MIN_HELDOUT_SUBJECTS:
                cost += 10
            share = table[mask].sum(axis=0) / np.maximum(totals, 1)
            cost += abs(share[0] - SPLIT_TARGET[split]) * 3 + abs(share[1] - SPLIT_TARGET[split]) + abs(share[2] - SPLIT_TARGET[split])
            if (table[mask, 0] > 0).sum() < MIN_HELDOUT_SUBJECTS:
                cost += 5
        if best is None or cost < best[0]:
            best = (cost, choice.copy())
    return dict(zip(names, best[1].tolist())), float(best[0])


def main():
    meta = read_json(DMD_DIR / "sessions.json")
    sessions = {}
    subjects = {}
    for item in meta["sessions"]:
        data = dict(np.load(DMD_DIR / f"{item['session']}.npz"))
        labels, roles = label_session(data)
        eyes = eye_labels(data)
        sessions[item["session"]] = (item["subject"], data, labels, roles, eyes)
        stats = subjects.setdefault(item["subject"], {"yawn": 0, "no_yawn": 0, "eye_closed": 0, "eye_open": 0, "sessions": 0})
        stats["yawn"] += int((labels == 1).sum())
        stats["no_yawn"] += int((labels == 0).sum())
        stats["eye_closed"] += int((eyes == 0).sum())
        stats["eye_open"] += int((eyes == 1).sum())
        stats["sessions"] += 1
    assignment, cost = choose_split(subjects)
    cache = DMD_DIR / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "val", "test"):
        yawn_parts = {key: [] for key in ("mouth", "labels", "roles", "videos", "frames", "mar", "event")}
        hand_parts = []
        eye_parts = {key: [] for key in ("eyes", "labels", "videos")}
        for session, (subject, data, labels, roles, eyes) in sessions.items():
            if assignment[subject] != split:
                continue
            keep = labels >= 0
            events = np.cumsum(np.diff(np.concatenate([[0], (data["yawn"] > 0).astype(np.int8)])) == 1)
            yawn_parts["mouth"].append(data["mouth"][keep])
            yawn_parts["labels"].append(labels[keep])
            yawn_parts["roles"].append(roles[keep])
            yawn_parts["videos"].append(np.full(int(keep.sum()), session, dtype=object))
            yawn_parts["frames"].append(data["frame"][keep])
            yawn_parts["mar"].append(data["mar"][keep])
            yawn_parts["event"].append(np.where(labels[keep] == 1, events[keep], -1))
            hand_parts.append(data["mouth"][roles == "yawn_hand_covered"])
            eye_keep = eyes >= 0
            eye_parts["eyes"].append(data["eyes"][eye_keep])
            eye_parts["labels"].append(eyes[eye_keep])
            eye_parts["videos"].append(np.full(int(eye_keep.sum()), session, dtype=object))
        mouth = np.concatenate(yawn_parts["mouth"])
        np.savez(
            cache / f"dmd_yawn_{split}_96x96.npz",
            x=((mouth.astype(np.float32) / 255.0 - 0.5) / 0.5)[:, None],
            labels=np.concatenate(yawn_parts["labels"]),
            roles=np.concatenate(yawn_parts["roles"]),
            videos=np.concatenate(yawn_parts["videos"]),
            frames=np.concatenate(yawn_parts["frames"]),
            mar=np.concatenate(yawn_parts["mar"]).astype(np.float32),
            event=np.concatenate(yawn_parts["event"]),
        )
        hand = np.concatenate(hand_parts) if hand_parts else np.zeros((0, 96, 96), dtype=np.uint8)
        np.savez(cache / f"dmd_yawn_hand_{split}_96x96.npz", x=((hand.astype(np.float32) / 255.0 - 0.5) / 0.5)[:, None])
        eye_images = np.concatenate(eye_parts["eyes"])
        eye_labels_all = np.concatenate(eye_parts["labels"])
        np.savez(
            cache / f"dmd_eye_{split}_64x64.npz",
            x=((eye_images.reshape(-1, 64, 64).astype(np.float32) / 255.0 - 0.5) / 0.5)[:, None],
            image_index=np.repeat(np.arange(len(eye_labels_all)), 2),
            labels=eye_labels_all,
            videos=np.concatenate(eye_parts["videos"]),
        )
        labels_all = np.concatenate(yawn_parts["labels"])
        counts[split] = {
            "subjects": sorted(name for name, value in assignment.items() if value == split),
            "yawn_frames": int((labels_all == 1).sum()),
            "no_yawn_frames": int((labels_all == 0).sum()),
            "yawn_events": int(len({(v, e) for v, e in zip(np.concatenate(yawn_parts["videos"]), np.concatenate(yawn_parts["event"])) if e >= 0})),
            "hand_covered_frames": int(len(hand)),
            "eye_closed_frames": int((eye_labels_all == 0).sum()),
            "eye_open_frames": int((eye_labels_all == 1).sum()),
        }
    write_json(DMD_DIR / "split_summary.json", {
        "source": meta["source"],
        "split_rule": f"Chia THEO TÀI XẾ (13 người, phiên lặp của cùng người vào cùng tập); tìm ngẫu nhiên 40.000 phương án gần 60/20/20 số khung ngáp, không ngáp và mắt nhắm, val/test mỗi tập ≥ {MIN_HELDOUT_SUBJECTS} tài xế có ngáp; seed {SEED}",
        "yawn_labeling": {
            "yawn_visible": f"Khung trong khoảng 'Yawning without hand' do người gán nhãn DMD, MAR ≥ {YAWN_MAR_MIN} (bỏ pha bắt đầu/kết thúc khi miệng chưa mở)",
            "no_yawn": f"Khung ngoài mọi khoảng ngáp, cách khoảng ngáp > {NEGATIVE_GUARD_FRAMES} khung; giữ nguyên mọi MAR (nói chuyện, cười là mẫu âm khó thật)",
            "yawn_hand_covered": "Khoảng 'Yawning with hand': miệng bị tay che, không huấn luyện, chỉ báo cáo tỷ lệ mô hình báo ngáp",
            "min_mouth_px": MIN_MOUTH_PX,
        },
        "eye_labeling": "eyes_state/close → closed, eyes_state/open → open (bỏ opening/closing/undefined); 2 mắt mỗi khung, xác suất trung bình",
        "split_cost": round(cost, 6),
        "assignment": assignment,
        "subjects": subjects,
        "split_counts": counts,
    })
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
