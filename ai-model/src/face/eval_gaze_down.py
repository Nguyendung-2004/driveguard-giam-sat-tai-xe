import argparse
import time

import cv2
import numpy as np
import pandas as pd

from common import PALETTE, read_json, setup_matplotlib, write_json
from eye_v2_common import MPII_RAW_DIR, V2_DIR
from onnx_tools import make_session
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, PROCESSED_DIR, SEED

BINS = [-90.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 90.0]
BIN_LABELS = ["< 0°", "0–5°", "5–10°", "10–15°", "15–20°", "20–25°", "≥ 25°"]
HEAD_BINS = [-90.0, -20.0, -10.0, 0.0, 10.0, 20.0, 90.0]
HEAD_LABELS = ["< −20°", "−20…−10°", "−10…0°", "0…10°", "10…20°", "≥ 20°"]
EAR_BINS = [0.0, 0.15, 0.21, 0.25, 0.30, 1.0]
EAR_LABELS = ["< 0,15", "0,15–0,21", "0,21–0,25", "0,25–0,30", "≥ 0,30"]
EAR_THRESHOLD = 0.21
MPII_EYES = ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))
SPEC = {"input_size": [64, 64], "color": "gray", "mean": [0.5], "std": [0.5]}


def model_table():
    table = {
        "v1_fp32": MODELS_DIR / "_archive" / "eye_state_v1_fp32.onnx",
        "v1_int8": MODELS_DIR / "_archive" / "eye_state_v1_int8.onnx",
    }
    spec = read_json(MODELS_DIR / "eye_state.json")
    if spec.get("version", "1").startswith("2"):
        table["v2_fp32"] = MODELS_DIR / spec["onnx_fp32"]
        if spec.get("onnx_int8"):
            table["v2_int8"] = MODELS_DIR / spec["onnx_int8"]
    return table, spec


def read_mpii_annotations():
    rows = []
    root = MPII_RAW_DIR / "MPIIGaze" / "Data" / "Original"
    for participant in sorted(root.glob("p*")):
        for day in sorted(participant.glob("day*")):
            annotation = day / "annotation.txt"
            if not annotation.exists():
                continue
            images = sorted(day.glob("*.jpg"))
            values = np.loadtxt(annotation, ndmin=2)
            if len(values) != len(images):
                continue
            target = values[:, 26:29]
            eyes = (values[:, 35:38] + values[:, 38:41]) / 2.0
            gaze = target - eyes
            down = np.degrees(np.arctan2(gaze[:, 1], np.sqrt(gaze[:, 0] ** 2 + gaze[:, 2] ** 2)))
            for image, angle, row in zip(images, down, values):
                rows.append({"participant": participant.name, "day": day.name, "path": str(image), "gaze_down_deg": float(angle), "landmarks": row[:24].reshape(12, 2).astype(np.float32)})
    return pd.DataFrame(rows)


def sample_by_bins(frame, per_bin):
    frame = frame.copy()
    frame["bin"] = pd.cut(frame["gaze_down_deg"], BINS, labels=BIN_LABELS, right=False)
    parts = []
    for _, part in frame.groupby("bin", observed=True):
        parts.append(part.sample(n=min(per_bin, len(part)), random_state=SEED))
    return pd.concat(parts).reset_index(drop=True)


def rates(frame, group_column, labels, model_names):
    output = {}
    for label in labels:
        part = frame[frame[group_column] == label]
        if part.empty:
            continue
        entry = {"images": int(len(part))}
        for name in model_names:
            entry[f"{name}_closed_rate"] = round(float((part[f"p_closed_{name}"] > 0.5).mean()), 6)
            entry[f"{name}_mean_p_closed"] = round(float(part[f"p_closed_{name}"].mean()), 6)
        if "ear" in part:
            entry["ear_below_0_21_rate"] = round(float((part["ear"] < EAR_THRESHOLD).mean()), 6)
            entry["ear_mean"] = round(float(part["ear"].mean()), 6)
        output[label] = entry
    return output


def closed_rates(frame, names):
    return {f"{name}_closed_rate": round(float((frame[f"p_closed_{name}"] > 0.5).mean()), 6) for name in names}


def evaluate_mpii(sessions, per_bin):
    from dgcore.face_geometry import crop_square, eye_aspect_ratio, eye_box
    from dgcore.preprocess import prepare_batch, softmax

    annotations = read_mpii_annotations()
    sample = sample_by_bins(annotations, per_bin)
    records = []
    crops_for_figure = []
    started = time.time()
    for index, row in enumerate(sample.itertuples(index=False), 1):
        frame = cv2.imread(row.path, cv2.IMREAD_COLOR)
        points = row.landmarks
        crops = [crop_square(frame, eye_box(points, indices, 1.8)) for indices in MPII_EYES]
        batch = prepare_batch(crops, SPEC)
        ears = [eye_aspect_ratio(points, indices) for indices in MPII_EYES]
        record = {
            "participant": row.participant,
            "day": row.day,
            "path": row.path,
            "gaze_down_deg": row.gaze_down_deg,
            "bin": row.bin,
            "ear": float(np.mean(ears)),
            "eye_width_px": float(np.linalg.norm(points[0] - points[3])),
            "black_fraction": float(np.mean([np.mean(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 3) for crop in crops])),
        }
        for name, session in sessions.items():
            record[f"p_closed_{name}"] = float(softmax(session.run(["logits"], {"input": batch})[0]).mean(axis=0)[0])
        records.append(record)
        crops_for_figure.append(cv2.cvtColor(crops[0], cv2.COLOR_BGR2GRAY))
        if index % 1000 == 0:
            print(f"MPIIGaze {index}/{len(sample)} {time.time() - started:.0f}s", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(V2_DIR / "mpiigaze_gaze_down_predictions.csv", index=False)
    names = list(sessions)
    frame["ear_bin"] = pd.cut(frame["ear"], EAR_BINS, labels=EAR_LABELS, right=False)
    wide_open = frame[frame["ear"] >= EAR_THRESHOLD]
    down = frame[frame["gaze_down_deg"] >= 15.0]
    by_participant = {participant: {"images": int(len(part)), **closed_rates(part, names)} for participant, part in frame.groupby("participant")}
    report = {
        "dataset": "MPIIGaze (Zhang et al., CVPR 2015), Data/Original: ảnh webcam laptop thật 1280×720 của 15 người trong sinh hoạt hằng ngày, mắt mở nhìn điểm trên màn hình. Ảnh gốc đã bị che đen toàn bộ trừ dải vùng mắt (ẩn danh).",
        "license": "CC BY-NC-SA 4.0 — chỉ dùng đánh giá, không huấn luyện, không dùng chọn mô hình",
        "crop": "Vì ảnh chỉ còn dải mắt nên FaceMesh chỉ phát hiện ~29% ảnh (thử 140 ảnh). Dùng 6 điểm mí mắt có sẵn của dataset (cột 1–24, thứ tự khóe–mí trên–mí trên–khóe–mí dưới–mí dưới, trùng thứ tự RIGHT_EYE/LEFT_EYE của dgcore) đưa vào đúng dgcore.face_geometry.eye_box(scale 1,8) + crop_square, rồi prepare_batch. EAR tính bằng dgcore.face_geometry.eye_aspect_ratio trên cùng 6 điểm.",
        "gaze_angle": "Góc nhìn xuống = atan2(g_y, sqrt(g_x² + g_z²)) với g = điểm nhìn 3D (cột 27–29) − trung điểm 2 tâm mắt 3D (cột 36–41), hệ tọa độ camera (y hướng xuống). 0° = nhìn ngang tầm camera, dương = nhìn xuống (màn hình laptop nằm dưới camera).",
        "label_assumption": "Mọi ảnh coi là mắt MỞ (người tham gia được yêu cầu nhìn điểm mục tiêu); có thể lẫn một ít khung chớp mắt nên tỷ lệ báo nhắm là cận trên của lỗi.",
        "sampling": f"Tối đa {per_bin} ảnh mỗi khoảng góc nhìn, chọn ngẫu nhiên seed {SEED} từ {len(annotations)} ảnh",
        "decision_rule": "báo nhắm khi trung bình p_closed 2 mắt > 0,5",
        "images_evaluated": int(len(frame)),
        "eye_width_px_median": round(float(frame["eye_width_px"].median()), 2),
        "crop_black_fraction_mean": round(float(frame["black_fraction"].mean()), 4),
        "gaze_down_range_deg": [round(float(frame["gaze_down_deg"].min()), 2), round(float(frame["gaze_down_deg"].max()), 2)],
        "overall": {"images": int(len(frame)), **closed_rates(frame, names), "ear_below_0_21_rate": round(float((frame["ear"] < EAR_THRESHOLD).mean()), 6)},
        "gaze_down_ge_15deg": {"images": int(len(down)), **closed_rates(down, names), "ear_below_0_21_rate": round(float((down["ear"] < EAR_THRESHOLD).mean()), 6)},
        "ear_ge_0_21_only": {"images": int(len(wide_open)), **closed_rates(wide_open, names)},
        "by_gaze_down_angle": rates(frame, "bin", BIN_LABELS, names),
        "by_ear": rates(frame, "ear_bin", EAR_LABELS, names),
        "by_participant": by_participant,
        "corr_gaze_down_vs_ear": round(float(np.corrcoef(frame["gaze_down_deg"], frame["ear"])[0, 1]), 4),
    }
    return report, frame, crops_for_figure


def evaluate_coe_open(sessions):
    from data_arrays import aggregate_probabilities
    from export_eval import softmax_np
    from onnx_tools import run_session

    manifest = pd.read_csv(PROCESSED_DIR / "eye_state" / "manifest.csv")
    test = manifest[(manifest["face_detected"] == 1) & (manifest["split"] == "test")].reset_index(drop=True)
    data = np.load(PROCESSED_DIR / "eye_state" / "cache" / "eye_test_64x64.npz", allow_pickle=True)
    assert list(data["uids"]) == test["uid"].tolist()
    frame = test[["uid", "label", "pitch", "ear"]].copy()
    for name, session in sessions.items():
        logits = run_session(session, data["x"], batch_size=512).astype(np.float64)
        frame[f"p_closed_{name}"] = aggregate_probabilities(softmax_np(logits), data["image_index"], len(test))[:, 0]
    open_eyes = frame[frame["label"] == "open"].copy()
    open_eyes["head_bin"] = pd.cut(open_eyes["pitch"], HEAD_BINS, labels=HEAD_LABELS, right=False)
    return {
        "dataset": "closed-open-eyes test, chỉ ảnh mắt mở (ảnh AI)",
        "grouping": "Theo góc pitch đầu từ dgcore.face_geometry.head_pose (dataset không có nhãn hướng nhìn)",
        "open_images": int(len(open_eyes)),
        "by_facemesh_head_pitch": rates(open_eyes, "head_bin", HEAD_LABELS, list(sessions)),
    }


def plot(plt, report, names, path):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for axis, key, xlabel, title in (
        (axes[0], "by_gaze_down_angle", "Góc nhìn xuống so với camera", "Theo góc nhìn xuống"),
        (axes[1], "by_ear", "EAR (tính từ 6 điểm mí mắt của MPIIGaze)", "Theo độ mở mí mắt EAR"),
    ):
        table = report["mpiigaze"][key]
        labels = list(table)
        positions = np.arange(len(labels))
        width = 0.8 / len(names)
        for index, name in enumerate(names):
            values = [table[label][f"{name}_closed_rate"] for label in labels]
            axis.bar(positions + (index - (len(names) - 1) / 2) * width, values, width, color=PALETTE[index], label=name.replace("_", " ").upper())
        if key == "by_gaze_down_angle":
            axis.plot(positions, [table[label]["ear_below_0_21_rate"] for label in labels], color=PALETTE[5], marker="o", linewidth=1.4, label="Luật EAR < 0,21")
        axis.set_xticks(positions, labels, fontsize=8)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Tỷ lệ bị báo mắt nhắm (thực tế mắt mở)")
        axis.set_title(f"MPIIGaze: {title}")
        axis.set_ylim(0, 1.0)
        axis.legend(fontsize=8)
        axis.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    figure.suptitle("Ca nhìn xuống: tỷ lệ báo nhắm giả của eye_state v1 và v2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_samples(plt, frame, crops, names, path, per_row=10):
    chosen = frame[frame["gaze_down_deg"] >= 20.0].sample(n=min(20, int((frame["gaze_down_deg"] >= 20.0).sum())), random_state=SEED)
    figure, axes = plt.subplots(2, per_row, figsize=(per_row * 1.5, 3.9))
    for axis, (index, row) in zip(axes.flatten(), chosen.iterrows()):
        axis.imshow(cv2.resize(crops[index], (64, 64), interpolation=cv2.INTER_AREA), cmap="gray", vmin=0, vmax=255)
        text = f"{row['gaze_down_deg']:.0f}°\n" + " ".join(f"{name.split('_')[0]}:{row[f'p_closed_{name}']:.2f}" for name in names if name.endswith("fp32"))
        axis.set_title(text, fontsize=6)
        axis.axis("off")
    for axis in axes.flatten()[len(chosen):]:
        axis.axis("off")
    figure.suptitle("MPIIGaze nhìn xuống ≥ 20°: vùng mắt (trái) và p_closed FP32 của v1/v2")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bin", type=int, default=700)
    args = parser.parse_args()
    table, spec = model_table()
    sessions = {name: make_session(path, threads=4) for name, path in table.items()}
    mpii, frame, crops = evaluate_mpii(sessions, args.per_bin)
    report = {
        "name": "eye_state",
        "models": {name: path.name for name, path in table.items()},
        "v2_version": spec.get("version"),
        "mpiigaze": mpii,
        "closed_open_eyes_open_test": evaluate_coe_open(sessions),
        "mrl_note": "MRL Eye Dataset không có thuộc tính hướng nhìn (tên file chỉ gồm người, giới tính, kính, trạng thái mắt, phản xạ, ánh sáng, cảm biến) nên không tách được ca nhìn xuống trên MRL.",
    }
    write_json(METRICS_DIR / "eye_state_gaze_down.json", report)
    comparison_path = METRICS_DIR / "eye_state_v1_vs_v2.json"
    if comparison_path.exists():
        comparison = read_json(comparison_path)
        comparison["gaze_down"] = {
            "source": "reports/metrics/eye_state_gaze_down.json",
            "mpiigaze_overall": mpii["overall"],
            "mpiigaze_gaze_down_ge_15deg": mpii["gaze_down_ge_15deg"],
            "mpiigaze_by_gaze_down_angle": mpii["by_gaze_down_angle"],
        }
        write_json(comparison_path, comparison)
    plt = setup_matplotlib()
    plot(plt, report, list(sessions), FIGURES_DIR / "eye_state_v2_gaze_down.png")
    plot_samples(plt, frame, crops, list(sessions), FIGURES_DIR / "eye_state_v2_gaze_down_samples.png")
    print(mpii["overall"])
    print(mpii["gaze_down_ge_15deg"])
    for label, entry in mpii["by_gaze_down_angle"].items():
        print(label, entry)


if __name__ == "__main__":
    main()
