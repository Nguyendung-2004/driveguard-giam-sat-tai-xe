import argparse
import re
from multiprocessing import Pool

import cv2
import numpy as np
import pyarrow.parquet as pq

from common import CHECKPOINT_DIR, PROCESSED_DIR, RAW_DIR, onnx_logits_from_uint8, read_json, softmax_np, write_json
from tasks import TASKS

OUTPUT_DIR = PROCESSED_DIR / "smoking"
EVAL_SIZE = 224
MAX_STATEFARM = 1500

_landmarker = None


def init_worker():
    global _landmarker
    import os

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["GLOG_minloglevel"] = "2"
    from dgcore.face_geometry import FaceLandmarker

    _landmarker = FaceLandmarker(static_image_mode=True)


def crop_bytes(raw):
    from dgcore.face_geometry import crop_regions

    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    crops = crop_regions(frame, _landmarker.detect(frame), "face_wide")
    if not crops:
        return None
    rgb = cv2.cvtColor(crops[0], cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_AREA)


ROLES = {
    "statefarm_val_drivers": "chon_mo_hinh",
    "statefarm_test_drivers": "bao_cao",
    "qode_webcam_yawning": "bao_cao",
}


def statefarm_bytes(split):
    meta = read_json(PROCESSED_DIR / "behavior" / "split_meta.json")
    paths = meta["paths"][split]
    rng = np.random.default_rng(42)
    chosen = sorted(rng.choice(len(paths), size=min(MAX_STATEFARM, len(paths)), replace=False).tolist())
    return [(RAW_DIR / "statefarm" / paths[i]).read_bytes() for i in chosen]


def qode_webcam_bytes():
    items = []
    pattern = re.compile(r"^adv_")
    for path in sorted((RAW_DIR / "qode" / "data").glob("*.parquet")):
        table = pq.read_table(path)
        for item in table.column("image").to_pylist():
            if pattern.match(item.get("path") or ""):
                items.append(item["bytes"])
    return items


def build():
    loaders = {
        "statefarm_val_drivers": lambda: statefarm_bytes("val"),
        "statefarm_test_drivers": lambda: statefarm_bytes("test"),
        "qode_webcam_yawning": qode_webcam_bytes,
    }
    meta_path = OUTPUT_DIR / "ood_meta.json"
    summary = read_json(meta_path) if meta_path.exists() else {}
    with Pool(6, initializer=init_worker) as pool:
        for name, loader in loaders.items():
            if name in summary and (OUTPUT_DIR / f"ood_{name}_images.npy").exists():
                print(name, "đã có, bỏ qua", flush=True)
                continue
            blobs = loader()
            crops = [crop for crop in pool.imap(crop_bytes, blobs, chunksize=8) if crop is not None]
            array = np.stack(crops).astype(np.uint8) if crops else np.zeros((0, EVAL_SIZE, EVAL_SIZE, 3), dtype=np.uint8)
            np.save(OUTPUT_DIR / f"ood_{name}_images.npy", array)
            summary[name] = {"images": len(blobs), "faces_detected": int(len(array))}
            print(name, summary[name], flush=True)
    write_json(meta_path, summary)


def evaluate():
    task = TASKS["smoking"]
    meta = read_json(OUTPUT_DIR / "ood_meta.json")
    threshold = 0.6
    report = {
        "muc_dich": "Đánh giá theo nguồn: ảnh trong xe / webcam không có người hút thuốc (chỉ có lớp âm) dùng để đo tỷ lệ cảnh báo giả của mô hình smoking. Không dùng để huấn luyện. Nguồn vai trò 'chon_mo_hinh' (tài xế val State Farm) chỉ dùng làm ràng buộc khi chọn kiến trúc; nguồn 'bao_cao' (tài xế test State Farm, webcam Qode) chỉ để báo cáo.",
        "nguong_xac_suat": threshold,
        "nguon": {name: dict(info, vai_tro=ROLES.get(name, "bao_cao")) for name, info in meta.items()},
        "ket_qua": {},
    }
    for architecture in task["architectures"]:
        onnx_path = CHECKPOINT_DIR / f"smoking_{architecture}_fp32.onnx"
        if not onnx_path.exists():
            continue
        rows = {}
        for name in meta:
            images = np.load(OUTPUT_DIR / f"ood_{name}_images.npy")
            if len(images) == 0:
                continue
            probabilities = softmax_np(onnx_logits_from_uint8(onnx_path, images))[:, 1]
            rows[name] = {
                "so_mau": int(len(images)),
                "specificity_argmax": round(float((probabilities < 0.5).mean()), 4),
                "ty_le_canh_bao_gia_nguong": round(float((probabilities >= threshold).mean()), 4),
                "xac_suat_smoking_trung_binh": round(float(probabilities.mean()), 4),
            }
        report["ket_qua"][architecture] = rows
        print(architecture, rows, flush=True)
    write_json(OUTPUT_DIR / "extra_findings.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["build", "evaluate"])
    args = parser.parse_args()
    if args.step == "build":
        build()
    else:
        evaluate()


if __name__ == "__main__":
    main()
