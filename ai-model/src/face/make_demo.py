import argparse
import shutil

import numpy as np

from common import load_manifest, resolve, write_json
from paths import DEMO_DIR, SEED, TASKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--per-class", type=int, default=25)
    args = parser.parse_args()
    frame = load_manifest(args.task)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    target_root = DEMO_DIR / args.task
    if target_root.exists():
        shutil.rmtree(target_root)
    rng = np.random.default_rng(SEED)
    rows = []
    for class_name in TASKS[args.task]["classes"]:
        part = test[test["label"] == class_name]
        picks = part.iloc[np.sort(rng.choice(len(part), size=min(args.per_class, len(part)), replace=False))]
        out_dir = target_root / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for row in picks.itertuples(index=False):
            source = resolve(row.raw_path)
            target = out_dir / f"{row.uid}{source.suffix}"
            shutil.copyfile(source, target)
            rows.append({"file": f"{class_name}/{target.name}", "label": class_name, "uid": row.uid, "source": row.raw_path, "ear": round(float(row.ear), 4), "mar": round(float(row.mar), 4)})
    write_json(target_root / "demo_manifest.json", {
        "task": args.task,
        "note": "Ảnh gốc chưa cắt, lấy ngẫu nhiên (seed cố định) chỉ từ tập test, đều phát hiện được khuôn mặt bằng FaceLandmarker(static_image_mode=True).",
        "images": rows,
    })
    print(f"Đã tạo {len(rows)} ảnh demo cho {args.task} tại {target_root}")


if __name__ == "__main__":
    main()
