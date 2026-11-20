import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import PROCESSED, WEIGHTS_DIR, save_json

os.environ.setdefault("MLFLOW_TRACKING_URI", (PROCESSED / "mlruns").resolve().as_uri())


def cabin_albumentations_patch():
    import albumentations as A
    from ultralytics.data import augment

    original_init = augment.Albumentations.__init__

    def patched_init(self, p=1.0):
        original_init(self, p)
        if self.transform is None:
            return
        transforms = [
            A.ToGray(p=0.15),
            A.OneOf([A.MotionBlur(blur_limit=(3, 9)), A.Blur(blur_limit=(3, 7)), A.MedianBlur(blur_limit=5)], p=0.15),
            A.RandomBrightnessContrast(brightness_limit=(-0.45, 0.2), contrast_limit=(-0.35, 0.2), p=0.3),
            A.RandomGamma(gamma_limit=(70, 160), p=0.15),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.15),
            A.CLAHE(p=0.05),
            A.ImageCompression(quality_range=(35, 95), p=0.15),
        ]
        self.contains_spatial = False
        self.transform = A.Compose(transforms)

    augment.Albumentations.__init__ = patched_init


cabin_albumentations_patch()

CANDIDATES = {
    "yolov8n": "yolov8n.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
}

RUNS_DIR = PROCESSED / "runs"


def train_one(name, data_yaml, epochs, patience, batch, workers, imgsz, fraction, tag="", device="0", cache="ram"):
    from ultralytics import YOLO

    run_name = f"{tag}{name}"
    run_dir = RUNS_DIR / run_name
    best = run_dir / "weights" / "best.pt"
    if best.exists() and (run_dir / "_done.json").exists():
        print(f"{name} đã huấn luyện xong, bỏ qua", flush=True)
        return best
    model = YOLO(str(WEIGHTS_DIR / CANDIDATES[name]))
    start = time.time()
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        amp=device != "cpu",
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        seed=20260914,
        deterministic=False,
        cos_lr=True,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.5,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.05,
        fraction=fraction,
        cache=False if cache == "none" else cache,
        plots=True,
        verbose=True,
    )
    save_json(run_dir / "_done.json", {"seconds": round(time.time() - start, 1), "weights": CANDIDATES[name], "epochs_max": epochs, "patience": patience, "batch": batch, "imgsz": imgsz})
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(CANDIDATES))
    parser.add_argument("--data", default=str(PROCESSED / "dataset" / "data.yaml"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--cache", default="ram", choices=["ram", "disk", "none"])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    args.data = str(Path(args.data).resolve())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    os.chdir(PROCESSED)
    for name in args.models:
        print(f"== Huấn luyện {args.tag}{name}", flush=True)
        train_one(name, args.data, args.epochs, args.patience, args.batch, args.workers, args.imgsz, args.fraction, args.tag, args.device, args.cache)
    print("Hoàn tất huấn luyện", flush=True)


if __name__ == "__main__":
    sys.exit(main())
