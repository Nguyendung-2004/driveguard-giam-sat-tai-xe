import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

from common import seed_everything, write_json
from eye_v2_common import load_source_split as load_v2_source
from models import build_model, count_parameters
from paths import PROCESSED_DIR, SEED
from train import DEFAULT_LR, evaluate, gaussian_kernel
from train_eye_v2 import CLASSES, augment_v2, crop_labels

EYE_V3_DIR = PROCESSED_DIR / "eye_state_v3"
DMD_CACHE_DIR = PROCESSED_DIR / "dmd" / "cache"
SOURCES = ["coe", "mrl", "ezra", "dmd"]
VAL_WEIGHTS = {"coe": 0.25, "mrl": 0.35, "ezra": 0.15, "dmd": 0.25}
TRAIN_MIX = {"coe": 0.30, "mrl": 0.35, "ezra": 0.10, "dmd": 0.25}


def load_source(source, split):
    if source != "dmd":
        return load_v2_source(source, split)
    data = np.load(DMD_CACHE_DIR / f"dmd_eye_{split}_64x64.npz", allow_pickle=True)
    return {key: data[key] for key in data.files}


def weighted_score(per_source):
    return sum(VAL_WEIGHTS[source] * per_source[source]["f1_macro"] for source in SOURCES)


def train_once(args, batch_size, device, train, val):
    seed_everything(SEED)
    model = build_model(args.arch, len(CLASSES)).to(device)
    lr = args.lr or DEFAULT_LR[args.arch]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(args.samples_per_epoch / batch_size)
    total_steps = steps_per_epoch * args.epochs

    def schedule(step):
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        progress = (step - steps_per_epoch) / max(1, total_steps - steps_per_epoch)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    kernel = gaussian_kernel(device)
    pools = {source: (torch.from_numpy(train[source]["x"]), torch.from_numpy(crop_labels(train[source]))) for source in SOURCES}
    generator = torch.Generator().manual_seed(SEED)
    out_dir = EYE_V3_DIR / "runs" / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score, best_epoch, stale = None, -1, 0
    history = []
    started = time.time()
    per_source_count = {source: int(round(args.samples_per_epoch * TRAIN_MIX[source])) for source in SOURCES}
    for epoch in range(1, args.epochs + 1):
        model.train()
        xs, ys = [], []
        for source in SOURCES:
            pool_x, pool_y = pools[source]
            index = torch.randint(0, len(pool_x), (per_source_count[source],), generator=generator)
            xs.append(pool_x[index])
            ys.append(pool_y[index])
        epoch_x, epoch_y = torch.cat(xs), torch.cat(ys)
        order = torch.randperm(len(epoch_x), generator=generator)
        running_loss, running_correct, seen = 0.0, 0, 0
        epoch_start = time.time()
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if len(indices) < 2:
                continue
            batch = epoch_x[indices].to(device, non_blocking=True)
            target = epoch_y[indices].to(device, non_blocking=True)
            with torch.no_grad():
                batch = augment_v2(batch, kernel)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(batch)
                loss = criterion(logits, target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach()) * len(indices)
            running_correct += int((logits.detach().argmax(dim=1) == target).sum())
            seen += len(indices)
        per_source = {source: evaluate(model, val[source], device, CLASSES)[0] for source in SOURCES}
        score = weighted_score(per_source)
        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / seen, 6),
            "train_accuracy": round(running_correct / seen, 6),
            "val_weighted_f1": round(score, 6),
            "val_by_source": {s: {"accuracy": per_source[s]["accuracy"], "f1_macro": per_source[s]["f1_macro"], "loss": per_source[s]["loss"]} for s in SOURCES},
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - epoch_start, 2),
        }
        history.append(record)
        improved = best_score is None or score > best_score + 1e-4
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
        print(
            f"[eye_v3/{args.arch}] epoch {epoch} loss {record['train_loss']:.4f} val_w {score:.4f} "
            + " ".join(f"{s} {per_source[s]['f1_macro']:.4f}" for s in SOURCES)
            + f" {record['seconds']}s{' *' if improved else ''}",
            flush=True,
        )
        if stale >= args.patience:
            break
    return model, history, best_epoch, time.time() - started, out_dir, lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--samples-per-epoch", type=int, default=64000)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    train = {source: load_source(source, "train") for source in SOURCES}
    val = {source: load_source(source, "val") for source in SOURCES}
    batch_size = args.batch_size
    while True:
        try:
            model, history, best_epoch, seconds, out_dir, lr = train_once(args, batch_size, device, train, val)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 16:
                raise
            batch_size //= 2
            print(f"CUDA OOM, giảm batch size còn {batch_size}", flush=True)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    val_best = {source: evaluate(model, val[source], device, CLASSES)[0] for source in SOURCES}
    summary = {
        "task": "eye_state",
        "version": "3",
        "arch": args.arch,
        "parameters": count_parameters(model),
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "samples_per_epoch": args.samples_per_epoch,
        "train_mix": TRAIN_MIX,
        "val_weights": VAL_WEIGHTS,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_seconds": round(seconds, 1),
        "train_crops": {source: int(len(train[source]["x"])) for source in SOURCES},
        "val_images": {source: int(len(val[source]["labels"])) for source in SOURCES},
        "val_torch_by_source": val_best,
        "val_weighted_f1": round(weighted_score(val_best), 6),
        "history": history,
    }
    write_json(out_dir / "train_summary.json", summary)
    print(f"Hoàn tất {args.arch}: best epoch {best_epoch}, val có trọng số {summary['val_weighted_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
