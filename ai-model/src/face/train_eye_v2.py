import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import runs_dir, seed_everything, write_json
from eye_v2_common import SOURCES, TRAIN_MIX, V2_DIR, VAL_WEIGHTS, load_source_split
from models import build_model, count_parameters
from paths import SEED
from train import DEFAULT_LR, evaluate, gaussian_kernel

CLASSES = ["closed", "open"]


def uniform(count, low, high, device, shape=(1, 1, 1)):
    return low + (high - low) * torch.rand(count, *shape, device=device)


def geometric(images):
    count, device = images.shape[0], images.device
    flip = torch.rand(count, device=device) < 0.5
    angle = (torch.rand(count, device=device) * 2 - 1) * math.radians(15)
    zoom = torch.exp((torch.rand(count, device=device) * 2 - 1) * math.log(1.3))
    shift = (torch.rand(count, 2, device=device) * 2 - 1) * 0.10
    direction = torch.where(flip, -1.0, 1.0)
    theta = torch.zeros(count, 2, 3, device=device)
    theta[:, 0, 0] = torch.cos(angle) * zoom * direction
    theta[:, 0, 1] = -torch.sin(angle) * zoom
    theta[:, 1, 0] = torch.sin(angle) * zoom * direction
    theta[:, 1, 1] = torch.cos(angle) * zoom
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)


def coordinate_grid(images):
    height, width = images.shape[-2:]
    ys = torch.linspace(-1.0, 1.0, height, device=images.device).view(1, 1, height, 1)
    xs = torch.linspace(-1.0, 1.0, width, device=images.device).view(1, 1, 1, width)
    return ys, xs


def glasses_frame(images, probability):
    count = images.shape[0]
    chosen = torch.rand(count, device=images.device) < probability
    if not chosen.any():
        return images
    part = images[chosen]
    n = part.shape[0]
    ys, xs = coordinate_grid(part)
    slope = uniform(n, -0.25, 0.25, part.device)
    offset = uniform(n, -0.85, -0.35, part.device) * torch.where(torch.rand(n, 1, 1, 1, device=part.device) < 0.7, 1.0, -1.0)
    thickness = uniform(n, 0.03, 0.08, part.device)
    mask = (torch.abs(ys - (slope * xs + offset)) < thickness).float()
    value = torch.where(torch.rand(n, 1, 1, 1, device=part.device) < 0.75, uniform(n, 0.0, 0.15, part.device), uniform(n, 0.8, 1.0, part.device))
    alpha = uniform(n, 0.5, 0.9, part.device)
    images[chosen] = part * (1 - mask * alpha) + value * mask * alpha
    return images


def pseudo_infrared(images, probability):
    count = images.shape[0]
    chosen = torch.rand(count, device=images.device) < probability
    if not chosen.any():
        return images
    part = images[chosen]
    n = part.shape[0]
    mean = part.mean(dim=(1, 2, 3), keepdim=True)
    contrast = uniform(n, 0.45, 0.85, part.device)
    lift = uniform(n, 0.05, 0.25, part.device)
    part = ((part - mean) * contrast + mean) * (1 - lift) + lift * 0.6
    ys, xs = coordinate_grid(part)
    glint = torch.rand(n, 1, 1, 1, device=part.device) < 0.6
    cy = uniform(n, -0.35, 0.35, part.device)
    cx = uniform(n, -0.45, 0.45, part.device)
    radius = uniform(n, 0.03, 0.12, part.device)
    blob = torch.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * radius ** 2)) * uniform(n, 0.5, 1.0, part.device)
    part = torch.where(glint, part + blob, part)
    images[chosen] = part.clamp(0.0, 1.0)
    return images


def blur(images, kernel, probability):
    count = images.shape[0]
    chosen = torch.rand(count, device=images.device) < probability
    if chosen.any():
        part = images[chosen]
        repeats = int(torch.randint(1, 3, (1,)).item())
        for _ in range(repeats):
            part = F.conv2d(F.pad(part, (2, 2, 2, 2), mode="replicate"), kernel)
        images[chosen] = part
    motion = torch.rand(count, device=images.device) < probability * 0.35
    if motion.any():
        box = torch.full((1, 1, 1, 5), 0.2, device=images.device)
        images[motion] = F.conv2d(F.pad(images[motion], (2, 2, 0, 0), mode="replicate"), box)
    return images


def low_resolution(images, probability):
    count = images.shape[0]
    chosen = torch.rand(count, device=images.device) < probability
    if chosen.any():
        height, width = images.shape[-2:]
        factor = int(torch.randint(2, 5, (1,)).item())
        small = F.interpolate(images[chosen], size=(max(8, height // factor), max(8, width // factor)), mode="area")
        images[chosen] = F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)
    return images


def photometric(images):
    count, device = images.shape[0], images.device
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    contrast = uniform(count, 0.7, 1.35, device)
    brightness = uniform(count, -0.15, 0.15, device)
    images = ((images - mean) * contrast + mean + brightness).clamp(0.0, 1.0)
    gamma = torch.exp(uniform(count, -0.4, 0.4, device))
    images = images.clamp_min(1e-4) ** gamma
    dark = torch.rand(count, 1, 1, 1, device=device) < 0.2
    images = torch.where(dark, images * uniform(count, 0.3, 0.65, device), images)
    sigma = uniform(count, 0.0, 0.035, device) + dark.float() * uniform(count, 0.0, 0.03, device)
    images = images + torch.randn_like(images) * sigma
    return images.clamp(0.0, 1.0)


def augment_v2(batch, kernel):
    images = batch * 0.5 + 0.5
    images = geometric(images)
    images = glasses_frame(images, 0.10)
    images = pseudo_infrared(images, 0.25)
    images = blur(images, kernel, 0.30)
    images = low_resolution(images, 0.25)
    images = photometric(images)
    return (images - 0.5) / 0.5


def crop_labels(data):
    return data["labels"][data["image_index"]]


def weighted_score(per_source):
    return sum(VAL_WEIGHTS[source] * per_source[source]["f1_macro"] for source in SOURCES)


def train_once(args, batch_size, device, train, val):
    seed_everything(SEED)
    model = build_model(args.arch, len(CLASSES)).to(device)
    lr = args.lr or DEFAULT_LR[args.arch]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(args.samples_per_epoch / batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = steps_per_epoch

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    kernel = gaussian_kernel(device)
    pools = {source: (torch.from_numpy(train[source]["x"]), torch.from_numpy(crop_labels(train[source]))) for source in SOURCES}
    generator = torch.Generator().manual_seed(SEED)
    out_dir = V2_DIR / "runs" / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = None
    best_epoch = -1
    history = []
    stale = 0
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
        epoch_x = torch.cat(xs)
        epoch_y = torch.cat(ys)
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
            "val_loss": round(sum(VAL_WEIGHTS[s] * per_source[s]["loss"] for s in SOURCES), 6),
            "val_accuracy": round(sum(VAL_WEIGHTS[s] * per_source[s]["accuracy"] for s in SOURCES), 6),
            "val_f1_macro": round(score, 6),
            "val_by_source": {s: {"accuracy": per_source[s]["accuracy"], "f1_macro": per_source[s]["f1_macro"], "loss": per_source[s]["loss"]} for s in SOURCES},
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - epoch_start, 2),
        }
        history.append(record)
        improved = best_score is None or score > best_score + 1e-4
        if improved:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
        print(
            f"[eye_v2/{args.arch}] epoch {epoch} loss {record['train_loss']:.4f} acc {record['train_accuracy']:.4f} val_w {score:.4f} "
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
    train = {source: load_source_split(source, "train") for source in SOURCES}
    val = {source: load_source_split(source, "val") for source in SOURCES}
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
        "version": "2",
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
