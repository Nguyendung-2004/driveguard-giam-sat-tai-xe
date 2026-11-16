import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

from common import seed_everything, write_json
from data_arrays import load_split_arrays
from models import build_model, count_parameters
from paths import PROCESSED_DIR, SEED
from train import DEFAULT_LR, evaluate, gaussian_kernel

CLASSES = ["no_yawn", "yawn"]


def uniform(count, low, high, device, shape=(1, 1, 1)):
    return low + (high - low) * torch.rand(count, *shape, device=device)


def geometric(images):
    import torch.nn.functional as F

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
    images[chosen] = (((part - mean) * contrast + mean) * (1 - lift) + lift * 0.6).clamp(0.0, 1.0)
    return images


def blur(images, kernel, probability):
    import torch.nn.functional as F

    count = images.shape[0]
    chosen = torch.rand(count, device=images.device) < probability
    if chosen.any():
        part = images[chosen]
        for _ in range(int(torch.randint(1, 3, (1,)).item())):
            part = F.conv2d(F.pad(part, (2, 2, 2, 2), mode="replicate"), kernel)
        images[chosen] = part
    motion = torch.rand(count, device=images.device) < probability * 0.35
    if motion.any():
        box = torch.full((1, 1, 1, 5), 0.2, device=images.device)
        images[motion] = F.conv2d(F.pad(images[motion], (2, 2, 0, 0), mode="replicate"), box)
    return images


def low_resolution(images, probability):
    import torch.nn.functional as F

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
    images = ((images - mean) * uniform(count, 0.7, 1.35, device) + mean + uniform(count, -0.15, 0.15, device)).clamp(0.0, 1.0)
    images = images.clamp_min(1e-4) ** torch.exp(uniform(count, -0.4, 0.4, device))
    dark = torch.rand(count, 1, 1, 1, device=device) < 0.2
    images = torch.where(dark, images * uniform(count, 0.3, 0.65, device), images)
    sigma = uniform(count, 0.0, 0.035, device) + dark.float() * uniform(count, 0.0, 0.03, device)
    return (images + torch.randn_like(images) * sigma).clamp(0.0, 1.0)
YAWN_V2_DIR = PROCESSED_DIR / "yawn_v2"
SOURCES = ["yp", "bigamma"]
VAL_WEIGHTS = {"yp": 0.5, "bigamma": 0.5}
TRAIN_MIX = {"yp": 0.55, "bigamma_neg": 0.30, "bigamma_pos": 0.15}


def load_source(source, split):
    if source == "yp":
        data = load_split_arrays("yawn", "mouth", split)
        return {"x": data["x"], "image_index": data["image_index"], "labels": data["labels"], "uids": data["uids"]}
    data = np.load(YAWN_V2_DIR / "cache" / f"bigamma_{split}_96x96.npz", allow_pickle=True)
    payload = {key: data[key] for key in data.files}
    payload["image_index"] = np.arange(len(payload["labels"]), dtype=np.int64)
    return payload


def augment_yawn(batch, kernel):
    images = batch * 0.5 + 0.5
    images = geometric(images)
    images = pseudo_infrared(images, 0.20)
    images = blur(images, kernel, 0.30)
    images = low_resolution(images, 0.25)
    images = photometric(images)
    return (images - 0.5) / 0.5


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
    yp_x = torch.from_numpy(train["yp"]["x"])
    yp_y = torch.from_numpy(train["yp"]["labels"][train["yp"]["image_index"]])
    big_x = torch.from_numpy(train["bigamma"]["x"])
    big_y = torch.from_numpy(train["bigamma"]["labels"])
    pools = {
        "yp": (yp_x, yp_y),
        "bigamma_neg": (big_x[big_y == 0], big_y[big_y == 0]),
        "bigamma_pos": (big_x[big_y == 1], big_y[big_y == 1]),
    }
    generator = torch.Generator().manual_seed(SEED)
    out_dir = YAWN_V2_DIR / "runs" / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score, best_epoch, stale = None, -1, 0
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        xs, ys = [], []
        for name, share in TRAIN_MIX.items():
            pool_x, pool_y = pools[name]
            index = torch.randint(0, len(pool_x), (int(round(args.samples_per_epoch * share)),), generator=generator)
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
                batch = augment_yawn(batch, kernel)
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
            "val_by_source": {s: {"accuracy": per_source[s]["accuracy"], "f1_macro": per_source[s]["f1_macro"], "loss": per_source[s]["loss"], "yawn_recall": per_source[s]["per_class"]["yawn"]["recall"], "no_yawn_recall": per_source[s]["per_class"]["no_yawn"]["recall"]} for s in SOURCES},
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
            f"[yawn_v2/{args.arch}] epoch {epoch} loss {record['train_loss']:.4f} val_w {score:.4f} "
            + " ".join(f"{s} f1 {per_source[s]['f1_macro']:.4f} rec_yawn {per_source[s]['per_class']['yawn']['recall']:.3f} spec {per_source[s]['per_class']['no_yawn']['recall']:.3f}" for s in SOURCES)
            + f" {record['seconds']}s{' *' if improved else ''}",
            flush=True,
        )
        if stale >= args.patience:
            break
    return model, history, best_epoch, time.time() - started, out_dir, lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--samples-per-epoch", type=int, default=24000)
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
        "task": "yawn",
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
        "train_samples": {"yp_images": int(len(train["yp"]["labels"])), "bigamma_frames": int(len(train["bigamma"]["labels"])), "bigamma_yawn_frames": int(train["bigamma"]["labels"].sum())},
        "val_torch_by_source": val_best,
        "val_weighted_f1": round(weighted_score(val_best), 6),
        "history": history,
    }
    write_json(out_dir / "train_summary.json", summary)
    print(f"Hoàn tất {args.arch}: best epoch {best_epoch}, val có trọng số {summary['val_weighted_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
