import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import classification_metrics, runs_dir, seed_everything, write_json
from data_arrays import aggregate_probabilities, class_names, load_split_arrays
from models import build_model, count_parameters
from paths import SEED

DEFAULT_LR = {"small_cnn": 2e-3, "mobilenet_v3_small": 1e-3, "resnet18": 5e-4, "efficientnet_b0": 1e-3}


def gaussian_kernel(device):
    values = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device)
    kernel = torch.outer(values, values)
    return (kernel / kernel.sum()).view(1, 1, 5, 5)


def augment(batch, kernel):
    count = batch.shape[0]
    device = batch.device
    images = batch * 0.5 + 0.5
    flip = torch.rand(count, device=device) < 0.5
    angle = (torch.rand(count, device=device) * 2 - 1) * math.radians(15)
    scale = 1.0 + (torch.rand(count, device=device) * 2 - 1) * 0.15
    shift = (torch.rand(count, 2, device=device) * 2 - 1) * 0.08
    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    direction = torch.where(flip, -1.0, 1.0)
    theta = torch.zeros(count, 2, 3, device=device)
    theta[:, 0, 0] = cos * direction
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin * direction
    theta[:, 1, 1] = cos
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)
    blur = torch.rand(count, device=device) < 0.2
    if blur.any():
        blurred = F.conv2d(F.pad(images[blur], (2, 2, 2, 2), mode="replicate"), kernel)
        images[blur] = blurred
    low_res = torch.rand(count, device=device) < 0.2
    if low_res.any():
        height, width = images.shape[-2:]
        small = F.interpolate(images[low_res], size=(max(8, height // 2), max(8, width // 2)), mode="area")
        images[low_res] = F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    contrast = 1.0 + (torch.rand(count, 1, 1, 1, device=device) * 2 - 1) * 0.35
    brightness = (torch.rand(count, 1, 1, 1, device=device) * 2 - 1) * 0.15
    images = (images - mean) * contrast + mean + brightness
    images = images.clamp(0.0, 1.0)
    gamma = torch.exp((torch.rand(count, 1, 1, 1, device=device) * 2 - 1) * 0.35)
    images = images.clamp_min(1e-4) ** gamma
    noise = torch.rand(count, 1, 1, 1, device=device) * 0.04
    images = images + torch.randn_like(images) * noise
    images = images.clamp(0.0, 1.0)
    return (images - 0.5) / 0.5


def predict_crops(model, x, device, batch_size=1024):
    model.eval()
    outputs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size]).to(device, non_blocking=True)
            outputs.append(model(batch).float().cpu())
    return torch.cat(outputs).numpy()


def evaluate(model, arrays, device, classes):
    logits = predict_crops(model, arrays["x"], device)
    crop_probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    probabilities = aggregate_probabilities(crop_probabilities, arrays["image_index"], len(arrays["labels"]))
    labels = arrays["labels"]
    loss = float(-np.mean(np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-7, 1.0))))
    metrics = classification_metrics(labels, probabilities.argmax(axis=1), classes, probabilities)
    metrics["loss"] = round(loss, 6)
    return metrics, probabilities, logits


def train_once(args, batch_size, device, train, val, classes):
    seed_everything(SEED)
    model = build_model(args.arch, len(classes)).to(device)
    lr = args.lr or DEFAULT_LR[args.arch]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train["x"]) / batch_size)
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
    train_x = torch.from_numpy(train["x"])
    train_y = torch.from_numpy(train["labels"][train["image_index"]])
    generator = torch.Generator().manual_seed(SEED)
    out_dir = runs_dir(args.task, args.crop) / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    best_key = None
    best_epoch = -1
    history = []
    stale = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        running_loss = 0.0
        running_correct = 0
        seen = 0
        epoch_start = time.time()
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if len(indices) < 2:
                continue
            batch = train_x[indices].to(device, non_blocking=True)
            target = train_y[indices].to(device, non_blocking=True)
            batch = augment(batch, kernel)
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
        val_metrics, _, _ = evaluate(model, val, device, classes)
        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / seen, 6),
            "train_accuracy": round(running_correct / seen, 6),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - epoch_start, 2),
        }
        history.append(record)
        key = (val_metrics["f1_macro"], -val_metrics["loss"])
        improved = best_key is None or key[0] > best_key[0] + 1e-4 or (abs(key[0] - best_key[0]) <= 1e-4 and key[1] > best_key[1])
        if improved:
            best_key = key
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
        print(
            f"[{args.task}/{args.crop}/{args.arch}] epoch {epoch} loss {record['train_loss']:.4f} acc {record['train_accuracy']:.4f} "
            f"val_loss {record['val_loss']:.4f} val_acc {record['val_accuracy']:.4f} val_f1 {record['val_f1_macro']:.4f} "
            f"{record['seconds']}s{' *' if improved else ''}",
            flush=True,
        )
        if stale >= args.patience:
            break
    return model, history, best_epoch, time.time() - started, out_dir, lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--crop", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    classes = class_names(args.task)
    train = load_split_arrays(args.task, args.crop, "train")
    val = load_split_arrays(args.task, args.crop, "val")
    test = load_split_arrays(args.task, args.crop, "test")
    batch_size = args.batch_size
    while True:
        try:
            model, history, best_epoch, seconds, out_dir, lr = train_once(args, batch_size, device, train, val, classes)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 16:
                raise
            batch_size //= 2
            print(f"CUDA OOM, giảm batch size còn {batch_size}", flush=True)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    val_metrics, val_probabilities, _ = evaluate(model, val, device, classes)
    test_metrics, test_probabilities, _ = evaluate(model, test, device, classes)
    np.savez(
        out_dir / "torch_predictions.npz",
        val_probabilities=val_probabilities,
        val_labels=val["labels"],
        val_uids=val["uids"],
        test_probabilities=test_probabilities,
        test_labels=test["labels"],
        test_uids=test["uids"],
    )
    summary = {
        "task": args.task,
        "crop": args.crop,
        "arch": args.arch,
        "parameters": count_parameters(model),
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_seconds": round(seconds, 1),
        "train_crops": int(len(train["x"])),
        "train_images": int(len(train["labels"])),
        "val_images": int(len(val["labels"])),
        "test_images": int(len(test["labels"])),
        "val_torch": val_metrics,
        "test_torch": test_metrics,
        "history": history,
    }
    write_json(out_dir / "train_summary.json", summary)
    print(f"Hoàn tất {args.arch}: best epoch {best_epoch}, val f1 {val_metrics['f1_macro']:.4f}, test acc {test_metrics['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
