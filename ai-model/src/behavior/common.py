import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AI_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = AI_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = AI_ROOT / "data" / "raw"
PROCESSED_DIR = AI_ROOT / "data" / "processed"
DEMO_DIR = AI_ROOT / "data" / "demo"
MODELS_DIR = AI_ROOT / "models"
REPORTS_DIR = AI_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"
CHECKPOINT_DIR = AI_ROOT / "data" / "processed" / "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42

ARCHITECTURE_LABELS = {
    "mobilenet_v3_large": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
}


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now_iso():
    return datetime.now().replace(microsecond=0).isoformat()


def build_model(architecture, num_classes, pretrained=True):
    from torchvision import models

    if architecture == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Kiến trúc không hỗ trợ: {architecture}")
    return model


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


class GpuAugmenter:
    def __init__(self, output_size, horizontal_flip, rotation_deg=10.0, scale_range=(0.85, 1.2), translate=0.08,
                 brightness=0.3, contrast=0.3, saturation=0.3, grayscale_prob=0.1, erase_prob=0.25):
        self.output_size = output_size
        self.horizontal_flip = horizontal_flip
        self.rotation_deg = rotation_deg
        self.scale_range = scale_range
        self.translate = translate
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.grayscale_prob = grayscale_prob
        self.erase_prob = erase_prob

    def __call__(self, batch_uint8):
        x = batch_uint8.permute(0, 3, 1, 2).float().div_(255.0)
        count = x.shape[0]
        device = x.device
        angle = (torch.rand(count, device=device) * 2 - 1) * math.radians(self.rotation_deg)
        scale = torch.empty(count, device=device).uniform_(*self.scale_range)
        shift = (torch.rand(count, 2, device=device) * 2 - 1) * self.translate * 2
        cos = torch.cos(angle) / scale
        sin = torch.sin(angle) / scale
        theta = torch.zeros(count, 2, 3, device=device)
        theta[:, 0, 0] = cos
        theta[:, 0, 1] = -sin
        theta[:, 1, 0] = sin
        theta[:, 1, 1] = cos
        theta[:, :, 2] = shift
        if self.horizontal_flip:
            flip = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
            theta[:, 0, 0] *= flip
            theta[:, 1, 0] *= flip
        grid = F.affine_grid(theta, (count, 3, self.output_size, self.output_size), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        gray_weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
        brightness = torch.empty(count, 1, 1, 1, device=device).uniform_(1 - self.brightness, 1 + self.brightness)
        x = x * brightness
        contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(1 - self.contrast, 1 + self.contrast)
        mean_gray = (x * gray_weights).sum(1, keepdim=True).mean(dim=(2, 3), keepdim=True)
        x = (x - mean_gray) * contrast + mean_gray
        saturation = torch.empty(count, 1, 1, 1, device=device).uniform_(1 - self.saturation, 1 + self.saturation)
        gray = (x * gray_weights).sum(1, keepdim=True)
        x = (x - gray) * saturation + gray
        to_gray = (torch.rand(count, 1, 1, 1, device=device) < self.grayscale_prob).float()
        gray = (x * gray_weights).sum(1, keepdim=True).expand_as(x)
        x = x * (1 - to_gray) + gray * to_gray
        x = x.clamp_(0.0, 1.0)
        if self.erase_prob > 0:
            size = self.output_size
            for index in torch.nonzero(torch.rand(count) < self.erase_prob).flatten().tolist():
                eh = random.randint(size // 10, size // 3)
                ew = random.randint(size // 10, size // 3)
                top = random.randint(0, size - eh)
                left = random.randint(0, size - ew)
                x[index, :, top:top + eh, left:left + ew] = torch.rand(3, 1, 1, device=device)
        return normalize_tensor(x)


def normalize_tensor(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def uint8_to_input(batch_uint8):
    return normalize_tensor(batch_uint8.permute(0, 3, 1, 2).float().div_(255.0))


@torch.no_grad()
def predict_logits(model, images_uint8, batch_size=128, device="cuda"):
    model.eval()
    outputs = []
    for start in range(0, len(images_uint8), batch_size):
        chunk = torch.from_numpy(np.ascontiguousarray(images_uint8[start:start + batch_size])).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(uint8_to_input(chunk).contiguous(memory_format=torch.channels_last))
        outputs.append(logits.float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def train_classifier(architecture, train_images, train_labels, val_images, val_labels, num_classes, config, log_prefix, selection_metric="accuracy"):
    seed_everything(config.get("seed", SEED))
    device = "cuda"
    model = build_model(architecture, num_classes).to(device).to(memory_format=torch.channels_last)
    augmenter = GpuAugmenter(config["input_size"], config["horizontal_flip"], **config.get("augment", {}))
    batch_size = config["batch_size"]
    epochs = config["epochs"]
    steps_per_epoch = math.ceil(len(train_images) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    class_weights = config.get("class_weights")
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=config.get("label_smoothing", 0.1))
    scaler = torch.amp.GradScaler("cuda")
    train_tensor = torch.from_numpy(train_images)
    label_tensor = torch.from_numpy(np.asarray(train_labels, dtype=np.int64))
    history = []
    best_score = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    generator = torch.Generator().manual_seed(config.get("seed", SEED))
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        order = torch.randperm(len(train_tensor), generator=generator)
        running_loss = 0.0
        running_correct = 0
        seen = 0
        for step in range(steps_per_epoch):
            indices = order[step * batch_size:(step + 1) * batch_size]
            if len(indices) < 2:
                continue
            images = train_tensor[indices].pin_memory().to(device, non_blocking=True)
            targets = label_tensor[indices].to(device, non_blocking=True)
            with torch.no_grad():
                inputs = augmenter(images).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * len(indices)
            running_correct += (logits.argmax(1) == targets).sum().item()
            seen += len(indices)
        val_logits = predict_logits(model, val_images, device=device)
        val_targets = np.asarray(val_labels)
        val_loss = float(F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(val_targets.astype(np.int64))).item())
        val_pred = val_logits.argmax(1)
        val_accuracy = float((val_pred == val_targets).mean())
        val_f1 = macro_f1(val_targets, val_pred, num_classes)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, seen),
            "train_accuracy": running_correct / max(1, seen),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_f1_macro": val_f1,
            "seconds": time.time() - started,
        }
        history.append(record)
        score = val_accuracy if selection_metric == "accuracy" else val_f1
        improved = score > best_score + 1e-4
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        print(f"[{log_prefix}] epoch {epoch}/{epochs} train_loss={record['train_loss']:.4f} train_acc={record['train_accuracy']:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f} val_f1={val_f1:.4f} {record['seconds']:.1f}s{' *' if improved else ''}", flush=True)
        if stale >= config["patience"]:
            print(f"[{log_prefix}] dừng sớm tại epoch {epoch}, epoch tốt nhất {best_epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, best_score


def macro_f1(y_true, y_pred, num_classes):
    scores = []
    for index in range(num_classes):
        tp = np.sum((y_pred == index) & (y_true == index))
        fp = np.sum((y_pred == index) & (y_true != index))
        fn = np.sum((y_pred != index) & (y_true == index))
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def classification_metrics(y_true, y_pred, classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    count = len(classes)
    matrix = np.zeros((count, count), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[truth, prediction] += 1
    total = matrix.sum()
    per_class = {}
    precisions, recalls, f1s, specificities = [], [], [], []
    for index, name in enumerate(classes):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp
        tn = total - tp - fp - fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        per_class[name] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "specificity": round(float(specificity), 4),
            "support": int(matrix[index, :].sum()),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        specificities.append(specificity)
    return {
        "accuracy": round(float(np.trace(matrix) / total), 4) if total else 0.0,
        "precision_macro": round(float(np.mean(precisions)), 4),
        "recall_macro": round(float(np.mean(recalls)), 4),
        "f1_macro": round(float(np.mean(f1s)), 4),
        "specificity_macro": round(float(np.mean(specificities)), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "labels": list(classes),
        "num_samples": int(total),
    }


def softmax_np(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_confusion_matrix(matrix, labels, title, path):
    plt = setup_matplotlib()
    matrix = np.asarray(matrix)
    size = max(5.5, 0.75 * len(labels) + 2.5)
    fig, ax = plt.subplots(figsize=(size + 2.5, size))
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, np.maximum(row_sums, 1))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(title, fontsize=10, wrap=True)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if normalized[i, j] > 0.55 else "#1f2937"
            ax.text(j, i, f"{matrix[i, j]}\n{normalized[i, j] * 100:.0f}%", ha="center", va="center", fontsize=7.5, color=color)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ theo hàng")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_histories(histories, title, path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]
    for index, (name, history) in enumerate(histories.items()):
        color = colors[index % len(colors)]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_loss"] for h in history], color=color, linestyle="--", label=f"{name} - huấn luyện")
        axes[0].plot(epochs, [h["val_loss"] for h in history], color=color, label=f"{name} - kiểm định")
        axes[1].plot(epochs, [h["train_accuracy"] for h in history], color=color, linestyle="--", label=f"{name} - huấn luyện")
        axes[1].plot(epochs, [h["val_accuracy"] for h in history], color=color, label=f"{name} - kiểm định")
    axes[0].set_title("Hàm mất mát")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Độ chính xác")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.grid(True, color="#e5e7eb")
        ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(rows, title, path):
    plt = setup_matplotlib()
    names = [row["label"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    specs = [
        ("test_accuracy", "Độ chính xác (test)", "#2563eb", 100.0, "%"),
        ("test_f1_macro", "F1 macro (test)", "#16a34a", 100.0, "%"),
        ("cpu_ms_per_image", "Thời gian CPU ONNX (ms/ảnh)", "#ea580c", 1.0, " ms"),
    ]
    for ax, (key, label, color, factor, unit) in zip(axes, specs):
        values = [row[key] * factor for row in rows]
        bars = ax.bar(names, values, color=color)
        ax.set_title(label)
        ax.grid(True, axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}{unit}", ha="center", va="bottom", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_onnx(model, path, input_size, sample_inputs):
    import onnx
    import onnxruntime as ort

    model = model.float().cpu().eval().to(memory_format=torch.contiguous_format)
    dummy = torch.from_numpy(sample_inputs[:2].astype(np.float32))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    batch = sample_inputs.astype(np.float32)
    onnx_logits = session.run(["logits"], {"input": batch})[0]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(batch)).numpy()
    return float(np.max(np.abs(onnx_logits - torch_logits)))


def onnx_session(path, threads=4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def onnx_logits_from_uint8(path, images_uint8, batch_size=64, threads=6):
    session = onnx_session(path, threads)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    outputs = []
    for start in range(0, len(images_uint8), batch_size):
        chunk = images_uint8[start:start + batch_size].astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        chunk = ((chunk - mean) / std).astype(np.float32)
        outputs.append(session.run(["logits"], {"input": chunk})[0])
    return np.concatenate(outputs, axis=0)


def cpu_latency_ms(path, input_size, runs=100, warmup=15, threads=4):
    session = onnx_session(path, threads)
    width, height = input_size
    sample = np.random.default_rng(0).standard_normal((1, 3, height, width)).astype(np.float32)
    for _ in range(warmup):
        session.run(["logits"], {"input": sample})
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(["logits"], {"input": sample})
        timings.append((time.perf_counter() - started) * 1000)
    return round(float(np.median(timings)), 3)


def uint8_to_numpy_input(images_uint8):
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    array = images_uint8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return ((array - mean) / std).astype(np.float32)


QUANTIZATION_CONFIGS = [
    {"name": "minmax_per_channel", "calibrate_method": "MinMax", "per_channel": True, "op_types": None, "reduce_range": False},
    {"name": "percentile_per_channel", "calibrate_method": "Percentile", "per_channel": True, "op_types": None, "reduce_range": False},
    {"name": "entropy_per_channel", "calibrate_method": "Entropy", "per_channel": True, "op_types": None, "reduce_range": False},
    {"name": "minmax_per_channel_conv_gemm", "calibrate_method": "MinMax", "per_channel": True, "op_types": ["Conv", "Gemm", "MatMul"], "reduce_range": False},
    {"name": "percentile_per_channel_conv_gemm", "calibrate_method": "Percentile", "per_channel": True, "op_types": ["Conv", "Gemm", "MatMul"], "reduce_range": False},
]


def quantize_int8(fp32_path, int8_path, calibration_uint8, config):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, images, batch_size=16):
            self.batches = [uint8_to_numpy_input(images[i:i + batch_size]) for i in range(0, len(images), batch_size)]
            self.index = 0

        def get_next(self):
            if self.index >= len(self.batches):
                return None
            batch = self.batches[self.index]
            self.index += 1
            return {"input": batch}

        def rewind(self):
            self.index = 0

    preprocessed = Path(int8_path).with_name(Path(int8_path).stem + "_pre.onnx")
    quant_pre_process(str(fp32_path), str(preprocessed), skip_symbolic_shape=True)
    method = {
        "MinMax": CalibrationMethod.MinMax,
        "Percentile": CalibrationMethod.Percentile,
        "Entropy": CalibrationMethod.Entropy,
    }[config["calibrate_method"]]
    extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
    if config["calibrate_method"] == "Percentile":
        extra["CalibPercentile"] = 99.99
    kwargs = {}
    if config.get("op_types"):
        kwargs["op_types_to_quantize"] = config["op_types"]
    quantize_static(
        str(preprocessed),
        str(int8_path),
        Reader(calibration_uint8),
        quant_format=QuantFormat.QDQ,
        per_channel=config["per_channel"],
        reduce_range=config.get("reduce_range", False),
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=method,
        extra_options=extra,
        **kwargs,
    )
    preprocessed.unlink(missing_ok=True)
    for leftover in Path(int8_path).parent.glob("augmented_model*.onnx"):
        leftover.unlink(missing_ok=True)
    return int8_path


def file_size_mb(path):
    return round(Path(path).stat().st_size / 2 ** 20, 3)
