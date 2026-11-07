import argparse
import time

import numpy as np
import torch

from common import (
    CHECKPOINT_DIR,
    classification_metrics,
    count_parameters,
    cpu_latency_ms,
    export_onnx,
    onnx_logits_from_uint8,
    predict_logits,
    read_json,
    uint8_to_numpy_input,
    write_json,
)
from tasks import TASKS


def load_split(task, split):
    folder = task["processed_dir"]
    images = np.load(folder / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(folder / f"{split}_labels.npy")
    return np.ascontiguousarray(images), labels


def class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    return [round(float(w), 4) for w in weights]


def run_architecture(task, architecture, data, force):
    result_path = CHECKPOINT_DIR / f"{task['name']}_{architecture}_result.json"
    if result_path.exists() and not force:
        print(f"Bỏ qua {architecture}: đã có kết quả", flush=True)
        return read_json(result_path)
    train_images, train_labels, val_images, val_labels, test_images, test_labels = data
    num_classes = len(task["classes"])
    config = dict(task["train"])
    if task["name"] == "smoking":
        config["class_weights"] = class_weights(train_labels, num_classes)
    started = time.time()
    batch_size = config["batch_size"]
    while True:
        try:
            config["batch_size"] = batch_size
            model, history, best_epoch, best_score = train_classifier_wrapper(architecture, train_images, train_labels, val_images, val_labels, num_classes, config, task)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size = batch_size // 2
            print(f"CUDA OOM, giảm batch còn {batch_size}", flush=True)
            if batch_size < 8:
                raise
    training_seconds = time.time() - started
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_DIR / f"{task['name']}_{architecture}.pt")
    val_logits_torch = predict_logits(model, val_images)
    test_logits_torch = predict_logits(model, test_images)
    params = count_parameters(model)
    onnx_path = CHECKPOINT_DIR / f"{task['name']}_{architecture}_fp32.onnx"
    sample = uint8_to_numpy_input(test_images[:8])
    max_abs_diff = export_onnx(model, onnx_path, task["input_size"], sample)
    del model
    torch.cuda.empty_cache()
    val_logits = onnx_logits_from_uint8(onnx_path, val_images)
    test_logits = onnx_logits_from_uint8(onnx_path, test_images)
    np.save(CHECKPOINT_DIR / f"{task['name']}_{architecture}_val_logits.npy", val_logits)
    np.save(CHECKPOINT_DIR / f"{task['name']}_{architecture}_test_logits.npy", test_logits)
    val_metrics = classification_metrics(val_labels, val_logits.argmax(1), task["classes"])
    test_metrics = classification_metrics(test_labels, test_logits.argmax(1), task["classes"])
    torch_test_accuracy = float((test_logits_torch.argmax(1) == test_labels).mean())
    latency = cpu_latency_ms(onnx_path, task["input_size"])
    result = {
        "architecture": architecture,
        "parameters": params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_score": best_score,
        "selection_metric": task["selection_metric"],
        "training_seconds": round(training_seconds, 1),
        "train_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.items() if k != "augment"} | {"augment": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.get("augment", {}).items()}},
        "history": history,
        "onnx_fp32": onnx_path.name,
        "onnx_vs_pytorch_max_abs_diff": max_abs_diff,
        "pytorch_test_accuracy_fp16": round(torch_test_accuracy, 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "cpu_ms_per_image": latency,
        "onnx_size_mb": round(onnx_path.stat().st_size / 2 ** 20, 3),
    }
    write_json(result_path, result)
    print(f"[{architecture}] val_acc={val_metrics['accuracy']} val_f1={val_metrics['f1_macro']} test_acc={test_metrics['accuracy']} test_f1={test_metrics['f1_macro']} "
          f"params={params} cpu_ms={latency} onnx_diff={max_abs_diff:.2e}", flush=True)
    return result


def train_classifier_wrapper(architecture, train_images, train_labels, val_images, val_labels, num_classes, config, task):
    from common import train_classifier

    return train_classifier(architecture, train_images, train_labels, val_images, val_labels, num_classes, config,
                            f"{task['name']}:{architecture}", selection_metric=task["selection_metric"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("--archs", nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    task = TASKS[args.task]
    torch.backends.cudnn.benchmark = True
    train_images, train_labels = load_split(task, "train")
    val_images, val_labels = load_split(task, "val")
    test_images, test_labels = load_split(task, "test")
    print(f"train={train_images.shape} val={val_images.shape} test={test_images.shape}", flush=True)
    data = (train_images, train_labels, val_images, val_labels, test_images, test_labels)
    for architecture in args.archs or task["architectures"]:
        run_architecture(task, architecture, data, args.force)


if __name__ == "__main__":
    main()
