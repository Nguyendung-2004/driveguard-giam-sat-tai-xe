import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PALETTE, classification_metrics, load_manifest, read_json, setup_matplotlib, task_dir, write_json
from paths import FIGURES_DIR, METRICS_DIR, MODELS_DIR, TASKS

SETTINGS = {
    "eye_state": {
        "feature": "ear",
        "feature_label": "EAR",
        "positive_class": "closed",
        "direction": "below",
        "default_key": "ear_closed_threshold",
        "title": "Mắt nhắm: EAR vs CNN vs kết hợp",
        "class_labels": {"closed": "Mắt nhắm", "open": "Mắt mở"},
    },
    "yawn": {
        "feature": "mar",
        "feature_label": "MAR",
        "positive_class": "yawn",
        "direction": "above",
        "default_key": "mar_yawn_threshold",
        "title": "Ngáp: MAR vs CNN vs kết hợp",
        "class_labels": {"no_yawn": "Không ngáp", "yawn": "Ngáp"},
    },
}


def geometric_positive(values, threshold, direction):
    return values < threshold if direction == "below" else values > threshold


def best_threshold(values, positives, direction):
    candidates = np.unique(np.quantile(values, np.linspace(0.0, 1.0, 2001)))
    best = None
    for threshold in candidates:
        predicted = geometric_positive(values, threshold, direction)
        accuracy = float(np.mean(predicted == positives))
        if best is None or accuracy > best[1]:
            best = (float(threshold), accuracy)
    return best


def to_class_index(positive_mask, classes, positive_class):
    positive_index = classes.index(positive_class)
    negative_index = 1 - positive_index
    return np.where(positive_mask, positive_index, negative_index)


def summarize(name, description, labels, predicted_positive, score, classes, positive_class, fitted_on):
    predictions = to_class_index(predicted_positive, classes, positive_class)
    metrics = classification_metrics(labels, predictions, classes)
    positives = labels == classes.index(positive_class)
    metrics["roc_auc_positive_class"] = round(float(roc_auc_score(positives, score)), 6)
    metrics.pop("confusion_matrix_labels", None)
    return {"approach": name, "description": description, "fitted_on": fitted_on, **metrics}


def align(frame, uids, probabilities):
    lookup = {uid: index for index, uid in enumerate(uids)}
    order = [lookup[uid] for uid in frame["uid"]]
    return probabilities[order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    task = args.task
    settings = SETTINGS[task]
    classes = TASKS[task]["classes"]
    positive_class = settings["positive_class"]
    positive_index = classes.index(positive_class)
    spec = read_json(MODELS_DIR / f"{task}.json")
    from dgcore.constants import default_settings_values

    default_threshold = float(default_settings_values()[settings["default_key"]])
    probability_threshold = float(default_settings_values()["eye_closed_prob_threshold" if task == "eye_state" else "yawn_prob_threshold"])
    manifest = load_manifest(task)
    predictions = np.load(task_dir(task) / "selected_predictions.npz", allow_pickle=True)
    val = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    val_prob = align(val, predictions["val_uids"], predictions["val_fp32"])[:, positive_index]
    test_prob = align(test, predictions["test_uids"], predictions["test_fp32"])[:, positive_index]
    feature = settings["feature"]
    direction = settings["direction"]
    val_values = val[feature].to_numpy(dtype=np.float64)
    test_values = test[feature].to_numpy(dtype=np.float64)
    val_labels = val["label_index"].to_numpy()
    test_labels = test["label_index"].to_numpy()
    val_pos = val_labels == positive_index
    geometric_sign = -1.0 if direction == "below" else 1.0
    threshold, val_threshold_accuracy = best_threshold(val_values, val_pos, direction)
    cnn_val_threshold, _ = best_threshold(val_prob, val_pos, "above")
    val_geo = geometric_positive(val_values, threshold, direction)
    val_cnn = val_prob >= 0.5
    features_val = np.column_stack([val_prob, val_values])
    features_test = np.column_stack([test_prob, test_values])
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    logistic.fit(features_val, val_pos.astype(int))
    coefficients = logistic.named_steps["logisticregression"].coef_[0].tolist()
    intercept = float(logistic.named_steps["logisticregression"].intercept_[0])
    test_geo = geometric_positive(test_values, threshold, direction)
    test_geo_default = geometric_positive(test_values, default_threshold, direction)
    test_cnn = test_prob >= 0.5
    test_logistic_score = logistic.predict_proba(features_test)[:, 1]
    fl = settings["feature_label"]
    results = [
        summarize(f"{fl} ngưỡng mặc định", f"{fl} {'<' if direction == 'below' else '>'} {default_threshold} (DEFAULT_SETTINGS.{settings['default_key']})", test_labels, test_geo_default, geometric_sign * test_values, classes, positive_class, "không"),
        summarize(f"{fl} ngưỡng tối ưu", f"{fl} {'<' if direction == 'below' else '>'} {threshold:.4f} (tối ưu độ chính xác trên val)", test_labels, test_geo, geometric_sign * test_values, classes, positive_class, "val"),
        summarize("CNN", f"{spec['architecture']} ONNX FP32, xác suất lớp {positive_class} >= 0.5", test_labels, test_cnn, test_prob, classes, positive_class, "train (chọn epoch theo val)"),
        summarize("CNN ngưỡng cấu hình", f"xác suất lớp {positive_class} >= {probability_threshold} (DEFAULT_SETTINGS)", test_labels, test_prob >= probability_threshold, test_prob, classes, positive_class, "không"),
        summarize("Kết hợp OR", f"CNN >= 0.5 HOẶC {fl} vượt ngưỡng tối ưu", test_labels, test_cnn | test_geo, np.maximum(test_prob, test_geo.astype(float)), classes, positive_class, "val"),
        summarize("Kết hợp AND", f"CNN >= 0.5 VÀ {fl} vượt ngưỡng tối ưu", test_labels, test_cnn & test_geo, np.minimum(test_prob, test_geo.astype(float)), classes, positive_class, "val"),
        summarize("Kết hợp hồi quy logistic", f"LogisticRegression trên [p_{positive_class}, {fl}] chuẩn hóa, fit trên val, ngưỡng 0.5", test_labels, test_logistic_score >= 0.5, test_logistic_score, classes, positive_class, "val"),
    ]
    val_summary = {
        f"{fl}_threshold_accuracy": round(val_threshold_accuracy, 6),
        "cnn_accuracy": round(float(np.mean(val_cnn == val_pos)), 6),
        "or_accuracy": round(float(np.mean((val_cnn | val_geo) == val_pos)), 6),
        "and_accuracy": round(float(np.mean((val_cnn & val_geo) == val_pos)), 6),
        "logistic_accuracy": round(float(np.mean((logistic.predict_proba(features_val)[:, 1] >= 0.5) == val_pos)), 6),
        "cnn_val_optimal_probability_threshold": round(float(cnn_val_threshold), 6),
    }
    report = {
        "name": task,
        "test_images": int(len(test)),
        "val_images": int(len(val)),
        "positive_class": positive_class,
        "geometric_feature": fl,
        "geometric_feature_source": "dgcore.face_geometry.extract_features trên landmark FaceMesh của ảnh gốc",
        "val_optimal_threshold": round(threshold, 6),
        "default_threshold": default_threshold,
        "logistic_regression": {"features": [f"p_{positive_class}", fl], "standardized": True, "coefficients": coefficients, "intercept": intercept},
        "val_summary": val_summary,
        "note": "Mọi phương pháp đánh giá trên cùng tập test (cùng ảnh phát hiện được khuôn mặt). Ngưỡng và bộ kết hợp chỉ fit trên val; tập val cũng đã dùng để chọn epoch CNN nên kết quả kết hợp có thể lạc quan nhẹ.",
        "approaches": results,
    }
    write_json(METRICS_DIR / f"{task}_approach_comparison.json", report)
    plt = setup_matplotlib()
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    names = [item["approach"] for item in results]
    positions = np.arange(len(results))
    metric_series = [
        ("Độ chính xác", [item["accuracy"] for item in results]),
        ("F1 macro", [item["f1_macro"] for item in results]),
        (f"Recall lớp {settings['class_labels'][positive_class]}", [item["per_class"][positive_class]["recall"] for item in results]),
    ]
    for index, (label, values) in enumerate(metric_series):
        bars = axes[0].bar(positions + (index - 1) * 0.27, values, 0.27, color=PALETTE[index], label=label)
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    low = min(min(values) for _, values in metric_series)
    axes[0].set_ylim(max(0.0, low - 0.08), 1.035)
    axes[0].set_yticks([tick for tick in axes[0].get_yticks() if tick <= 1.0])
    axes[0].set_xticks(positions, names, rotation=20, ha="right", fontsize=8)
    axes[0].set_title("So sánh trên cùng tập kiểm thử")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", color="#e3e3e3", linewidth=0.6)
    bins = np.linspace(np.quantile(np.concatenate([val_values, test_values]), 0.001), np.quantile(np.concatenate([val_values, test_values]), 0.999), 60)
    for index, class_name in enumerate(classes):
        axes[1].hist(test_values[test_labels == index], bins=bins, alpha=0.6, color=PALETTE[index], label=settings["class_labels"][class_name])
    axes[1].axvline(threshold, color="#1b1b1b", linewidth=1.4, label=f"Ngưỡng tối ưu val = {threshold:.3f}")
    axes[1].axvline(default_threshold, color="#1b1b1b", linewidth=1.2, linestyle="--", label=f"Ngưỡng mặc định = {default_threshold}")
    axes[1].set_xlabel(fl)
    axes[1].set_ylabel("Số ảnh")
    axes[1].set_title(f"Phân bố {fl} theo lớp trên tập kiểm thử")
    axes[1].legend(fontsize=8)
    axes[1].grid(color="#e3e3e3", linewidth=0.6)
    figure.suptitle(settings["title"])
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / f"{task}_approach_comparison.png")
    plt.close(figure)
    for item in results:
        print(f"{item['approach']}: acc {item['accuracy']:.4f} f1 {item['f1_macro']:.4f} auc {item['roc_auc_positive_class']:.4f}")


if __name__ == "__main__":
    main()
