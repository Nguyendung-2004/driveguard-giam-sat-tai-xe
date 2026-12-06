import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from edge_client import EDGE_ROOT
from edge_client.hud import PALETTE, HudRenderer, rgb_to_bgr
from edge_client.models import DetectionRunner, ModelBank, StepResult
from edge_client.pipeline import resize_to_max_side

YOLO_WEIGHTS = Path(r"C:\Users\Admin\Music\SmartFlow-Traffic-Manager\yolov8n.pt")
PHONE_VIDEO = EDGE_ROOT / "data" / "real_videos" / "pexels_4436481.mp4"


def coco_spec(classes, **overrides):
    spec = {
        "name": "coco_objects",
        "task": "detection",
        "version": "8.3.86",
        "architecture": "yolov8n",
        "onnx_fp32": "coco_objects_fp32.onnx",
        "onnx_int8": None,
        "input_name": "images",
        "output_name": "output0",
        "input_crop": "full_frame",
        "input_size": [640, 640],
        "letterbox": True,
        "color": "rgb",
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "output_format": "yolov8",
        "classes": classes,
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "class_to_signal": {"cell phone": "phone_usage"},
        "signal_region": {"cell phone": "any"},
        "run_every_n_frames": 2,
        "dataset": "COCO (Ultralytics yolov8n.pt, dùng cho kiểm thử)",
    }
    spec.update(overrides)
    return spec


@pytest.fixture(scope="module")
def exported_detector(tmp_path_factory):
    ultralytics = pytest.importorskip("ultralytics")
    if not YOLO_WEIGHTS.exists():
        pytest.skip(f"Thiếu trọng số {YOLO_WEIGHTS}")
    work = tmp_path_factory.mktemp("yolo_export")
    weights = work / "yolov8n.pt"
    shutil.copy(YOLO_WEIGHTS, weights)
    model = ultralytics.YOLO(str(weights))
    exported = Path(model.export(format="onnx", imgsz=640, opset=12, simplify=False, dynamic=False, verbose=False))
    classes = [model.names[index] for index in range(len(model.names))]
    return {"onnx": exported, "classes": classes, "model": model}


@pytest.fixture()
def detector_dir(tmp_path, exported_detector):
    directory = tmp_path / "models"
    directory.mkdir()
    shutil.copy(exported_detector["onnx"], directory / "coco_objects_fp32.onnx")
    (directory / "coco_objects.json").write_text(json.dumps(coco_spec(exported_detector["classes"])), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def phone_frame():
    if not PHONE_VIDEO.exists():
        pytest.skip(f"Thiếu video thật {PHONE_VIDEO}")
    capture = cv2.VideoCapture(str(PHONE_VIDEO))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok, frame = capture.read()
    capture.release()
    assert ok
    return resize_to_max_side(frame, 640)


def box_iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - inter
    return inter / union if union > 0 else 0.0


class FixedSignalRunner:
    task = "classification"

    def __init__(self, spec, precision="fp32"):
        self.spec = spec
        self.name = spec["name"]
        self.version = "1.0.0"
        self.precision = precision
        self.input_crop = "full_frame"
        self.path = Path(spec["_dir"]) / "fixed.onnx"
        self.every_n = 1
        self.signals = set(spec["fixed_signals"])

    def step(self, frame, observation):
        return StepResult(signals=dict(self.spec["fixed_signals"]), ran=True, preprocess_ms=0.0, inference_ms=0.0)


def test_bank_loads_detection_spec_and_detects_phone_on_real_frame(detector_dir, phone_frame, exported_detector):
    bank = ModelBank(detector_dir, "fp32")
    runner = bank.runners["coco_objects"]
    assert isinstance(runner, DetectionRunner)
    assert bank.available_signals == {"phone_usage"}
    probabilities, latency = bank.run(phone_frame, None)
    assert runner.last_input_shape == (1, 3, 640, 640)
    phones = [item for item in latency["detections"] if item["class_name"] == "cell phone"]
    assert phones, latency["detections"]
    best = phones[0]
    assert best["signal"] == "phone_usage" and best["model"] == "coco_objects"
    assert probabilities["phone_usage"] == pytest.approx(best["confidence"])
    assert probabilities["phone_usage"] >= 0.25
    center_x = (best["box"][0] + best["box"][2]) / 2.0
    center_y = (best["box"][1] + best["box"][3]) / 2.0
    assert 350 <= center_x <= 580 and 200 <= center_y <= 300
    reference = exported_detector["model"].predict(phone_frame, imgsz=640, conf=0.25, verbose=False)[0]
    reference_phones = [(float(box.conf), box.xyxy[0].tolist()) for box in reference.boxes if reference.names[int(box.cls)] == "cell phone"]
    assert reference_phones
    assert box_iou(best["box"], reference_phones[0][1]) >= 0.7
    assert abs(best["confidence"] - reference_phones[0][0]) <= 0.1


def test_detector_runs_every_n_frames_and_signal_region_needs_face(detector_dir, phone_frame, exported_detector):
    bank = ModelBank(detector_dir, "fp32")
    runner = bank.runners["coco_objects"]
    outputs = [bank.run(phone_frame, None) for _ in range(3)]
    assert runner.run_count == 2
    assert outputs[1][1]["detections"] == outputs[0][1]["detections"]
    assert outputs[1][0]["phone_usage"] == outputs[0][0]["phone_usage"]
    assert outputs[1][1]["inference_ms"] == 0.0
    spec_path = detector_dir / "coco_objects.json"
    spec_path.write_text(json.dumps(coco_spec(exported_detector["classes"], signal_region={"cell phone": "face_wide"})), encoding="utf-8")
    regional = ModelBank(detector_dir, "fp32")
    probabilities, latency = regional.run(phone_frame, None)
    assert any(item["class_name"] == "cell phone" for item in latency["detections"])
    assert probabilities["phone_usage"] == 0.0
    blank = np.full((360, 640, 3), 128, dtype=np.uint8)
    probabilities, latency = ModelBank(detector_dir, "fp32").run(blank, None)
    assert probabilities == {"phone_usage": 0.0, "phone_usage_near_face": 0.0}


def test_classifier_and_detector_signals_merged_by_max(detector_dir, phone_frame):
    (detector_dir / "strong.json").write_text(json.dumps({"name": "strong", "task": "classification", "fixed_signals": {"phone_usage": 0.95, "smoking": 0.2}}), encoding="utf-8")
    bank = ModelBank(detector_dir, "fp32", runner_factory=FixedSignalRunner)
    probabilities, _ = bank.run(phone_frame, None)
    assert probabilities["phone_usage"] == pytest.approx(0.95)
    assert probabilities["smoking"] == pytest.approx(0.2)
    (detector_dir / "strong.json").write_text(json.dumps({"name": "strong", "task": "classification", "fixed_signals": {"phone_usage": 0.01}}), encoding="utf-8")
    bank = ModelBank(detector_dir, "fp32", runner_factory=FixedSignalRunner)
    probabilities, latency = bank.run(phone_frame, None)
    detector_best = max(item["confidence"] for item in latency["detections"] if item["class_name"] == "cell phone")
    assert probabilities["phone_usage"] == pytest.approx(detector_best)


def test_disable_models_skips_named_models(detector_dir):
    bank = ModelBank(detector_dir, "fp32", disabled_models="coco_objects, khong_co")
    assert bank.runners == {}
    assert bank.skipped_models == ["coco_objects"]
    assert any("khong_co" in warning for warning in bank.warnings)


def test_detection_spec_with_unsupported_crop_is_skipped(detector_dir, exported_detector):
    (detector_dir / "coco_objects.json").write_text(json.dumps(coco_spec(exported_detector["classes"], input_crop="face")), encoding="utf-8")
    bank = ModelBank(detector_dir, "fp32")
    assert "coco_objects" not in bank.runners
    assert any("full_frame" in warning for warning in bank.warnings)


def test_hud_draws_detection_boxes_and_rejected_face():
    from dgcore.face_geometry import FaceObservation

    renderer = HudRenderer()
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    telemetry = {"state": "normal", "active_alerts": [], "face_detected": False, "ear": None, "mar": None, "perclos": None, "yaw": None, "pitch": None}
    points = np.zeros((478, 3), dtype=np.float32)
    points[:, 0] = np.linspace(560, 600, 478)
    points[:, 1] = np.linspace(300, 340, 478)
    rejected = FaceObservation(points=points, image_width=640, image_height=360)
    frame_result = SimpleNamespace(
        observation=None,
        rejected_observation=rejected,
        rejection_reason="too_small",
        detections=[{"class_name": "cell phone", "confidence": 0.52, "box": [300.0, 150.0, 420.0, 230.0], "signal": "phone_usage", "model": "coco_objects"}],
    )
    output = renderer.render(frame, telemetry, frame_result=frame_result, eye_ignored="head_down")
    assert tuple(output[190, 300]) == rgb_to_bgr(PALETTE["signal"])
    assert tuple(output[320, 560]) == rgb_to_bgr(PALETTE["offline"])
    assert np.array_equal(frame, np.full((360, 640, 3), 90, dtype=np.uint8))
