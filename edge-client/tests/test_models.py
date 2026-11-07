import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from dgcore.face_geometry import FaceObservation, LEFT_EYE, RIGHT_EYE
from dgcore.preprocess import softmax
from edge_client.models import ModelBank, ModelRunner


class MeanLogitNet(torch.nn.Module):
    def forward(self, x):
        mean = x.mean(dim=(1, 2, 3))
        return torch.stack([mean * 4.0, -mean * 4.0, torch.zeros_like(mean)], dim=1)


def export_model(path, channels, size):
    model = MeanLogitNet().eval()
    dummy = torch.zeros(1, channels, size[1], size[0])
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )


def write_spec(directory, name, **overrides):
    spec = {
        "name": name,
        "task": "classification",
        "version": "9.9.9",
        "architecture": "mean_logit",
        "onnx_fp32": f"{name}_fp32.onnx",
        "onnx_int8": None,
        "input_name": "input",
        "output_name": "logits",
        "input_crop": "eye",
        "input_size": [32, 24],
        "color": "gray",
        "mean": [0.5],
        "std": [0.5],
        "classes": ["closed", "open", "other"],
        "class_to_signal": {"closed": "eye_closed"},
        "run_every_n_frames": 1,
    }
    spec.update(overrides)
    channels = 1 if spec["color"] == "gray" else 3
    export_model(directory / spec["onnx_fp32"], channels, spec["input_size"])
    (directory / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec


def expected_probabilities(normalized_mean):
    return softmax(np.array([normalized_mean * 4.0, -normalized_mean * 4.0, 0.0]))


@pytest.fixture()
def models_dir(tmp_path):
    directory = tmp_path / "models"
    directory.mkdir()
    write_spec(directory, "eye_state")
    write_spec(
        directory,
        "behavior",
        input_crop="full_frame",
        input_size=[48, 40],
        color="rgb",
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
        classes=["normal", "phone_left", "phone_right"],
        class_to_signal={"phone_left": "phone_usage", "phone_right": "phone_usage"},
        run_every_n_frames=3,
    )
    (directory / "_comparison.json").write_text(json.dumps({"name": "ignored", "task": "classification"}), encoding="utf-8")
    return directory


def eye_observation():
    points = np.zeros((478, 3), dtype=np.float32)
    for offset, index in zip(((-10, 0), (-5, -3), (5, -3), (10, 0), (5, 3), (-5, 3)), LEFT_EYE):
        points[index, :2] = (40 + offset[0], 50 + offset[1])
    for offset, index in zip(((-10, 0), (-5, -3), (5, -3), (10, 0), (5, 3), (-5, 3)), RIGHT_EYE):
        points[index, :2] = (160 + offset[0], 50 + offset[1])
    return FaceObservation(points=points, image_width=200, image_height=100)


def two_tone_frame():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :100] = 255
    return frame


def test_bank_loads_specs_and_ignores_underscore_files(models_dir):
    bank = ModelBank(models_dir, "fp32")
    assert set(bank.runners) == {"eye_state", "behavior"}
    assert bank.available_signals == {"eye_closed", "phone_usage"}
    assert bank.model_version == "9.9.9"
    assert not bank.geometry_only
    assert any("yawn" in warning for warning in bank.warnings)


def test_eye_model_input_shape_softmax_and_average_of_two_eyes(models_dir):
    bank = ModelBank(models_dir, "fp32")
    runner = bank.runners["eye_state"]
    frame = two_tone_frame()
    probabilities, latency = bank.run(frame, eye_observation())
    assert runner.last_input_shape == (2, 1, 24, 32)
    white = expected_probabilities(1.0)
    black = expected_probabilities(-1.0)
    expected = (white + black) / 2.0
    assert np.allclose(runner.last_probabilities, expected, atol=1e-5)
    assert probabilities["eye_closed"] == pytest.approx(expected[0], abs=1e-5)
    assert latency["inference_ms"] > 0


def test_signal_mapping_sums_classes_for_full_frame_model(models_dir):
    bank = ModelBank(models_dir, "fp32")
    runner = bank.runners["behavior"]
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    frame[:] = (0, 0, 0)
    probabilities, _ = bank.run(frame, None)
    assert runner.last_input_shape == (1, 3, 40, 48)
    expected = expected_probabilities(-1.0)
    assert probabilities["phone_usage"] == pytest.approx(expected[1] + expected[2], abs=1e-5)
    assert "eye_closed" not in probabilities


def test_run_every_n_frames_keeps_last_result(models_dir):
    bank = ModelBank(models_dir, "fp32")
    runner = bank.runners["behavior"]
    black = np.zeros((60, 80, 3), dtype=np.uint8)
    white = np.full((60, 80, 3), 255, dtype=np.uint8)
    results = []
    for index in range(7):
        frame = black if index < 2 else white
        probabilities, _ = bank.run(frame, None)
        results.append(probabilities["phone_usage"])
    assert runner.run_count == 3
    assert results[0] == results[1] == results[2]
    assert results[3] != results[2]
    assert results[3] == results[4] == results[5]


def test_face_model_skips_without_face_and_resets(models_dir):
    bank = ModelBank(models_dir, "fp32")
    runner = bank.runners["eye_state"]
    probabilities, _ = bank.run(two_tone_frame(), None)
    assert "eye_closed" not in probabilities
    assert runner.run_count == 0
    bank.run(two_tone_frame(), eye_observation())
    assert runner.run_count == 1


def test_precision_int8_selects_int8_file_and_falls_back(models_dir, tmp_path):
    spec_path = models_dir / "eye_state.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shutil.copy(models_dir / "eye_state_fp32.onnx", models_dir / "eye_state_int8.onnx")
    spec["onnx_int8"] = "eye_state_int8.onnx"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    bank = ModelBank(models_dir, "int8")
    assert bank.runners["eye_state"].precision == "int8"
    assert bank.runners["eye_state"].path.name == "eye_state_int8.onnx"
    assert bank.runners["behavior"].precision == "fp32"


def test_missing_directory_runs_geometry_fallback(tmp_path):
    bank = ModelBank(tmp_path / "khong_ton_tai", "fp32")
    assert bank.geometry_only
    assert bank.model_version == "geometry"
    probabilities, latency = bank.run(np.zeros((10, 10, 3), dtype=np.uint8), None)
    assert probabilities == {}
    assert bank.warnings


def test_broken_spec_is_skipped_with_warning(models_dir):
    (models_dir / "yawn.json").write_text(json.dumps({"name": "yawn", "task": "classification", "onnx_fp32": "missing.onnx", "input_crop": "mouth"}), encoding="utf-8")
    bank = ModelBank(models_dir, "fp32")
    assert "yawn" not in bank.runners
    assert any("yawn" in warning for warning in bank.warnings)


def test_runner_direct_infer_matches_manual_computation(models_dir):
    spec = json.loads((models_dir / "eye_state.json").read_text(encoding="utf-8"))
    spec["_dir"] = str(models_dir)
    runner = ModelRunner(spec, "fp32")
    gray = np.full((30, 30, 3), 128, dtype=np.uint8)
    signals, probabilities = runner.infer([gray])
    normalized = (128 / 255.0 - 0.5) / 0.5
    expected = expected_probabilities(normalized)
    assert np.allclose(probabilities, expected, atol=1e-4)
    assert signals["eye_closed"] == pytest.approx(expected[0], abs=1e-4)
