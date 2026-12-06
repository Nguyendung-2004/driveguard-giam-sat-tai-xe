import importlib.util
from pathlib import Path

import numpy as np
import pytest

TOOL_PATH = Path(__file__).resolve().parent.parent / "tools" / "tune_real_videos.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("tune_real_videos_under_test", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_payload(seconds=8.0, fps=10.0, box=(100.0, 100.0, 140.0, 140.0), conf=0.8, face=True, class_name="phone", eye_closed=0.01):
    frames = []
    points = np.zeros((478, 3), dtype=np.float16)
    points[:, 0] = np.linspace(100, 140, 478)
    points[:, 1] = np.linspace(100, 140, 478)
    for index in range(int(seconds * fps)):
        t = index / fps
        detections = [(class_name, conf, list(box))] if 2.0 <= t <= 6.0 else []
        face_now = face(index) if callable(face) else face
        frames.append(
            {
                "t": t,
                "face": face_now,
                "features": {"ear": 0.3, "mar": 0.1, "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "ear_left": 0.3, "ear_right": 0.3} if face_now else None,
                "points": points if face_now else None,
                "models": {
                    "dms_objects:fp32": detections,
                    "eye_state_v2:fp32": {"eye_closed": eye_closed} if face_now else None,
                    "eye_state_v2:fp32:full": {"eye_closed": 0.99} if face_now else None,
                    "behavior:fp32": {"phone_usage": 0.0, "hands_off_wheel": 0.95, "drinking": 0.0},
                },
            }
        )
    return {"frames": frames, "timing_ms": {"dms_objects:fp32": 60.0, "eye_state_v2:fp32": 5.0, "behavior:fp32": 30.0}, "run_every_n": {"dms_objects:fp32": 1, "eye_state_v2:fp32": 1, "behavior:fp32": 3}}


def make_clip(segments, face_visible=None):
    return {"file": "fake.mp4", "split": "val", "duration": 8.0, "face_visible": [[0.0, 8.0]] if face_visible is None else face_visible, "segments": segments}


def light_config(tool, **overrides):
    config = tool.base_config()
    config.update({"yawn": None, "smoking": False, "behavior": "off"})
    config.update(overrides)
    return config


def test_detector_replay_triggers_phone_alert(tool):
    eval_module = tool.load_eval_module()
    payload = tool.prepare_payload(make_payload())
    config = light_config(tool, settings={"phone_prob_threshold": 0.5})
    score = tool.replay_clip(make_clip([{"type": "phone_usage", "start": 2.0, "end": 6.0}]), payload, config, eval_module)
    assert score["segments"][0]["detected"] is True
    assert score["counts"]["phone_usage"]["alerts_false"] == 0


def test_detector_conf_filter_and_regions(tool):
    eval_module = tool.load_eval_module()
    clip = make_clip([{"type": "phone_usage", "start": 2.0, "end": 6.0}])
    far = tool.prepare_payload(make_payload(box=(500.0, 500.0, 520.0, 520.0)))
    assert tool.replay_clip(clip, far, light_config(tool, region_phone="face_wide"), eval_module)["segments"][0]["detected"] is False
    assert tool.replay_clip(clip, far, light_config(tool, region_phone="any", detector_conf=0.9), eval_module)["segments"][0]["detected"] is False
    lap = tool.prepare_payload(make_payload(box=(110.0, 200.0, 130.0, 220.0)))
    assert tool.replay_clip(clip, lap, light_config(tool, region_phone="face_wide"), eval_module)["segments"][0]["detected"] is False
    assert tool.replay_clip(clip, lap, light_config(tool, region_phone="driver_zone"), eval_module)["segments"][0]["detected"] is True


def test_cigarette_without_face_uses_no_face_option(tool):
    eval_module = tool.load_eval_module()
    payload = tool.prepare_payload(make_payload(face=lambda index: index % 10 == 0, class_name="cigarette"))
    clip = make_clip([{"type": "smoking", "start": 2.0, "end": 6.0}], face_visible=[])

    def smoking_detected(config):
        score = tool.replay_clip(clip, payload, config, eval_module)
        return next(row for row in score["segments"] if row["type"] == "smoking")["detected"]

    assert smoking_detected(light_config(tool)) is False
    assert smoking_detected(light_config(tool, no_face_cigarette="any")) is True


def test_objects_ignored_when_driver_absent(tool):
    eval_module = tool.load_eval_module()
    payload = tool.prepare_payload(make_payload(face=False, class_name="cigarette"))
    clip = make_clip([{"type": "smoking", "start": 2.0, "end": 6.0}], face_visible=[])
    def smoking_detected(config):
        score = tool.replay_clip(clip, payload, config, eval_module)
        return next(row for row in score["segments"] if row["type"] == "smoking")["detected"]

    assert smoking_detected(light_config(tool, no_face_cigarette="any")) is True
    assert smoking_detected(light_config(tool, no_face_cigarette="any", require_driver=True)) is False


def test_oversized_box_relative_to_face_ignored(tool):
    eval_module = tool.load_eval_module()
    clip = make_clip([{"type": "phone_usage", "start": 2.0, "end": 6.0}])
    huge = tool.prepare_payload(make_payload(box=(20.0, 20.0, 300.0, 300.0)))
    assert tool.replay_clip(clip, huge, light_config(tool, region_phone="any", max_box_face_ratio={"phone": 2.0}), eval_module)["segments"][0]["detected"] is False
    assert tool.replay_clip(clip, huge, light_config(tool, region_phone="any"), eval_module)["segments"][0]["detected"] is True


def test_near_face_block_and_crop_source_keys(tool):
    frame = tool.prepare_payload(make_payload())["frames"][30]
    config = light_config(tool, near_face_block=True)
    probabilities = tool.detector_probabilities(frame["models"]["dms_objects:fp32"], frame, config)
    assert probabilities["phone_usage_near_face"] == pytest.approx(0.8)
    assert "phone_usage_near_face" not in tool.detector_probabilities(frame["models"]["dms_objects:fp32"], frame, light_config(tool))
    assert tool.model_keys(light_config(tool, crop_source="full"))["eye_state"] == "eye_state_v2:fp32:full"
    assert tool.model_keys(light_config(tool))["eye_state"] == "eye_state_v2:fp32"


def test_behavior_signal_subset_and_objective(tool):
    eval_module = tool.load_eval_module()
    payload = tool.prepare_payload(make_payload())
    config = light_config(tool, detector=False, behavior="all")
    metrics = tool.evaluate(config, [make_clip([])], {"fake.mp4": payload}, eval_module)
    assert metrics["by_type"]["hands_off_wheel"]["alerts_false"] == 1
    assert metrics["false_units_by_level"][3] == 1
    config["behavior"] = "no_phone"
    assert tool.evaluate(config, [make_clip([])], {"fake.mp4": payload}, eval_module)["by_type"]["hands_off_wheel"]["alerts_false"] == 1
    config["behavior"] = "off"
    metrics = tool.evaluate(config, [make_clip([])], {"fake.mp4": payload}, eval_module)
    assert metrics["by_type"]["hands_off_wheel"]["alerts"] == 0
    assert metrics["objective"] == 0.0


def test_pose_ignore_limit_is_restored_after_replay(tool):
    eval_module = tool.load_eval_module()
    before = tool.analyzer_module.EYE_POSE_IGNORE_MAX_SECONDS
    tool.replay_clip(make_clip([]), tool.prepare_payload(make_payload()), light_config(tool, pose_ignore_max=5.0), eval_module)
    assert tool.analyzer_module.EYE_POSE_IGNORE_MAX_SECONDS == before


def test_set_value_drops_default_settings_and_edge_arguments(tool):
    config = tool.base_config()
    updated = tool.set_value(config, "settings.phone_prob_threshold", 0.45)
    assert updated["settings"] == {"phone_prob_threshold": 0.45}
    assert tool.set_value(updated, "settings.phone_prob_threshold", tool.default_settings_values()["phone_prob_threshold"])["settings"] == {}
    assert config["settings"] == {}
    arguments = tool.edge_arguments(dict(config, behavior="hands_off_only", smoking=True, crop_source="full"))
    assert arguments == ["--precision", "fp32", "--disable-models", "none", "--model-signals", "behavior=hands_off_wheel", "--full-res-crops"]
