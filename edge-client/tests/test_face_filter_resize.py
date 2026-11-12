from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from dgcore.constants import default_settings_values
from dgcore.face_geometry import FaceObservation, face_quality, face_rejection_reason
from edge_client import EDGE_ROOT
from edge_client.camera import FramePacket
from edge_client.config import parse_config
from edge_client.pipeline import Pipeline, resize_to_max_side

REAL_VIDEOS = EDGE_ROOT / "data" / "real_videos"


def read_frame(name, index):
    path = REAL_VIDEOS / name
    if not path.exists():
        pytest.skip(f"Thiếu video thật {path}")
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    assert ok
    return frame


class FakeLandmarker:
    def __init__(self, observations=None):
        self.observations = list(observations or [])
        self.shapes = []
        self.resets = 0
        self.closed = False

    def detect(self, frame):
        self.shapes.append(frame.shape)
        return self.observations.pop(0) if self.observations else None

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


class FakeBank:
    def __init__(self):
        self.calls = []
        self.crop_sources = []

    def run(self, frame, observation, crop_source=None):
        self.calls.append((frame.shape, observation))
        self.crop_sources.append(crop_source)
        return {}, {"preprocess_ms": 0.0, "inference_ms": 0.0, "models": {}, "detections": []}


def packet(frame, timestamp=0.0, index=0):
    return FramePacket(frame=frame, timestamp=timestamp, index=index, captured_at=datetime(2026, 9, 14, 12, 0, 0))


@pytest.fixture(scope="module")
def real_observation():
    pytest.importorskip("mediapipe")
    from dgcore.face_geometry import FaceLandmarker

    frame = resize_to_max_side(read_frame("pexels_9531464.mp4", 125), 640)
    with FaceLandmarker(static_image_mode=True) as landmarker:
        observation = landmarker.detect(frame)
    assert observation is not None
    return observation


def transformed(observation, function):
    points = observation.points.copy()
    points[:, :2] = function(points[:, :2])
    return FaceObservation(points=points, image_width=observation.image_width, image_height=observation.image_height)


def test_resize_keeps_aspect_ratio_on_long_side():
    landscape = np.zeros((720, 1280, 3), dtype=np.uint8)
    portrait = np.zeros((1920, 1080, 3), dtype=np.uint8)
    small = np.zeros((100, 200, 3), dtype=np.uint8)
    assert resize_to_max_side(landscape, 640).shape == (360, 640, 3)
    assert resize_to_max_side(portrait, 640).shape == (640, 360, 3)
    assert resize_to_max_side(small, 640) is small
    assert resize_to_max_side(landscape, 0) is landscape


def test_pipeline_resizes_before_face_mesh_and_models_and_replaces_packet_frame():
    landmarker = FakeLandmarker()
    bank = FakeBank()
    pipeline = Pipeline(bank, landmarker=landmarker, max_side=640)
    item = packet(np.zeros((720, 1280, 3), dtype=np.uint8))
    result = pipeline.process(item)
    assert landmarker.shapes == [(360, 640, 3)]
    assert bank.calls[0][0] == (360, 640, 3)
    assert item.frame.shape == (360, 640, 3)
    assert result.packet.frame.shape == (360, 640, 3)
    assert "resize_ms" in result.latency
    keep = Pipeline(FakeBank(), landmarker=FakeLandmarker(), max_side=0)
    assert keep.process(packet(np.zeros((720, 1280, 3), dtype=np.uint8))).packet.frame.shape == (720, 1280, 3)


def test_config_max_width_and_disable_models():
    config = parse_config(["--source", "0", "--no-backend"])
    assert config.max_width == 640
    assert config.disable_models == ("behavior", "smoking")
    config = parse_config(["--source", "0", "--max-width", "0", "--disable-models", "smoking, behavior,smoking"])
    assert config.max_width == 0
    assert config.disable_models == ("smoking", "behavior")
    assert parse_config(["--source", "0", "--disable-models", "none"]).disable_models == ()
    assert config.threads == 0
    assert parse_config(["--source", "0", "--threads", "4"]).threads == 4


def test_real_face_is_valid(real_observation):
    quality = face_quality(real_observation)
    assert not quality["degenerate"]
    assert quality["size_ratio"] > 0.2
    assert quality["inside_ratio"] == pytest.approx(1.0)
    assert 0.3 < quality["eye_distance_ratio"] < 0.8
    assert face_rejection_reason(real_observation) is None


def test_implausible_faces_are_rejected(real_observation):
    center = real_observation.points[:, :2].mean(axis=0)
    width = real_observation.points[:, 0].max() - real_observation.points[:, 0].min()
    tiny = transformed(real_observation, lambda xy: (xy - center) * 0.1 + center)
    assert face_rejection_reason(tiny) == "too_small"
    outside = transformed(real_observation, lambda xy: xy - np.array([center[0] + 0.1 * width, 0.0], dtype=np.float32))
    assert face_rejection_reason(outside) == "outside_frame"
    squashed = transformed(real_observation, lambda xy: np.column_stack([(xy[:, 0] - center[0]) * 0.2 + center[0], xy[:, 1]]))
    assert face_rejection_reason(squashed) == "eye_ratio"
    collapsed = transformed(real_observation, lambda xy: np.zeros_like(xy) + center)
    assert face_rejection_reason(collapsed) == "degenerate"
    broken = transformed(real_observation, lambda xy: np.full_like(xy, np.nan))
    assert face_rejection_reason(broken) == "degenerate"


def test_pipeline_treats_rejected_face_as_no_face_and_resets_tracking(real_observation):
    center = real_observation.points[:, :2].mean(axis=0)
    tiny = transformed(real_observation, lambda xy: (xy - center) * 0.1 + center)
    landmarker = FakeLandmarker([tiny, tiny, tiny, real_observation])
    bank = FakeBank()
    pipeline = Pipeline(bank, landmarker=landmarker, max_side=640)
    frame = np.zeros((real_observation.image_height, real_observation.image_width, 3), dtype=np.uint8)
    results = [pipeline.process(packet(frame.copy(), timestamp, index)) for index, timestamp in enumerate((0.0, 0.5, 1.5, 1.6))]
    assert [result.face_detected for result in results] == [False, False, False, True]
    assert results[0].observation is None and results[0].features is None
    assert results[0].rejected_observation is tiny
    assert results[0].rejection_reason == "too_small"
    assert [call[1] for call in bank.calls[:3]] == [None, None, None]
    assert landmarker.resets == 2
    assert pipeline.rejected_count == 3
    assert results[3].rejected_observation is None


def rotated(observation, degrees):
    points = observation.points.astype(np.float64)
    center = points.mean(axis=0)
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    return FaceObservation(points=((points - center) @ rotation.T + center).astype(np.float32), image_width=observation.image_width, image_height=observation.image_height)


def test_classifier_crops_come_from_full_resolution_frame(real_observation):
    original = read_frame("pexels_9531464.mp4", 125)
    bank = FakeBank()
    pipeline = Pipeline(bank, landmarker=FakeLandmarker([real_observation]), max_side=640)
    result = pipeline.process(packet(original.copy()))
    assert result.face_detected and result.observation is real_observation
    source_frame, source_observation = bank.crop_sources[0]
    assert source_frame.shape == original.shape
    scale = original.shape[1] / real_observation.image_width
    assert source_observation.image_width == original.shape[1]
    assert np.allclose(source_observation.points[:, :2], real_observation.points[:, :2] * scale, atol=1e-3)
    assert result.packet.frame.shape[1] == 640
    small_bank = FakeBank()
    Pipeline(small_bank, landmarker=FakeLandmarker([real_observation]), max_side=640, full_resolution_crops=False).process(packet(original.copy()))
    assert small_bank.crop_sources == [None]


def test_turned_face_rejected_by_eye_ratio_keeps_head_pose_without_reset(real_observation):
    turned = rotated(real_observation, 60.0)
    further = rotated(real_observation, 78.0)
    assert face_rejection_reason(turned) is None
    assert face_rejection_reason(further) == "eye_ratio"
    landmarker = FakeLandmarker([turned, further, further])
    bank = FakeBank()
    pipeline = Pipeline(bank, landmarker=landmarker, max_side=640)
    frame = np.zeros((real_observation.image_height, real_observation.image_width, 3), dtype=np.uint8)
    results = [pipeline.process(packet(frame.copy(), timestamp, index)) for index, timestamp in enumerate((0.0, 0.04, 0.08))]
    assert [result.face_detected for result in results] == [True, True, True]
    assert results[1].turned_face and results[1].observation is None
    assert results[1].features["pose_only"] is True and results[1].features["ear"] is None
    assert abs(results[1].features["yaw"]) >= 45.0
    assert bank.calls[1][1] is None
    assert landmarker.resets == 0
    assert pipeline.turned_face_frames == 2
    lone = Pipeline(FakeBank(), landmarker=FakeLandmarker([further]), max_side=640)
    alone = lone.process(packet(frame.copy(), 0.0, 0))
    assert alone.face_detected is False and alone.turned_face is False
    assert lone.landmarker.resets == 1


def test_owned_landmarker_recreated_when_confidence_settings_change():
    created = []

    def factory(detection, tracking):
        landmarker = FakeLandmarker()
        created.append((detection, tracking, landmarker))
        return landmarker

    settings = default_settings_values()
    pipeline = Pipeline(FakeBank(), max_side=640, settings=settings, landmarker_factory=factory)
    assert [(item[0], item[1]) for item in created] == [(0.7, 0.5)]
    pipeline.process(packet(np.zeros((10, 10, 3), dtype=np.uint8)))
    settings["face_detection_confidence"] = 0.8
    pipeline.process(packet(np.zeros((10, 10, 3), dtype=np.uint8), 0.1, 1))
    assert [(item[0], item[1]) for item in created] == [(0.7, 0.5), (0.8, 0.5)]
    assert created[0][2].closed


def test_real_steering_wheel_video_has_no_face_with_default_confidence():
    pytest.importorskip("mediapipe")
    path = REAL_VIDEOS / "pexels_4975733.mp4"
    if not path.exists():
        pytest.skip(f"Thiếu video thật {path}")

    def count_faces(settings):
        pipeline = Pipeline(FakeBank(), max_side=640, settings=settings)
        capture = cv2.VideoCapture(str(path))
        faces = 0
        index = 0
        try:
            while index < 300:
                ok, frame = capture.read()
                if not ok:
                    break
                faces += 1 if pipeline.process(packet(frame, index / 25.0, index)).face_detected else 0
                index += 1
        finally:
            capture.release()
            pipeline.close()
        return faces

    old_settings = default_settings_values()
    old_settings["face_detection_confidence"] = 0.5
    assert count_faces(old_settings) > 20
    assert count_faces(default_settings_values()) == 0


def test_real_driver_face_still_detected_with_default_confidence():
    pytest.importorskip("mediapipe")
    path = REAL_VIDEOS / "pexels_9531464.mp4"
    if not path.exists():
        pytest.skip(f"Thiếu video thật {path}")
    pipeline = Pipeline(FakeBank(), max_side=640)
    capture = cv2.VideoCapture(str(path))
    flags = []
    try:
        for index in range(100):
            ok, frame = capture.read()
            assert ok
            flags.append(pipeline.process(packet(frame, index / 25.0, index)).face_detected)
    finally:
        capture.release()
        pipeline.close()
    assert all(flags)
