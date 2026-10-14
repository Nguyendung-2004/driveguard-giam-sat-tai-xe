import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from dgcore.constants import default_settings_values
from dgcore.face_geometry import FaceLandmarker, FaceObservation, extract_features, face_box, face_rejection_reason

logger = logging.getLogger("edge_client.pipeline")

DEFAULT_MAX_SIDE = 640
TRACKING_RESET_INTERVAL_SECONDS = 1.0
TURNED_FACE_HOLD_SECONDS = 1.0
TURNED_FACE_PREVIOUS_MIN_YAW_DEG = 35.0
TURNED_FACE_PREVIOUS_MIN_PITCH_DEG = 30.0
TURNED_FACE_MIN_YAW_DEG = 45.0
TURNED_FACE_MIN_PITCH_DEG = 40.0
TURNED_FACE_MAX_CENTER_SHIFT = 0.6
TURNED_FACE_SIZE_RANGE = (0.6, 1.6)


def resize_to_max_side(frame, max_side):
    if not max_side or frame is None:
        return frame
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return frame
    scale = float(max_side) / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def scale_observation(observation, source_frame):
    source_height, source_width = source_frame.shape[:2]
    scale_x = source_width / float(observation.image_width)
    scale_y = source_height / float(observation.image_height)
    points = np.asarray(observation.points, dtype=np.float32).copy()
    points[:, 0] *= scale_x
    points[:, 1] *= scale_y
    if points.shape[1] > 2:
        points[:, 2] *= scale_x
    return FaceObservation(points=points, image_width=source_width, image_height=source_height)


def pose_only_features(observation):
    features = extract_features(observation)
    for key in ("ear", "ear_left", "ear_right", "mar"):
        features[key] = None
    features["pose_only"] = True
    return features


def create_landmarker(detection_confidence, tracking_confidence):
    return FaceLandmarker(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=float(detection_confidence),
        min_tracking_confidence=float(tracking_confidence),
    )


@dataclass
class FrameResult:
    packet: object
    observation: object
    face_detected: bool
    features: object
    probabilities: dict
    latency: dict = field(default_factory=dict)
    rejected_observation: object = None
    rejection_reason: object = None
    detections: list = field(default_factory=list)
    turned_face: bool = False


class Pipeline:
    def __init__(self, model_bank, landmarker=None, max_side=DEFAULT_MAX_SIDE, settings=None, landmarker_factory=create_landmarker, full_resolution_crops=True):
        self.model_bank = model_bank
        self.max_side = int(max_side) if max_side else 0
        self.settings = settings if settings is not None else default_settings_values()
        self.full_resolution_crops = bool(full_resolution_crops)
        self._landmarker_factory = landmarker_factory
        self._owns_landmarker = landmarker is None
        self._landmarker_config = self._current_landmarker_config()
        self.landmarker = landmarker or landmarker_factory(*self._landmarker_config)
        self._last_tracking_reset = None
        self._last_face = None
        self.rejected_count = 0
        self.tracking_resets = 0
        self.turned_face_frames = 0

    def _current_landmarker_config(self):
        return (float(self.settings["face_detection_confidence"]), float(self.settings["face_tracking_confidence"]))

    def _sync_landmarker(self):
        if not self._owns_landmarker or self.landmarker is None:
            return
        config = self._current_landmarker_config()
        if config == self._landmarker_config:
            return
        logger.info("Đổi độ tin cậy Face Mesh: phát hiện %s, bám %s — khởi tạo lại", config[0], config[1])
        self.landmarker.close()
        self.landmarker = self._landmarker_factory(*config)
        self._landmarker_config = config

    def reset_tracking(self, timestamp):
        if self._last_tracking_reset is not None and timestamp - self._last_tracking_reset < TRACKING_RESET_INTERVAL_SECONDS:
            return False
        self._last_tracking_reset = timestamp
        if self._owns_landmarker:
            self.landmarker.close()
            self.landmarker = self._landmarker_factory(*self._landmarker_config)
        elif hasattr(self.landmarker, "reset"):
            self.landmarker.reset()
        else:
            return False
        self.tracking_resets += 1
        return True

    def validate_face(self, observation):
        return face_rejection_reason(
            observation,
            min_size_ratio=self.settings["face_min_size_ratio"],
            min_inside_ratio=self.settings["face_min_inside_ratio"],
            min_eye_distance_ratio=self.settings["face_min_eye_distance_ratio"],
            max_eye_distance_ratio=self.settings["face_max_eye_distance_ratio"],
        )

    def _remember_face(self, timestamp, observation, features):
        center_x, center_y, size = face_box(observation.points, 1.0)
        self._last_face = {"t": float(timestamp), "yaw": float(features["yaw"]), "pitch": float(features["pitch"]), "center": (center_x, center_y), "size": size}

    def _turned_face_continues(self, timestamp, observation):
        last = self._last_face
        if last is None or float(timestamp) - last["t"] > TURNED_FACE_HOLD_SECONDS:
            return None
        if abs(last["yaw"]) < TURNED_FACE_PREVIOUS_MIN_YAW_DEG and abs(last["pitch"]) < TURNED_FACE_PREVIOUS_MIN_PITCH_DEG:
            return None
        features = pose_only_features(observation)
        if abs(features["yaw"]) < TURNED_FACE_MIN_YAW_DEG and abs(features["pitch"]) < TURNED_FACE_MIN_PITCH_DEG:
            return None
        center_x, center_y, size = face_box(observation.points, 1.0)
        if last["size"] <= 0 or not (TURNED_FACE_SIZE_RANGE[0] <= size / last["size"] <= TURNED_FACE_SIZE_RANGE[1]):
            return None
        shift = ((center_x - last["center"][0]) ** 2 + (center_y - last["center"][1]) ** 2) ** 0.5
        if shift > TURNED_FACE_MAX_CENTER_SHIFT * last["size"]:
            return None
        return features

    def process(self, packet):
        started = time.perf_counter()
        source_frame = packet.frame
        packet.frame = resize_to_max_side(packet.frame, self.max_side)
        resized = time.perf_counter()
        self._sync_landmarker()
        detected_observation = self.landmarker.detect(packet.frame)
        observation = detected_observation
        rejection_reason = None
        features = None
        turned_face = False
        if detected_observation is not None:
            rejection_reason = self.validate_face(detected_observation)
            if rejection_reason is not None:
                observation = None
                self.rejected_count += 1
                turned_features = self._turned_face_continues(packet.timestamp, detected_observation) if rejection_reason == "eye_ratio" else None
                if turned_features is not None:
                    features = turned_features
                    turned_face = True
                    self.turned_face_frames += 1
                    self._remember_face(packet.timestamp, detected_observation, turned_features)
                else:
                    self.reset_tracking(float(packet.timestamp))
        detected = time.perf_counter()
        if observation is not None:
            features = extract_features(observation)
            self._remember_face(packet.timestamp, observation, features)
        extracted = time.perf_counter()
        crop_source = None
        if self.full_resolution_crops and observation is not None and source_frame is not packet.frame:
            crop_source = (source_frame, scale_observation(observation, source_frame))
        if crop_source is not None:
            probabilities, model_latency = self.model_bank.run(packet.frame, observation, crop_source=crop_source)
        else:
            probabilities, model_latency = self.model_bank.run(packet.frame, observation)
        finished = time.perf_counter()
        latency = {
            "resize_ms": (resized - started) * 1000.0,
            "landmark_ms": (detected - resized) * 1000.0,
            "features_ms": (extracted - detected) * 1000.0,
            "preprocess_ms": model_latency["preprocess_ms"],
            "inference_ms": model_latency["inference_ms"],
            "models_ms": (finished - extracted) * 1000.0,
            "total_ms": (finished - started) * 1000.0,
            "per_model_ms": model_latency["models"],
        }
        return FrameResult(
            packet=packet,
            observation=observation,
            face_detected=features is not None,
            features=features,
            probabilities=probabilities,
            latency=latency,
            rejected_observation=detected_observation if rejection_reason is not None else None,
            rejection_reason=rejection_reason,
            detections=list(model_latency.get("detections") or []),
            turned_face=turned_face,
        )

    def close(self):
        if self._owns_landmarker and self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
