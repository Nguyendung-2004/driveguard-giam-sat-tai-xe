from dataclasses import dataclass

import cv2
import numpy as np

RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH_INNER_CORNERS = (78, 308)
MOUTH_INNER_VERTICAL = ((82, 87), (13, 14), (312, 317))
MOUTH_OUTER_CORNERS = (61, 291)
MOUTH_OUTER_VERTICAL = (0, 17)
FOREHEAD = 10
CHIN = 152
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263

CROP_REGIONS = ("full_frame", "face", "face_wide", "eye", "left_eye", "right_eye", "mouth")


@dataclass
class FaceObservation:
    points: np.ndarray
    image_width: int
    image_height: int


class FaceLandmarker:
    def __init__(
        self,
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ):
        import mediapipe as mp

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        landmarks = result.multi_face_landmarks[0].landmark
        points = np.array(
            [(lm.x * width, lm.y * height, lm.z * width) for lm in landmarks],
            dtype=np.float32,
        )
        return FaceObservation(points=points, image_width=width, image_height=height)

    def close(self):
        self._mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _distance(points, a, b):
    return float(np.linalg.norm(points[a, :2] - points[b, :2]))


def eye_aspect_ratio(points, indices):
    p1, p2, p3, p4, p5, p6 = indices
    horizontal = _distance(points, p1, p4)
    if horizontal < 1e-6:
        return 0.0
    return (_distance(points, p2, p6) + _distance(points, p3, p5)) / (2.0 * horizontal)


def eyes_aspect_ratio(points):
    left = eye_aspect_ratio(points, LEFT_EYE)
    right = eye_aspect_ratio(points, RIGHT_EYE)
    return left, right, (left + right) / 2.0


def mouth_aspect_ratio(points):
    width = _distance(points, *MOUTH_INNER_CORNERS)
    if width < 1e-6:
        return 0.0
    vertical = sum(_distance(points, a, b) for a, b in MOUTH_INNER_VERTICAL) / len(MOUTH_INNER_VERTICAL)
    return vertical / width


def _normalize(vector):
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        return vector
    return vector / norm


def head_pose(points):
    x_axis = _normalize(points[LEFT_EYE_OUTER].astype(np.float64) - points[RIGHT_EYE_OUTER].astype(np.float64))
    y_raw = _normalize(points[CHIN].astype(np.float64) - points[FOREHEAD].astype(np.float64))
    z_axis = _normalize(np.cross(x_axis, y_raw))
    yaw = float(np.degrees(np.arctan2(z_axis[0], z_axis[2])))
    pitch = float(np.degrees(np.arctan2(-z_axis[1], z_axis[2])))
    roll = float(np.degrees(np.arctan2(x_axis[1], x_axis[0])))
    return yaw, pitch, roll


def extract_features(observation):
    points = observation.points
    ear_left, ear_right, ear = eyes_aspect_ratio(points)
    yaw, pitch, roll = head_pose(points)
    return {
        "ear_left": ear_left,
        "ear_right": ear_right,
        "ear": ear,
        "mar": mouth_aspect_ratio(points),
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
    }


def eye_box(points, indices, scale=1.8):
    eye_points = points[list(indices), :2]
    center = eye_points.mean(axis=0)
    size = _distance(points, indices[0], indices[3]) * scale
    return float(center[0]), float(center[1]), float(size)


def mouth_box(points, scale=1.8):
    corners = points[list(MOUTH_OUTER_CORNERS), :2]
    vertical = points[list(MOUTH_OUTER_VERTICAL), :2]
    center = np.vstack([corners, vertical]).mean(axis=0)
    width = _distance(points, *MOUTH_OUTER_CORNERS)
    height = _distance(points, *MOUTH_OUTER_VERTICAL)
    size = max(width, height) * scale
    return float(center[0]), float(center[1]), float(size)


def face_box(points, scale=1.25):
    xy = points[:, :2]
    minimum = xy.min(axis=0)
    maximum = xy.max(axis=0)
    center = (minimum + maximum) / 2.0
    size = float(max(maximum - minimum)) * scale
    return float(center[0]), float(center[1]), size


def crop_square(frame_bgr, box):
    center_x, center_y, size = box
    half = max(size, 2.0) / 2.0
    x1 = int(round(center_x - half))
    y1 = int(round(center_y - half))
    x2 = int(round(center_x + half))
    y2 = int(round(center_y + half))
    height, width = frame_bgr.shape[:2]
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - width)
    pad_bottom = max(0, y2 - height)
    crop = frame_bgr[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size == 0:
        channels = 1 if frame_bgr.ndim == 2 else frame_bgr.shape[2]
        shape = (y2 - y1, x2 - x1) if channels == 1 else (y2 - y1, x2 - x1, channels)
        return np.zeros(shape, dtype=frame_bgr.dtype)
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
    return crop


def region_boxes(points, region):
    if region == "face":
        return [face_box(points, 1.25)]
    if region == "face_wide":
        return [face_box(points, 2.2)]
    if region == "left_eye":
        return [eye_box(points, LEFT_EYE)]
    if region == "right_eye":
        return [eye_box(points, RIGHT_EYE)]
    if region == "eye":
        return [eye_box(points, LEFT_EYE), eye_box(points, RIGHT_EYE)]
    if region == "mouth":
        return [mouth_box(points)]
    raise ValueError(f"Vùng cắt không hợp lệ: {region}")


def crop_regions(frame_bgr, observation, region):
    if region == "full_frame":
        return [frame_bgr]
    if observation is None:
        return []
    return [crop_square(frame_bgr, box) for box in region_boxes(observation.points, region)]


FACE_REJECTION_REASONS = {
    "degenerate": "Landmark suy biến",
    "too_small": "Khuôn mặt quá nhỏ",
    "outside_frame": "Khuôn mặt nằm ngoài khung hình",
    "eye_ratio": "Tỷ lệ mắt / chiều cao mặt bất thường",
}


def face_quality(observation):
    points = np.asarray(observation.points, dtype=np.float64)
    width = float(observation.image_width)
    height = float(observation.image_height)
    if points.ndim != 2 or points.shape[0] <= max(CHIN, LEFT_EYE_OUTER, FOREHEAD) or not np.isfinite(points[:, :2]).all():
        return {"degenerate": True, "size_ratio": 0.0, "inside_ratio": 0.0, "eye_distance_ratio": 0.0, "box_width": 0.0, "box_height": 0.0}
    xy = points[:, :2]
    minimum = xy.min(axis=0)
    maximum = xy.max(axis=0)
    box_width, box_height = (maximum - minimum).tolist()
    area = box_width * box_height
    inter_width = max(0.0, min(width, maximum[0]) - max(0.0, minimum[0]))
    inter_height = max(0.0, min(height, maximum[1]) - max(0.0, minimum[1]))
    short_side = max(1.0, min(width, height))
    face_height = _distance(points, FOREHEAD, CHIN)
    eye_distance = _distance(points, RIGHT_EYE_OUTER, LEFT_EYE_OUTER)
    degenerate = box_width < 4.0 or box_height < 4.0 or face_height < 2.0 or eye_distance < 1.0 or float(xy.std(axis=0).min()) < 1.0
    return {
        "degenerate": bool(degenerate),
        "size_ratio": float(max(box_width, box_height) / short_side),
        "inside_ratio": float(inter_width * inter_height / area) if area > 0 else 0.0,
        "eye_distance_ratio": float(eye_distance / face_height) if face_height > 0 else 0.0,
        "box_width": float(box_width),
        "box_height": float(box_height),
    }


def face_rejection_reason(observation, min_size_ratio=0.12, min_inside_ratio=0.7, min_eye_distance_ratio=0.2, max_eye_distance_ratio=1.2):
    quality = face_quality(observation)
    if quality["degenerate"]:
        return "degenerate"
    if quality["size_ratio"] < min_size_ratio:
        return "too_small"
    if quality["inside_ratio"] < min_inside_ratio:
        return "outside_frame"
    if not (min_eye_distance_ratio <= quality["eye_distance_ratio"] <= max_eye_distance_ratio):
        return "eye_ratio"
    return None
