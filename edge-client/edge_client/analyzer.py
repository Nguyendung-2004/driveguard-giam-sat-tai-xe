import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from statistics import median

from dgcore.constants import default_settings_values

logger = logging.getLogger("edge_client.analyzer")

EPSILON = 1e-6

MAX_LEVELS = {
    "drowsiness": 3,
    "yawning": 2,
    "head_turned": 3,
    "phone_usage": 3,
    "smoking": 1,
    "hands_off_wheel": 3,
    "drinking": 1,
    "no_face": 2,
}

DURATION_LEVEL_KEYS = {
    "head_turned": ((1, "head_turn_seconds_level1"), (2, "head_turn_seconds_level2"), (3, "head_turn_seconds_level3")),
    "phone_usage": ((2, "phone_seconds_level2"), (3, "phone_seconds_level3")),
    "smoking": ((1, "smoking_seconds_level1"),),
    "hands_off_wheel": ((2, "hands_off_seconds_level2"), (3, "hands_off_seconds_level3")),
    "drinking": ((1, "drinking_seconds_level1"),),
    "no_face": ((1, "no_face_seconds_level1"), (2, "no_face_seconds_level2")),
}

BEHAVIOR_SIGNALS = {
    "phone_usage": ("phone_usage", "phone_prob_threshold"),
    "smoking": ("smoking", "smoking_prob_threshold"),
    "hands_off_wheel": ("hands_off_wheel", "hands_off_prob_threshold"),
    "drinking": ("drinking", "drinking_prob_threshold"),
}

EPISODE_TYPES = ("drowsiness", "head_turned", "phone_usage", "smoking", "hands_off_wheel", "drinking", "no_face")

EYE_CLOSURE_KEY = "drowsiness"
PERCLOS_KEY = "drowsiness_perclos"
PERCLOS_MAX_LEVEL = 2
PERCLOS_MIN_SAMPLE_GAP_CAP = 1.0

CALIBRATION_MIN_VALID_RATIO = 0.5
CALIBRATION_STABLE_TOLERANCE_FRACTION = 0.5
CALIBRATION_STABLE_MIN_RATIO = 0.6
RECALIBRATION_MIN_COVERAGE = 0.5
RECALIBRATION_UPDATE_SECONDS = 1.0
RECALIBRATION_LOG_DELTA_DEG = 2.0
RECALIBRATION_NEAR_FRACTION = 0.5
RECALIBRATION_MAX_DRIFT_FRACTION = 0.5

EYE_POSE_IGNORE_MAX_SECONDS = 3.0
EYE_PRE_POSE_LOOKBACK_SECONDS = 1.5
EYE_PRE_POSE_EXCLUDE_SECONDS = 0.25
EYE_PRE_POSE_CLOSED_RATIO = 0.5
EYE_HISTORY_SECONDS = 3.0
EYE_POSE_OBJECT_HOLD_SECONDS = 2.0
OBJECT_DRIVER_PRESENCE_SECONDS = 2.0

NEAR_FACE_SUFFIX = "_near_face"

EYE_BLOCKING_BEHAVIORS = ("phone_usage", "smoking", "drinking")
HANDS_OFF_SUPPRESSING_BEHAVIORS = ("phone_usage", "smoking", "drinking")
POSE_IGNORE_REASONS = ("head_down", "head_up", "head_turned")
TRUSTED_CALIBRATION_SOURCES = ("samples", "stable")

EYE_IGNORE_LABELS = {
    "head_down": "Cúi đầu",
    "head_up": "Ngửa đầu",
    "head_turned": "Quay mặt",
    "phone_usage": "Điện thoại gần mặt",
    "smoking": "Thuốc lá gần mặt",
    "drinking": "Đồ uống gần mặt",
}

CALIBRATION_SOURCE_LABELS = {
    "samples": "từ mẫu nhìn thẳng",
    "stable": "từ tư thế ổn định",
    "fallback": "mặc định 0/0",
}


def _vn(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def geometric_confidence(deviation, threshold):
    if threshold <= 0:
        return 1.0
    return max(0.0, min(1.0, 0.5 + 0.5 * (deviation - threshold) / threshold))


def _round(value, digits=4):
    if value is None:
        return None
    return round(float(value), digits)


def _clamp(value, center, half_range):
    return max(center - half_range, min(center + half_range, value))


@dataclass
class Condition:
    active: bool = False
    confidence: float = 0.0
    source: str = "none"


@dataclass
class Episode:
    event_type: str
    started_at: float
    last_active_at: float
    level: int = 0
    max_level: int = 0
    confidence_sum: float = 0.0
    confidence_count: int = 0
    snapshot: object = None
    snapshot_metrics: dict = field(default_factory=dict)
    level_reached_at: float = None
    emitted: bool = False
    fallback_confidence: float = 0.0

    @property
    def duration(self):
        return self.last_active_at - self.started_at

    @property
    def confidence(self):
        if self.confidence_count == 0:
            return 0.0
        return self.confidence_sum / self.confidence_count

    def add_confidence(self, value):
        self.confidence_sum += float(value)
        self.confidence_count += 1


@dataclass
class AnalyzerEvent:
    client_event_id: str
    event_type: str
    level: int
    confidence: float
    duration_seconds: float
    started_at: float
    emitted_at: float
    metrics: dict
    snapshot: object = None

    def to_payload(self):
        return {
            "client_event_id": self.client_event_id,
            "event_type": self.event_type,
            "level": self.level,
            "confidence": round(self.confidence, 4),
            "duration_seconds": round(self.duration_seconds, 3),
            "metrics": self.metrics,
        }


@dataclass
class AnalyzerResult:
    timestamp: float
    telemetry: dict
    alerts: list
    events: list
    conditions: dict
    smoothed: dict
    eye_ignored: object = None


class TemporalAnalyzer:
    def __init__(self, settings=None, require_driver_for_objects=False):
        self.require_driver_for_objects = bool(require_driver_for_objects)
        self.settings = default_settings_values()
        if settings:
            self.update_settings(settings)
        self.reset()

    def update_settings(self, values):
        changed = {}
        for key, value in (values or {}).items():
            if key not in self.settings or value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number != self.settings[key]:
                changed[key] = number
            self.settings[key] = number
        return changed

    def reset(self):
        self._probability_history = {}
        self._calibration_started_at = None
        self._calibration_last_face_at = None
        self._calibration_face_seconds = 0.0
        self._calibration_valid_seconds = 0.0
        self._calibration_samples = []
        self._calibration_open_samples = []
        self._calibration_rejected = 0
        self.calibrated = False
        self.calibration_source = None
        self.neutral_yaw = 0.0
        self.neutral_pitch = 0.0
        self.anchor_yaw = 0.0
        self.anchor_pitch = 0.0
        self._recal_history = deque()
        self._recal_covered = 0.0
        self._recal_updated_at = None
        self._recal_logged = (0.0, 0.0)
        self._reanchor_history = deque()
        self._eye_history = deque()
        self._pose_deviation = None
        self._driver_seen_at = None
        self._object_seen_at = None
        self._perclos_history = deque()
        self._perclos_closed = 0
        self._perclos_covered = 0.0
        self._eye_run = None
        self._yawn_run = None
        self._yawns = deque()
        self._yawn_level = 0
        self._episodes = {}
        self._last_emitted = {}
        self._deferred = {}
        self._last_timestamp = None

    @property
    def is_calibrating(self):
        return self._calibration_started_at is not None and not self.calibrated

    @property
    def pose_neutral_trusted(self):
        return not self.calibrated or self.calibration_source in TRUSTED_CALIBRATION_SOURCES

    def update(self, timestamp, face_detected, features=None, probabilities=None, snapshot=None):
        timestamp = float(timestamp)
        self._last_timestamp = timestamp
        features = features if (face_detected and features) else None
        face_detected = bool(face_detected and features is not None)
        pose_only = bool(features.get("pose_only")) if features is not None else False
        alerts = []
        events = []

        smoothed = self._smooth(timestamp, probabilities or {})
        behavior_conditions = {event_type: self._probability_condition(smoothed, signal, key) for event_type, (signal, key) in BEHAVIOR_SIGNALS.items()}
        if behavior_conditions["hands_off_wheel"].active and any(behavior_conditions[event_type].active for event_type in HANDS_OFF_SUPPRESSING_BEHAVIORS):
            behavior_conditions["hands_off_wheel"] = Condition(confidence=behavior_conditions["hands_off_wheel"].confidence, source="suppressed")
        if face_detected:
            self._driver_seen_at = timestamp
        if self.require_driver_for_objects and (self._driver_seen_at is None or timestamp - self._driver_seen_at > OBJECT_DRIVER_PRESENCE_SECONDS + EPSILON):
            for event_type in EYE_BLOCKING_BEHAVIORS:
                behavior_conditions[event_type] = Condition(confidence=behavior_conditions[event_type].confidence, source="no_driver")
        if any(behavior_conditions[event_type].active for event_type in EYE_BLOCKING_BEHAVIORS):
            self._object_seen_at = timestamp
        raw_eye_condition = self._eye_condition(face_detected, features, smoothed, pose_only)
        eyes_open = face_detected and not pose_only and not raw_eye_condition.active
        self._update_calibration(timestamp, face_detected, features, eyes_open)
        eye_ignored = self._eye_ignore_reason(timestamp, face_detected, features, smoothed, behavior_conditions, raw_eye_condition.active, pose_only)
        usable_for_pose = eyes_open and eye_ignored is None
        self._update_reanchor(timestamp, face_detected, features, usable_for_pose)
        self._update_recalibration(timestamp, face_detected, features, usable_for_pose)

        eye_condition = Condition(source="ignored") if eye_ignored else raw_eye_condition
        conditions = {
            "eye_closed": eye_condition,
            "yawn_open": self._yawn_condition(face_detected, features, smoothed, pose_only),
            "head_turned": self._head_condition(face_detected, features, smoothed, eye_condition.active),
            "no_face": Condition(active=not face_detected, confidence=1.0, source="face_mesh"),
        }
        conditions.update(behavior_conditions)

        perclos, perclos_valid = self._update_perclos(timestamp, face_detected, conditions["eye_closed"].active, include=eye_ignored is None and not pose_only)
        self._eye_run = self._advance_run(self._eye_run, timestamp, conditions["eye_closed"].active)
        eye_closed_seconds = self._eye_run.duration if (self._eye_run and conditions["eye_closed"].active) else 0.0

        metrics_now = self._metrics_now(features, smoothed, perclos, eye_closed_seconds)

        self._release_deferred(timestamp, events)
        self._advance_drowsiness(timestamp, conditions["eye_closed"], face_detected, perclos, perclos_valid, eye_closed_seconds, metrics_now, snapshot, alerts, events)
        for event_type in ("head_turned", "phone_usage", "smoking", "hands_off_wheel", "drinking", "no_face"):
            condition = conditions[event_type]
            self._advance_episode(
                event_type,
                event_type,
                MAX_LEVELS[event_type],
                timestamp,
                condition.active,
                condition.confidence,
                lambda episode, event_type=event_type: self._duration_level(event_type, episode.duration),
                metrics_now,
                snapshot,
                alerts,
                events,
            )
        self._advance_yawning(timestamp, conditions["yawn_open"], metrics_now, snapshot, alerts, events)

        telemetry = self._telemetry(face_detected, features, perclos)
        return AnalyzerResult(
            timestamp=timestamp,
            telemetry=telemetry,
            alerts=alerts,
            events=events,
            conditions={name: condition.active for name, condition in conditions.items()},
            smoothed=smoothed,
            eye_ignored=eye_ignored,
        )

    def flush(self, timestamp=None):
        timestamp = self._last_timestamp if timestamp is None else float(timestamp)
        events = []
        if timestamp is None:
            return events
        for key in list(self._episodes.keys()):
            episode = self._episodes.pop(key)
            self._close_episode(episode, timestamp, events)
        for event_type in list(self._deferred.keys()):
            event = self._deferred.pop(event_type)
            event.emitted_at = timestamp
            self._record_emit(event, events)
        return events

    def active_alerts(self):
        levels = {}
        for episode in self._episodes.values():
            if episode.level >= 1:
                levels[episode.event_type] = max(levels.get(episode.event_type, 0), episode.level)
        alerts = [{"event_type": event_type, "level": levels[event_type]} for event_type in EPISODE_TYPES if event_type in levels]
        if self._yawn_level >= 1:
            alerts.append({"event_type": "yawning", "level": self._yawn_level})
        return alerts

    @property
    def yawn_count(self):
        return len(self._yawns)

    def _smooth(self, timestamp, probabilities):
        window = self.settings["smoothing_window_seconds"]
        smoothed = {}
        for signal, value in probabilities.items():
            if value is None:
                continue
            history = self._probability_history.setdefault(signal, deque())
            history.append((timestamp, float(value)))
        for signal, history in self._probability_history.items():
            while history and history[0][0] < timestamp - window - EPSILON:
                history.popleft()
            if signal in probabilities and probabilities[signal] is not None and history:
                smoothed[signal] = sum(value for _, value in history) / len(history)
        return smoothed

    def _sample_gap_cap(self):
        return max(self.settings["episode_gap_tolerance_seconds"], PERCLOS_MIN_SAMPLE_GAP_CAP)

    def _yaw_tolerance(self, fraction):
        return fraction * self.settings["head_yaw_threshold_deg"]

    def _pitch_tolerance(self, fraction):
        return fraction * self.settings["head_pitch_threshold_deg"]

    def _within_absolute_limits(self, yaw, pitch):
        return abs(yaw) <= self.settings["calibration_max_abs_yaw_deg"] + EPSILON and abs(pitch) <= self.settings["calibration_max_abs_pitch_deg"] + EPSILON

    def _update_calibration(self, timestamp, face_detected, features, eyes_open):
        if self.calibrated or not face_detected:
            return
        if self._calibration_started_at is None:
            self._calibration_started_at = timestamp
            covered = 0.0
        else:
            covered = min(max(0.0, timestamp - self._calibration_last_face_at), self._sample_gap_cap())
        self._calibration_last_face_at = timestamp
        self._calibration_face_seconds += covered
        yaw = float(features["yaw"])
        pitch = float(features["pitch"])
        if eyes_open:
            self._calibration_open_samples.append((yaw, pitch, covered))
        accepted = eyes_open and self._within_absolute_limits(yaw, pitch)
        if accepted:
            self._calibration_samples.append((yaw, pitch))
            self._calibration_valid_seconds += covered
        else:
            self._calibration_rejected += 1
        required = self.settings["calibration_seconds"]
        if self._calibration_face_seconds < required - EPSILON:
            return
        if self._calibration_samples and self._calibration_valid_seconds >= CALIBRATION_MIN_VALID_RATIO * required - EPSILON:
            neutral_yaw = float(median(sample[0] for sample in self._calibration_samples))
            neutral_pitch = float(median(sample[1] for sample in self._calibration_samples))
            logger.info(
                "Hiệu chỉnh tư thế đầu xong: yaw %s°, pitch %s° từ %d mẫu hợp lệ (bỏ %d mẫu lệch hoặc nhắm mắt, %s giây có mặt)",
                _vn(neutral_yaw),
                _vn(neutral_pitch),
                len(self._calibration_samples),
                self._calibration_rejected,
                _vn(self._calibration_face_seconds),
            )
            self._finish_calibration(neutral_yaw, neutral_pitch, "samples", timestamp)
            return
        limit = max(self.settings["calibration_max_seconds"], required)
        if self._calibration_face_seconds < limit - EPSILON:
            return
        stable = self._stable_pose(self._calibration_open_samples, required)
        if stable is not None:
            logger.warning(
                "Không đủ mẫu nhìn thẳng trong giới hạn tuyệt đối sau %s giây có mặt — dùng tư thế ổn định yaw %s°, pitch %s° (%d/%d mẫu mắt mở nằm quanh trung vị); camera có thể đặt lệch",
                _vn(self._calibration_face_seconds),
                _vn(stable[0]),
                _vn(stable[1]),
                stable[2],
                len(self._calibration_open_samples),
            )
            self._finish_calibration(stable[0], stable[1], "stable", timestamp)
            return
        logger.warning(
            "Không đủ mẫu hiệu chỉnh hợp lệ và tư thế không ổn định sau %s giây có mặt (%d mẫu hợp lệ, %d mẫu mắt mở) — tạm dùng yaw 0°, pitch 0°, không dùng tư thế để bỏ qua mắt nhắm, chờ tái neo",
            _vn(self._calibration_face_seconds),
            len(self._calibration_samples),
            len(self._calibration_open_samples),
        )
        self._finish_calibration(0.0, 0.0, "fallback", timestamp)

    def _stable_pose(self, samples, required_seconds):
        if not samples:
            return None
        if sum(sample[2] for sample in samples) < CALIBRATION_MIN_VALID_RATIO * required_seconds - EPSILON:
            return None
        center_yaw = median(sample[0] for sample in samples)
        center_pitch = median(sample[1] for sample in samples)
        yaw_tolerance = self._yaw_tolerance(CALIBRATION_STABLE_TOLERANCE_FRACTION)
        pitch_tolerance = self._pitch_tolerance(CALIBRATION_STABLE_TOLERANCE_FRACTION)
        inliers = [sample for sample in samples if abs(sample[0] - center_yaw) <= yaw_tolerance + EPSILON and abs(sample[1] - center_pitch) <= pitch_tolerance + EPSILON]
        if len(inliers) < CALIBRATION_STABLE_MIN_RATIO * len(samples) - EPSILON:
            return None
        return float(median(sample[0] for sample in inliers)), float(median(sample[1] for sample in inliers)), len(inliers)

    def _finish_calibration(self, neutral_yaw, neutral_pitch, source, timestamp):
        self.neutral_yaw = neutral_yaw
        self.neutral_pitch = neutral_pitch
        self.anchor_yaw = neutral_yaw
        self.anchor_pitch = neutral_pitch
        self.calibrated = True
        self.calibration_source = source
        self._calibration_samples = []
        self._calibration_open_samples = []
        self._recal_history.clear()
        self._reanchor_history.clear()
        self._recal_covered = 0.0
        self._recal_updated_at = None
        self._recal_logged = (neutral_yaw, neutral_pitch)
        self._pose_deviation = None

    def _pose_deviation_reason(self, features):
        yaw_offset = features["yaw"] - self.neutral_yaw
        pitch_offset = features["pitch"] - self.neutral_pitch
        pitch_limit = self.settings["eye_closed_max_pitch_down_deg"]
        if pitch_limit > 0 and abs(pitch_offset) >= pitch_limit - EPSILON:
            return "head_down" if pitch_offset > 0 else "head_up"
        yaw_limit = self.settings["eye_closed_max_yaw_deg"]
        if yaw_limit > 0 and abs(yaw_offset) >= yaw_limit - EPSILON:
            return "head_turned"
        return None

    def _eyes_were_open_before(self, timestamp):
        window_start = timestamp - EYE_PRE_POSE_LOOKBACK_SECONDS - EPSILON
        window_end = timestamp - EYE_PRE_POSE_EXCLUDE_SECONDS + EPSILON
        samples = [closed for moment, deviated, closed in self._eye_history if window_start <= moment <= window_end and not deviated]
        if not samples:
            return True
        return sum(1 for closed in samples if closed) < EYE_PRE_POSE_CLOSED_RATIO * len(samples) - EPSILON

    def _eye_ignore_reason(self, timestamp, face_detected, features, smoothed, behavior_conditions, raw_eye_closed, pose_only):
        if not face_detected:
            self._pose_deviation = None
            self._eye_history.clear()
            return None
        reason = None
        pose_reason = self._pose_deviation_reason(features) if self.pose_neutral_trusted else None
        closed_now = bool(raw_eye_closed and not pose_only)
        if pose_reason is not None:
            deviation = self._pose_deviation
            if deviation is None:
                deviation = {"started_at": timestamp, "ignore": self._eyes_were_open_before(timestamp), "closed_since": None}
                self._pose_deviation = deviation
            if closed_now:
                if deviation["closed_since"] is None:
                    deviation["closed_since"] = timestamp
            else:
                deviation["closed_since"] = None
            if closed_now and self._object_recent(timestamp):
                deviation["closed_since"] = timestamp
            limit = EYE_POSE_IGNORE_MAX_SECONDS
            if deviation["ignore"] and limit is not None and deviation["closed_since"] is not None and timestamp - deviation["closed_since"] >= limit - EPSILON:
                deviation["ignore"] = False
                self._eye_run = Episode(event_type="run", started_at=deviation["closed_since"], last_active_at=timestamp)
                logger.info(
                    "Mắt nhắm liên tục %s giây khi đầu lệch (%s) — thôi bỏ qua mắt nhắm, tính là buồn ngủ",
                    _vn(timestamp - deviation["closed_since"]),
                    EYE_IGNORE_LABELS.get(pose_reason, pose_reason),
                )
            if deviation["ignore"]:
                reason = pose_reason
        else:
            self._pose_deviation = None
        if reason is None:
            for event_type in EYE_BLOCKING_BEHAVIORS:
                if self._near_face_active(event_type, smoothed, behavior_conditions):
                    reason = event_type
                    break
        self._eye_history.append((timestamp, pose_reason is not None, closed_now))
        while self._eye_history and self._eye_history[0][0] < timestamp - EYE_HISTORY_SECONDS - EPSILON:
            self._eye_history.popleft()
        return reason

    def _object_recent(self, timestamp):
        return self._object_seen_at is not None and timestamp - self._object_seen_at <= EYE_POSE_OBJECT_HOLD_SECONDS + EPSILON

    def _near_face_active(self, event_type, smoothed, behavior_conditions):
        signal, threshold_key = BEHAVIOR_SIGNALS[event_type]
        near_key = f"{signal}{NEAR_FACE_SUFFIX}"
        if near_key in smoothed:
            return smoothed[near_key] >= self.settings[threshold_key]
        return behavior_conditions[event_type].active

    def _update_reanchor(self, timestamp, face_detected, features, usable):
        if not self.calibrated or self.calibration_source != "fallback":
            return
        history = self._reanchor_history
        window = max(self.settings["calibration_max_seconds"], self.settings["calibration_seconds"])
        if face_detected and usable:
            yaw = float(features["yaw"])
            pitch = float(features["pitch"])
            if self._within_absolute_limits(yaw, pitch):
                covered = min(max(0.0, timestamp - history[-1][0]), self._sample_gap_cap()) if history else 0.0
                history.append((timestamp, yaw, pitch, covered))
        while history and history[0][0] < timestamp - window - EPSILON:
            history.popleft()
        if not history:
            return
        covered_total = sum(item[3] for item in list(history)[1:])
        if covered_total < self.settings["calibration_seconds"] - EPSILON:
            return
        neutral_yaw = float(median(item[1] for item in history))
        neutral_pitch = float(median(item[2] for item in history))
        logger.info(
            "Tái neo tư thế trung tính (trước đó mặc định 0/0): yaw %s°, pitch %s° từ %d khung nhìn gần thẳng trong %s giây",
            _vn(neutral_yaw),
            _vn(neutral_pitch),
            len(history),
            _vn(covered_total),
        )
        self._finish_calibration(neutral_yaw, neutral_pitch, "samples", timestamp)

    def _update_recalibration(self, timestamp, face_detected, features, usable):
        window = self.settings["recalibration_window_seconds"]
        if window <= 0 or not self.calibrated:
            return
        history = self._recal_history
        if face_detected and usable:
            yaw = float(features["yaw"])
            pitch = float(features["pitch"])
            near_neutral = abs(yaw - self.neutral_yaw) < self._yaw_tolerance(RECALIBRATION_NEAR_FRACTION) and abs(pitch - self.neutral_pitch) < self._pitch_tolerance(RECALIBRATION_NEAR_FRACTION)
            if near_neutral:
                covered = min(max(0.0, timestamp - history[-1][0]), self._sample_gap_cap()) if history else 0.0
                history.append([timestamp, yaw, pitch, covered])
                self._recal_covered += covered
        while history and history[0][0] < timestamp - window - EPSILON:
            removed = history.popleft()
            self._recal_covered -= removed[3]
            if history:
                self._recal_covered -= history[0][3]
                history[0][3] = 0.0
        if not history:
            self._recal_covered = 0.0
            return
        if self._recal_covered < RECALIBRATION_MIN_COVERAGE * window - EPSILON:
            return
        if self._recal_updated_at is not None and timestamp - self._recal_updated_at < RECALIBRATION_UPDATE_SECONDS - EPSILON:
            return
        self._recal_updated_at = timestamp
        self.neutral_yaw = float(_clamp(median(item[1] for item in history), self.anchor_yaw, self._yaw_tolerance(RECALIBRATION_MAX_DRIFT_FRACTION)))
        self.neutral_pitch = float(_clamp(median(item[2] for item in history), self.anchor_pitch, self._pitch_tolerance(RECALIBRATION_MAX_DRIFT_FRACTION)))
        logged_yaw, logged_pitch = self._recal_logged
        if abs(self.neutral_yaw - logged_yaw) >= RECALIBRATION_LOG_DELTA_DEG or abs(self.neutral_pitch - logged_pitch) >= RECALIBRATION_LOG_DELTA_DEG:
            logger.info(
                "Tái hiệu chỉnh tư thế trung tính: yaw %s° → %s°, pitch %s° → %s° (trung vị %d khung nhìn gần thẳng trong %s giây, giới hạn trôi quanh mốc yaw %s°, pitch %s°)",
                _vn(logged_yaw),
                _vn(self.neutral_yaw),
                _vn(logged_pitch),
                _vn(self.neutral_pitch),
                len(history),
                _vn(window, 0),
                _vn(self.anchor_yaw),
                _vn(self.anchor_pitch),
            )
            self._recal_logged = (self.neutral_yaw, self.neutral_pitch)

    def _eye_condition(self, face_detected, features, smoothed, pose_only=False):
        if not face_detected or pose_only:
            return Condition(source="none")
        if "eye_closed" in smoothed:
            probability = smoothed["eye_closed"]
            return Condition(probability >= self.settings["eye_closed_prob_threshold"], probability, "model")
        threshold = self.settings["ear_closed_threshold"]
        ear = features["ear"]
        if ear is None:
            return Condition(source="none")
        active = ear < threshold
        confidence = geometric_confidence(2.0 * threshold - ear, threshold) if active else 0.0
        return Condition(active, confidence, "geometry")

    def _yawn_condition(self, face_detected, features, smoothed, pose_only=False):
        if not face_detected or pose_only:
            return Condition(source="none")
        if "yawn" in smoothed:
            probability = smoothed["yawn"]
            return Condition(probability >= self.settings["yawn_prob_threshold"], probability, "model")
        threshold = self.settings["mar_yawn_threshold"]
        mar = features["mar"]
        if mar is None:
            return Condition(source="none")
        active = mar >= threshold
        confidence = geometric_confidence(mar, threshold) if active else 0.0
        return Condition(active, confidence, "geometry")

    def _head_condition(self, face_detected, features, smoothed, eyes_closed_counted=False):
        if not face_detected or not self.calibrated:
            return Condition(source="none")
        confidences = []
        yaw_threshold = self.settings["head_yaw_threshold_deg"]
        pitch_threshold = self.settings["head_pitch_threshold_deg"]
        yaw_offset = abs(features["yaw"] - self.neutral_yaw)
        pitch_offset = abs(features["pitch"] - self.neutral_pitch)
        if yaw_offset >= yaw_threshold:
            confidences.append(geometric_confidence(yaw_offset, yaw_threshold))
        if pitch_offset >= pitch_threshold and not eyes_closed_counted:
            confidences.append(geometric_confidence(pitch_offset, pitch_threshold))
        looking_away = smoothed.get("looking_away")
        if looking_away is not None and looking_away >= self.settings["looking_away_prob_threshold"]:
            confidences.append(looking_away)
        if not confidences:
            return Condition(source="geometry")
        return Condition(True, max(confidences), "geometry")

    def _probability_condition(self, smoothed, signal, threshold_key):
        probability = smoothed.get(signal)
        if probability is None:
            return Condition(source="none")
        return Condition(probability >= self.settings[threshold_key], probability, "model")

    def _update_perclos(self, timestamp, face_detected, eye_closed, include=True):
        window = self.settings["perclos_window_seconds"]
        gap_cap = self._sample_gap_cap()
        history = self._perclos_history
        if face_detected and include:
            covered = min(max(0.0, timestamp - history[-1][0]), gap_cap) if history else 0.0
            history.append([timestamp, bool(eye_closed), covered])
            self._perclos_covered += covered
            self._perclos_closed += 1 if eye_closed else 0
        while history and history[0][0] < timestamp - window - EPSILON:
            removed = history.popleft()
            self._perclos_closed -= 1 if removed[1] else 0
            self._perclos_covered -= removed[2]
            if history:
                self._perclos_covered -= history[0][2]
                history[0][2] = 0.0
        if not history:
            self._perclos_closed = 0
            self._perclos_covered = 0.0
        if not face_detected or not history:
            return None, False
        perclos = self._perclos_closed / len(history)
        return perclos, self._perclos_covered >= 0.5 * window - EPSILON

    def _advance_run(self, run, timestamp, active):
        gap = self.settings["episode_gap_tolerance_seconds"]
        if run is not None and timestamp - run.last_active_at > gap + EPSILON:
            run = None
        if not active:
            return run
        if run is None:
            run = Episode(event_type="run", started_at=timestamp, last_active_at=timestamp)
        run.last_active_at = timestamp
        return run

    def _duration_level(self, event_type, duration):
        level = 0
        for candidate, key in DURATION_LEVEL_KEYS[event_type]:
            if duration >= self.settings[key] - EPSILON:
                level = max(level, candidate)
        return level

    def _eye_closure_level(self, eye_closed_seconds):
        if eye_closed_seconds >= self.settings["eye_closed_seconds_level3"] - EPSILON:
            return 3
        if eye_closed_seconds >= self.settings["eye_closed_seconds_level2"] - EPSILON:
            return 2
        return 0

    def _perclos_level(self, perclos):
        if perclos is None:
            return 0
        if perclos >= self.settings["perclos_level2"] - EPSILON:
            return 2
        if perclos >= self.settings["perclos_level1"] - EPSILON:
            return 1
        return 0

    def _advance_drowsiness(self, timestamp, eye_condition, face_detected, perclos, perclos_valid, eye_closed_seconds, metrics_now, snapshot, alerts, events):
        eye_level = self._eye_closure_level(eye_closed_seconds)
        self._advance_episode(
            EYE_CLOSURE_KEY,
            "drowsiness",
            MAX_LEVELS["drowsiness"],
            timestamp,
            eye_condition.active,
            eye_condition.confidence,
            lambda episode: eye_level,
            metrics_now,
            snapshot,
            alerts,
            events,
        )
        perclos_level = self._perclos_level(perclos) if (face_detected and perclos_valid) else 0
        self._advance_episode(
            PERCLOS_KEY,
            "drowsiness",
            PERCLOS_MAX_LEVEL,
            timestamp,
            perclos_level >= 1,
            None,
            lambda episode: perclos_level,
            metrics_now,
            snapshot,
            alerts,
            events,
            fallback_confidence=min(1.0, perclos) if perclos is not None else 0.0,
        )

    def _advance_episode(self, key, event_type, max_level, timestamp, active, confidence, level_function, metrics_now, snapshot, alerts, events, fallback_confidence=0.0):
        gap = self.settings["episode_gap_tolerance_seconds"]
        episode = self._episodes.get(key)
        if episode is not None and timestamp - episode.last_active_at > gap + EPSILON:
            self._episodes.pop(key)
            self._close_episode(episode, timestamp, events)
            episode = None
        if not active:
            return
        if episode is None:
            episode = Episode(event_type=event_type, started_at=timestamp, last_active_at=timestamp, max_level=max_level)
            self._episodes[key] = episode
        episode.last_active_at = timestamp
        if confidence is not None:
            episode.add_confidence(confidence)
        else:
            episode.fallback_confidence = max(episode.fallback_confidence, fallback_confidence)
        level = min(int(level_function(episode)), max_level)
        if level > episode.level:
            episode.level = level
            episode.level_reached_at = timestamp
            episode.snapshot = snapshot
            episode.snapshot_metrics = self._event_metrics(event_type, metrics_now)
            alerts.append({"event_type": event_type, "level": level})
        if episode.level >= episode.max_level and not episode.emitted:
            if self._cooldown_allows(event_type, timestamp, episode.level):
                self._record_emit(self._episode_event(episode, timestamp), events)
                episode.emitted = True

    def _close_episode(self, episode, timestamp, events):
        if episode.level < 1 or episode.emitted:
            return
        event = self._episode_event(episode, timestamp)
        episode.emitted = True
        if self._cooldown_allows(episode.event_type, timestamp, episode.level):
            self._record_emit(event, events)
        else:
            self._defer(event)

    def _episode_event(self, episode, timestamp):
        confidence = episode.confidence if episode.confidence_count else episode.fallback_confidence
        return AnalyzerEvent(
            client_event_id=str(uuid.uuid4()),
            event_type=episode.event_type,
            level=episode.level,
            confidence=max(0.0, min(1.0, confidence)),
            duration_seconds=episode.duration,
            started_at=episode.started_at,
            emitted_at=timestamp,
            metrics=dict(episode.snapshot_metrics),
            snapshot=episode.snapshot,
        )

    def _cooldown_allows(self, event_type, timestamp, level):
        last = self._last_emitted.get(event_type)
        if last is None:
            return True
        last_at, last_level = last
        return level > last_level or timestamp - last_at >= self.settings["event_cooldown_seconds"] - EPSILON

    def _record_emit(self, event, events):
        events.append(event)
        self._last_emitted[event.event_type] = (event.emitted_at, event.level)
        deferred = self._deferred.get(event.event_type)
        if deferred is not None and deferred is not event and deferred.level <= event.level:
            del self._deferred[event.event_type]

    def _defer(self, event):
        current = self._deferred.get(event.event_type)
        if current is None or event.level > current.level:
            self._deferred[event.event_type] = event

    def _release_deferred(self, timestamp, events):
        for event_type in list(self._deferred.keys()):
            event = self._deferred[event_type]
            if self._cooldown_allows(event_type, timestamp, event.level):
                del self._deferred[event_type]
                event.emitted_at = timestamp
                self._record_emit(event, events)

    def _advance_yawning(self, timestamp, yawn_condition, metrics_now, snapshot, alerts, events):
        gap = self.settings["episode_gap_tolerance_seconds"]
        minimum = self.settings["yawn_min_seconds"]
        run = self._yawn_run
        if run is not None and timestamp - run.last_active_at > gap + EPSILON:
            if run.duration >= minimum - EPSILON:
                self._yawns.append(run)
            run = None
        if yawn_condition.active:
            if run is None:
                run = Episode(event_type="yawn", started_at=timestamp, last_active_at=timestamp)
            run.last_active_at = timestamp
            run.add_confidence(yawn_condition.confidence)
            if run.duration >= minimum - EPSILON and run.snapshot is None:
                run.snapshot = snapshot
                run.snapshot_metrics = self._event_metrics("yawning", metrics_now)
        self._yawn_run = run

        window = self.settings["yawn_window_seconds"]
        while self._yawns and self._yawns[0].last_active_at < timestamp - window - EPSILON:
            self._yawns.popleft()
        count = len(self._yawns)
        level = 0
        if count >= self.settings["yawn_count_level2"] - EPSILON:
            level = 2
        elif count >= self.settings["yawn_count_level1"] - EPSILON:
            level = 1
        if level > self._yawn_level:
            alerts.append({"event_type": "yawning", "level": level})
            latest = self._yawns[-1]
            earliest = self._yawns[0]
            confidence = sum(yawn.confidence for yawn in self._yawns) / count
            metrics = dict(latest.snapshot_metrics)
            metrics["yawn_count"] = count
            event = AnalyzerEvent(
                client_event_id=str(uuid.uuid4()),
                event_type="yawning",
                level=level,
                confidence=max(0.0, min(1.0, confidence)),
                duration_seconds=latest.last_active_at - earliest.started_at,
                started_at=earliest.started_at,
                emitted_at=timestamp,
                metrics=metrics,
                snapshot=latest.snapshot,
            )
            if self._cooldown_allows("yawning", timestamp, level):
                self._record_emit(event, events)
            else:
                self._defer(event)
        self._yawn_level = level

    def _metrics_now(self, features, smoothed, perclos, eye_closed_seconds):
        metrics = {}
        if features is not None:
            metrics["ear"] = _round(features.get("ear"))
            metrics["mar"] = _round(features.get("mar"))
            metrics["yaw"] = _round(features.get("yaw"), 2)
            metrics["pitch"] = _round(features.get("pitch"), 2)
            if self.calibrated:
                metrics["yaw_offset"] = _round(features.get("yaw") - self.neutral_yaw, 2)
                metrics["pitch_offset"] = _round(features.get("pitch") - self.neutral_pitch, 2)
        if perclos is not None:
            metrics["perclos"] = _round(perclos)
        metrics["eye_closed_seconds"] = _round(eye_closed_seconds, 3)
        for signal, value in smoothed.items():
            metrics[f"{signal}_prob"] = _round(value)
        return metrics

    def _event_metrics(self, event_type, metrics_now):
        relevant = {
            "drowsiness": ("ear", "perclos", "eye_closed_seconds", "eye_closed_prob", "yaw", "pitch"),
            "yawning": ("mar", "ear", "yawn_prob"),
            "head_turned": ("yaw", "pitch", "yaw_offset", "pitch_offset", "looking_away_prob"),
            "phone_usage": ("phone_usage_prob", "ear", "yaw", "pitch"),
            "smoking": ("smoking_prob", "mar"),
            "hands_off_wheel": ("hands_off_wheel_prob",),
            "drinking": ("drinking_prob", "mar"),
            "no_face": (),
        }[event_type]
        return {key: metrics_now[key] for key in relevant if metrics_now.get(key) is not None}

    def _telemetry(self, face_detected, features, perclos):
        active_alerts = self.active_alerts()
        highest = max((alert["level"] for alert in active_alerts), default=0)
        if highest >= 1:
            state = f"level{highest}"
        elif not face_detected:
            state = "no_face"
        elif self.is_calibrating:
            state = "calibrating"
        else:
            state = "normal"
        return {
            "state": state,
            "active_alerts": active_alerts,
            "face_detected": face_detected,
            "ear": _round(features["ear"]) if features else None,
            "mar": _round(features["mar"]) if features else None,
            "perclos": _round(perclos) if (face_detected and perclos is not None) else None,
            "yaw": _round(features["yaw"], 2) if features else None,
            "pitch": _round(features["pitch"], 2) if features else None,
        }
