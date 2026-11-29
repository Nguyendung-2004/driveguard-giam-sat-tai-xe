import base64
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from app import PROJECT_ROOT

EDGE_ROOT = PROJECT_ROOT / "edge-client"
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

MAX_SESSIONS = 2
INFERENCE_THREADS = 2
PREVIEW_MAX_SIDE = 960
SNAPSHOT_MAX_SIDE = 480
JPEG_QUALITY = 80
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FINDING_ORDER = ("drowsiness", "yawning", "head_turned", "phone_usage", "smoking", "drinking", "no_face")
FINDING_LABELS = {
    "drowsiness": "Mắt nhắm",
    "yawning": "Ngáp",
    "head_turned": "Quay mặt sang ngang",
    "phone_usage": "Dùng điện thoại",
    "smoking": "Hút thuốc",
    "drinking": "Ăn uống",
    "no_face": "Không thấy khuôn mặt",
}
CONDITION_KEYS = {
    "drowsiness": ("eye_closed", "eye_closed", "eye_closed_prob_threshold", "ear", "ear_closed_threshold"),
    "yawning": ("yawn_open", "yawn", "yawn_prob_threshold", "mar", "mar_yawn_threshold"),
    "phone_usage": ("phone_usage", "phone_usage", "phone_prob_threshold", None, None),
    "smoking": ("smoking", "smoking", "smoking_prob_threshold", None, None),
    "drinking": ("drinking", "drinking", "drinking_prob_threshold", None, None),
}

_session_slots = threading.BoundedSemaphore(MAX_SESSIONS)
_image_lock = threading.Lock()
_image_engine = None


class AnalysisBusyError(Exception):
    pass


class AnalysisInputError(Exception):
    pass


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


def _fit(frame, max_side):
    import cv2

    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return frame
    scale = max_side / float(longest)
    return cv2.resize(frame, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame, max_side=PREVIEW_MAX_SIDE, quality=JPEG_QUALITY):
    import cv2

    ok, buffer = cv2.imencode(".jpg", _fit(frame, max_side), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def decode_image(data: bytes):
    import cv2
    import numpy as np

    if not data:
        raise AnalysisInputError("Tệp ảnh rỗng")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise AnalysisInputError("Không đọc được ảnh. Hãy dùng ảnh JPG, PNG, BMP hoặc WEBP")
    return frame


def _model_bank():
    from edge_client.config import DEFAULT_DISABLED_MODELS, DEFAULT_MODELS_DIR
    from edge_client.models import ModelBank

    return ModelBank(DEFAULT_MODELS_DIR, "fp32", intra_op_threads=INFERENCE_THREADS, disabled_models=DEFAULT_DISABLED_MODELS)


def _static_landmarker(detection_confidence, tracking_confidence):
    from dgcore.face_geometry import FaceLandmarker

    return FaceLandmarker(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=float(detection_confidence),
        min_tracking_confidence=float(tracking_confidence),
    )


def _detections_out(detections):
    return [
        {
            "class_name": detection.get("class_name"),
            "signal": detection.get("signal"),
            "confidence": _round(detection.get("confidence"), 3),
            "box": [round(float(value), 1) for value in detection.get("box", [])],
            "oversize": bool(detection.get("oversize", False)),
        }
        for detection in detections or []
    ]


def models_out(bank):
    return [{"name": name, "version": runner.version} for name, runner in sorted(bank.runners.items())]


class ImageEngine:
    def __init__(self):
        self.bank = _model_bank()

    def analyze(self, frame, settings):
        from edge_client.analyzer import TemporalAnalyzer
        from edge_client.camera import FramePacket
        from edge_client.config import DEFAULT_MAX_WIDTH
        from edge_client.hud import HudRenderer
        from edge_client.pipeline import Pipeline

        for runner in self.bank.runners.values():
            if hasattr(runner, "reset"):
                runner.reset()
        analyzer = TemporalAnalyzer(settings=settings)
        pipeline = Pipeline(self.bank, max_side=DEFAULT_MAX_WIDTH, settings=analyzer.settings, landmarker_factory=_static_landmarker)
        try:
            height, width = frame.shape[:2]
            packet = FramePacket(frame=frame.copy(), timestamp=0.0, index=0, captured_at=datetime.now())
            result = pipeline.process(packet)
            analysis = analyzer.update(0.0, result.face_detected, result.features, result.probabilities)
        finally:
            pipeline.close()
        findings = image_findings(analysis, result, analyzer.settings)
        active = [item for item in findings if item["active"]]
        telemetry = dict(analysis.telemetry)
        telemetry["active_alerts"] = [{"event_type": item["event_type"], "level": 2} for item in active if item["event_type"] != "no_face"]
        if telemetry["active_alerts"]:
            telemetry["state"] = "level2"
        elif not result.face_detected:
            telemetry["state"] = "no_face"
        else:
            telemetry["state"] = "normal"
        annotated = HudRenderer().render(result.packet.frame, telemetry, frame_result=result, latency_ms=result.latency["total_ms"], smoothed=analysis.smoothed)
        return {
            "width": int(width),
            "height": int(height),
            "face_detected": bool(result.face_detected),
            "face_rejected": result.rejection_reason,
            "metrics": {
                "ear": telemetry.get("ear"),
                "mar": telemetry.get("mar"),
                "yaw": telemetry.get("yaw"),
                "pitch": telemetry.get("pitch"),
            },
            "probabilities": {signal: _round(value) for signal, value in sorted(analysis.smoothed.items())},
            "findings": findings,
            "detections": _detections_out(result.detections),
            "verdict": "danger" if any(item["event_type"] != "no_face" for item in active) else ("no_face" if not result.face_detected else "safe"),
            "latency_ms": _round(result.latency["total_ms"], 1),
            "models": models_out(self.bank),
            "image": encode_jpeg(annotated),
        }


def image_findings(analysis, result, settings):
    conditions = analysis.conditions
    findings = []
    for event_type in FINDING_ORDER:
        item = {"event_type": event_type, "label": FINDING_LABELS[event_type], "active": False, "value": None, "threshold": None, "source": "none"}
        if event_type in CONDITION_KEYS:
            condition_key, signal, threshold_key, feature, feature_threshold_key = CONDITION_KEYS[event_type]
            item["active"] = bool(conditions.get(condition_key, False))
            if signal in analysis.smoothed:
                item.update(value=_round(analysis.smoothed[signal]), threshold=settings.get(threshold_key), source="model")
            elif feature and result.face_detected and result.features and result.features.get(feature) is not None:
                item.update(value=_round(result.features[feature]), threshold=settings.get(feature_threshold_key), source="geometry")
            if event_type == "drowsiness" and analysis.eye_ignored:
                from edge_client.analyzer import EYE_IGNORE_LABELS

                item["ignored"] = EYE_IGNORE_LABELS.get(analysis.eye_ignored, analysis.eye_ignored)
        elif event_type == "head_turned":
            features = result.features if result.face_detected else None
            if features:
                yaw_limit = float(settings["head_yaw_threshold_deg"])
                yaw = abs(float(features["yaw"]))
                item.update(active=yaw >= yaw_limit, value=_round(yaw, 1), threshold=yaw_limit, source="pose")
        else:
            item.update(active=not result.face_detected, source="face_mesh")
        findings.append(item)
    return findings


def analyze_image(data: bytes, settings: dict):
    global _image_engine
    frame = decode_image(data)
    if not _session_slots.acquire(blocking=False):
        raise AnalysisBusyError("Máy chủ đang phân tích phiên khác, thử lại sau ít giây")
    try:
        with _image_lock:
            if _image_engine is None:
                _image_engine = ImageEngine()
            return _image_engine.analyze(frame, settings)
    finally:
        _session_slots.release()


class StreamSession:
    def __init__(self, settings: dict, require_driver: bool):
        from edge_client.analyzer import TemporalAnalyzer
        from edge_client.config import DEFAULT_MAX_WIDTH
        from edge_client.hud import HudRenderer
        from edge_client.pipeline import Pipeline

        if not _session_slots.acquire(blocking=False):
            raise AnalysisBusyError("Máy chủ đang chạy đủ phiên phân tích, hãy đóng phiên khác rồi thử lại")
        try:
            self.bank = _model_bank()
            self.analyzer = TemporalAnalyzer(settings=settings, require_driver_for_objects=require_driver)
            self.pipeline = Pipeline(self.bank, max_side=DEFAULT_MAX_WIDTH, settings=self.analyzer.settings)
        except Exception:
            _session_slots.release()
            raise
        self.hud = HudRenderer()
        self.closed = False
        self.frames = 0
        self.faces = 0
        self.alert_log = []
        self.event_log = []
        self.event_counter = Counter()
        self.latency_total = 0.0
        self.last_tick = None
        self.fps = None
        self.last_timestamp = 0.0

    def _tick_fps(self):
        now = time.perf_counter()
        if self.last_tick is not None:
            instant = 1.0 / max(1e-6, now - self.last_tick)
            self.fps = instant if self.fps is None else 0.85 * self.fps + 0.15 * instant
        self.last_tick = now

    def _event_out(self, event):
        self.event_counter[(event.event_type, event.level)] += 1
        payload = {
            "event_type": event.event_type,
            "level": int(event.level),
            "confidence": _round(event.confidence),
            "duration_seconds": _round(event.duration_seconds, 2),
            "started_at": _round(event.started_at, 2),
            "emitted_at": _round(event.emitted_at, 2),
            "metrics": event.metrics,
            "snapshot": encode_jpeg(event.snapshot, SNAPSHOT_MAX_SIDE, 70) if event.snapshot is not None else None,
        }
        self.event_log.append({key: value for key, value in payload.items() if key != "snapshot"})
        return payload

    def process(self, frame, timestamp: float, render: bool = True):
        from edge_client.camera import FramePacket

        packet = FramePacket(frame=frame, timestamp=float(timestamp), index=self.frames, captured_at=datetime.now())
        result = self.pipeline.process(packet)
        analysis = self.analyzer.update(packet.timestamp, result.face_detected, result.features, result.probabilities, snapshot=packet.frame)
        self._tick_fps()
        self.frames += 1
        self.faces += 1 if result.face_detected else 0
        self.latency_total += result.latency["total_ms"]
        self.last_timestamp = packet.timestamp
        alerts = []
        for alert in analysis.alerts:
            item = {"event_type": alert["event_type"], "level": int(alert["level"]), "at": _round(packet.timestamp, 2)}
            alerts.append(item)
            self.alert_log.append(item)
        events = [self._event_out(event) for event in analysis.events]
        image = None
        if render:
            annotated = self.hud.render(
                packet.frame,
                analysis.telemetry,
                frame_result=result,
                fps=self.fps,
                latency_ms=result.latency["total_ms"],
                calibrating=self.analyzer.is_calibrating,
                yawn_count=self.analyzer.yawn_count,
                smoothed=analysis.smoothed,
                neutral=(self.analyzer.neutral_yaw, self.analyzer.neutral_pitch) if self.analyzer.calibrated else None,
                eye_ignored=analysis.eye_ignored,
            )
            image = encode_jpeg(annotated)
        return {
            "type": "frame",
            "timestamp": _round(packet.timestamp, 2),
            "index": packet.index,
            "image": image,
            "telemetry": analysis.telemetry,
            "probabilities": {signal: _round(value) for signal, value in sorted(analysis.smoothed.items())},
            "detections": _detections_out(result.detections),
            "alerts": alerts,
            "events": events,
            "yawn_count": self.analyzer.yawn_count,
            "calibrating": bool(self.analyzer.is_calibrating),
            "fps": _round(self.fps, 1),
            "latency_ms": _round(result.latency["total_ms"], 1),
        }

    def finish(self):
        events = []
        if self.frames:
            events = [self._event_out(event) for event in self.analyzer.flush(self.last_timestamp)]
        return {
            "type": "done",
            "events": events,
            "summary": self.summary(),
        }

    def summary(self):
        return {
            "frames": self.frames,
            "duration_seconds": _round(self.last_timestamp, 2),
            "face_rate": _round(self.faces / self.frames, 4) if self.frames else None,
            "latency_ms_avg": _round(self.latency_total / self.frames, 1) if self.frames else None,
            "yawn_count": self.analyzer.yawn_count,
            "alerts": list(self.alert_log),
            "events": list(self.event_log),
            "event_counts": [{"event_type": event_type, "level": level, "count": count} for (event_type, level), count in sorted(self.event_counter.items())],
            "models": models_out(self.bank),
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.pipeline.close()
        finally:
            _session_slots.release()


def video_dir(upload_dir: Path) -> Path:
    path = Path(upload_dir) / "analysis"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_video(upload_dir: Path, filename: str, data: bytes) -> dict:
    import cv2

    suffix = Path(filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise AnalysisInputError("Định dạng video chưa hỗ trợ. Hãy dùng MP4, AVI, MOV, MKV hoặc WEBM")
    if not data:
        raise AnalysisInputError("Tệp video rỗng")
    video_id = uuid.uuid4().hex
    path = video_dir(upload_dir) / f"{video_id}{suffix}"
    path.write_bytes(data)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise AnalysisInputError("Không mở được video. Tệp có thể bị hỏng hoặc dùng codec lạ")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = capture.read()
    finally:
        capture.release()
    if not ok:
        path.unlink(missing_ok=True)
        raise AnalysisInputError("Không đọc được khung hình nào từ video")
    fps = fps if 1.0 <= fps <= 240.0 else 25.0
    return {
        "video_id": video_id,
        "filename": filename,
        "fps": round(fps, 2),
        "frames": frames,
        "duration_seconds": round(frames / fps, 2) if frames else None,
        "width": width,
        "height": height,
    }


def find_video(upload_dir: Path, video_id: str) -> Path | None:
    if not video_id or not all(char in "0123456789abcdef" for char in video_id) or len(video_id) != 32:
        return None
    for path in video_dir(upload_dir).glob(f"{video_id}.*"):
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return path
    return None
