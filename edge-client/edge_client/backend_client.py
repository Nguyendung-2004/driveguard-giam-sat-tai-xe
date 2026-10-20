import json
import logging
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import requests

logger = logging.getLogger("edge_client.backend")

PERMANENT_REJECT_STATUSES = {400, 413, 422}
MAX_EVENT_FAILURES = 20
MAX_CONSECUTIVE_FAILURES = 3
FRAME_MAX_BYTES = 300 * 1024
SNAPSHOT_MAX_BYTES = 2 * 1024 * 1024


def encode_jpeg(frame, max_width=480, quality=70, max_bytes=None):
    image = frame
    height, width = image.shape[:2]
    if max_width and width > max_width:
        new_height = max(1, int(round(height * max_width / width)))
        image = cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)
    while True:
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise ValueError("Không mã hóa được ảnh JPEG")
        data = buffer.tobytes()
        if not max_bytes or len(data) <= max_bytes or quality <= 30:
            return data
        quality -= 10


class LogThrottle:
    def __init__(self, interval=30.0, clock=time.monotonic):
        self.interval = interval
        self.clock = clock
        self._last = {}

    def allow(self, key):
        now = self.clock()
        last = self._last.get(key)
        if last is None or now - last >= self.interval:
            self._last[key] = now
            return True
        return False


class BackendClient:
    def __init__(self, api_base, device_key, outbox_dir, timeout=5.0, session=None):
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"X-Device-Key": device_key, "User-Agent": "DriveGuard-Edge/1.0"})
        self.outbox_dir = Path(outbox_dir)
        self.failed_dir = self.outbox_dir / "failed"
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self._outbox_lock = threading.RLock()
        self._sequence = 0
        self._throttle = LogThrottle()
        self._failures = {}
        self.stale_trip_ids = set()

    def _url(self, path):
        return f"{self.api_base}{path}"

    def _request(self, method, path, **kwargs):
        kwargs.setdefault("timeout", self.timeout)
        try:
            return self.session.request(method, self._url(path), **kwargs)
        except requests.RequestException as exc:
            if self._throttle.allow(f"conn:{path}"):
                logger.warning("Không kết nối được backend (%s %s): %s", method, path, exc.__class__.__name__)
            return None

    @staticmethod
    def _detail(response):
        try:
            body = response.json()
            if isinstance(body, dict) and "detail" in body:
                return body["detail"]
            return body
        except ValueError:
            return response.text[:200]

    def fetch_config(self):
        response = self._request("GET", "/api/device/config")
        if response is None:
            return None
        if response.status_code != 200:
            logger.warning("Lấy cấu hình thất bại (%s): %s", response.status_code, self._detail(response))
            return None
        return response.json()

    def start_trip(self, driver_id=None):
        body = {"driver_id": int(driver_id)} if driver_id else {}
        response = self._request("POST", "/api/device/trips/start", json=body)
        if response is None:
            return None
        if response.status_code not in (200, 201):
            logger.warning("Bắt đầu hành trình thất bại (%s): %s", response.status_code, self._detail(response))
            return None
        return response.json()

    def end_trip(self, trip_id):
        response = self._request("POST", f"/api/device/trips/{trip_id}/end")
        if response is None:
            return None
        if response.status_code != 200:
            logger.warning("Kết thúc hành trình thất bại (%s): %s", response.status_code, self._detail(response))
            return None
        return response.json()

    def send_heartbeat(self, payload):
        response = self._request("POST", "/api/device/heartbeat", json=payload)
        if response is None:
            return False
        if response.status_code != 200:
            if self._throttle.allow(f"heartbeat:{response.status_code}"):
                logger.warning("Heartbeat bị từ chối (%s): %s", response.status_code, self._detail(response))
            return False
        return True

    def send_frame(self, jpeg_bytes):
        files = {"frame": ("frame.jpg", jpeg_bytes, "image/jpeg")}
        response = self._request("POST", "/api/device/frame", files=files)
        if response is None:
            return False
        if response.status_code != 200:
            if self._throttle.allow(f"frame:{response.status_code}"):
                logger.warning("Gửi khung hình bị từ chối (%s): %s", response.status_code, self._detail(response))
            return False
        return True

    def _send_event(self, payload, snapshot_jpeg):
        files = {"payload": (None, json.dumps(payload, ensure_ascii=False).encode("utf-8"))}
        if snapshot_jpeg:
            files["snapshot"] = ("snapshot.jpg", snapshot_jpeg, "image/jpeg")
        return self._request("POST", "/api/device/events", files=files)

    def post_event(self, payload, snapshot_jpeg=None):
        response = self._send_event(payload, snapshot_jpeg)
        if response is not None and response.status_code == 404 and payload.get("trip_id") is not None:
            stale_trip_id = payload["trip_id"]
            self.stale_trip_ids.add(stale_trip_id)
            logger.warning(
                "Trung tâm không còn hành trình #%s (%s), gửi lại sự kiện %s không kèm trip_id",
                stale_trip_id,
                self._detail(response),
                payload.get("client_event_id"),
            )
            payload["trip_id"] = None
            response = self._send_event(payload, snapshot_jpeg)
        if response is None:
            return "offline"
        if response.status_code in (200, 201):
            return "sent"
        if response.status_code in PERMANENT_REJECT_STATUSES:
            logger.error("Sự kiện %s bị từ chối (%s): %s", payload.get("client_event_id"), response.status_code, self._detail(response))
            return "rejected"
        if self._throttle.allow(f"event:{response.status_code}"):
            logger.warning("Gửi sự kiện thất bại (%s), giữ lại trong hàng đợi: %s", response.status_code, self._detail(response))
        return "retry"

    def enqueue_event(self, payload, snapshot_jpeg=None):
        with self._outbox_lock:
            self._sequence += 1
            stem = f"{time.time_ns():020d}_{self._sequence:06d}_{payload['client_event_id']}"
            if snapshot_jpeg:
                (self.outbox_dir / f"{stem}.jpg").write_bytes(snapshot_jpeg)
            temporary = self.outbox_dir / f"{stem}.json.tmp"
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            final = self.outbox_dir / f"{stem}.json"
            os.replace(temporary, final)
            return final

    def pending_events(self):
        return sorted(self.outbox_dir.glob("*.json"))

    def pending_count(self):
        return len(self.pending_events())

    def flush_outbox(self):
        summary = {"sent": 0, "rejected": 0, "remaining": 0}
        with self._outbox_lock:
            pending = sorted(self.pending_events(), key=lambda path: (self._failures.get(path.name, 0) > 0, path.name))
            consecutive_failures = 0
            for json_path in pending:
                snapshot_path = json_path.with_suffix(".jpg")
                try:
                    payload = json.loads(json_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    logger.error("Bỏ tệp hàng đợi hỏng %s: %s", json_path.name, exc)
                    self._move_failed(json_path, snapshot_path)
                    summary["rejected"] += 1
                    continue
                if payload.get("trip_id") is not None and payload["trip_id"] in self.stale_trip_ids:
                    payload["trip_id"] = None
                    self._write_payload(json_path, payload)
                original_trip_id = payload.get("trip_id")
                snapshot = snapshot_path.read_bytes() if snapshot_path.exists() else None
                result = self.post_event(payload, snapshot)
                if payload.get("trip_id") != original_trip_id and result not in ("sent", "rejected"):
                    self._write_payload(json_path, payload)
                if result == "sent":
                    json_path.unlink(missing_ok=True)
                    snapshot_path.unlink(missing_ok=True)
                    self._failures.pop(json_path.name, None)
                    summary["sent"] += 1
                    consecutive_failures = 0
                elif result == "rejected":
                    self._move_failed(json_path, snapshot_path)
                    summary["rejected"] += 1
                    consecutive_failures = 0
                elif result == "offline":
                    break
                else:
                    failures = self._failures.get(json_path.name, 0) + 1
                    self._failures[json_path.name] = failures
                    if failures >= MAX_EVENT_FAILURES and summary["sent"]:
                        logger.error(
                            "Sự kiện %s thất bại %d lần trong khi các sự kiện khác vẫn gửi được, chuyển sang %s",
                            payload.get("client_event_id"),
                            failures,
                            self.failed_dir,
                        )
                        self._move_failed(json_path, snapshot_path)
                        summary["rejected"] += 1
                        continue
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        break
            summary["remaining"] = self.pending_count()
        return summary

    @staticmethod
    def _write_payload(json_path, payload):
        temporary = json_path.with_name(json_path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, json_path)

    def _move_failed(self, json_path, snapshot_path):
        self.failed_dir.mkdir(parents=True, exist_ok=True)
        self._failures.pop(json_path.name, None)
        for path in (json_path, snapshot_path):
            if path.exists():
                shutil.move(str(path), str(self.failed_dir / path.name))

    def submit_event(self, payload, snapshot_jpeg=None):
        self.enqueue_event(payload, snapshot_jpeg)
        return self.flush_outbox()

    def close(self):
        self.session.close()


class BackendWorker:
    def __init__(
        self,
        client,
        driver_id=None,
        heartbeat_interval=1.0,
        frame_interval=0.5,
        config_interval=60.0,
        outbox_retry_interval=5.0,
        clock=time.monotonic,
    ):
        self.client = client
        self.driver_id = driver_id
        self.heartbeat_interval = heartbeat_interval
        self.frame_interval = frame_interval
        self.config_interval = config_interval
        self.outbox_retry_interval = outbox_retry_interval
        self.clock = clock
        self.trip_id = None
        self.trip = None
        self.config = None
        self.stats = {"heartbeats": 0, "heartbeat_failures": 0, "frames": 0, "events_sent": 0, "events_rejected": 0}
        self._lock = threading.Lock()
        self._telemetry = None
        self._frame = None
        self._pending_settings = None
        self._events = queue.Queue()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        self._last_heartbeat = None
        self._last_frame = None
        self._last_config = None
        self._last_flush = None

    def _apply_config(self, config):
        if not config:
            return
        self.config = config
        settings = config.get("settings") or {}
        with self._lock:
            self._pending_settings = dict(settings)

    def pop_settings(self):
        with self._lock:
            settings = self._pending_settings
            self._pending_settings = None
        return settings

    def start(self, start_trip=True):
        config = self.client.fetch_config()
        self._last_config = self.clock()
        if config:
            self._apply_config(config)
            device = config.get("device") or {}
            vehicle = config.get("vehicle") or {}
            driver = config.get("driver") or {}
            logger.info(
                "Đã đồng bộ cấu hình: thiết bị %s, xe %s, tài xế %s, %d ngưỡng",
                device.get("device_code", "?"),
                vehicle.get("plate_number", "chưa gắn"),
                driver.get("full_name", "chưa phân công"),
                len(config.get("settings") or {}),
            )
        if start_trip:
            self._try_start_trip()
        self._thread = threading.Thread(target=self._run, name="driveguard-backend", daemon=True)
        self._thread.start()

    def _try_start_trip(self):
        trip = self.client.start_trip(self.driver_id)
        if trip and trip.get("id") is not None:
            self.trip = trip
            self.trip_id = trip["id"]
            logger.info("Bắt đầu hành trình #%s", self.trip_id)
        return trip

    def update_telemetry(self, payload):
        with self._lock:
            self._telemetry = payload

    def wants_frame(self):
        with self._lock:
            if self._frame is not None:
                return False
        return self._last_frame is None or self.clock() - self._last_frame >= self.frame_interval

    def offer_frame(self, frame):
        if not self.wants_frame():
            return False
        with self._lock:
            self._frame = frame
        self._wake.set()
        return True

    def submit_event(self, payload, snapshot_frame=None):
        self._events.put((payload, snapshot_frame))
        self._wake.set()

    def _drain_events(self):
        drained = 0
        while True:
            try:
                payload, snapshot_frame = self._events.get_nowait()
            except queue.Empty:
                return drained
            if payload.get("trip_id") is None and self.trip_id is not None:
                payload["trip_id"] = self.trip_id
            snapshot = None
            if snapshot_frame is not None:
                try:
                    snapshot = encode_jpeg(snapshot_frame, max_width=960, quality=85, max_bytes=SNAPSHOT_MAX_BYTES)
                except Exception as exc:
                    logger.warning("Không mã hóa được ảnh minh chứng: %s", exc)
            self.client.enqueue_event(payload, snapshot)
            drained += 1

    def _flush(self):
        summary = self.client.flush_outbox()
        self.stats["events_sent"] += summary["sent"]
        self.stats["events_rejected"] += summary["rejected"]
        if summary["sent"]:
            logger.info("Đã gửi %d sự kiện lên trung tâm (còn chờ %d)", summary["sent"], summary["remaining"])
        self._last_flush = self.clock()
        if self.trip_id is not None and self.trip_id in self.client.stale_trip_ids and not self._stop.is_set():
            logger.warning("Hành trình #%s không còn trên trung tâm, mở hành trình mới", self.trip_id)
            self.trip_id = None
            self.trip = None
            self._try_start_trip()
        return summary

    def tick(self):
        now = self.clock()
        if self._drain_events() or (
            self.client.pending_count() and (self._last_flush is None or now - self._last_flush >= self.outbox_retry_interval)
        ):
            self._flush()
        with self._lock:
            telemetry = self._telemetry
            frame = self._frame
            self._frame = None
        if telemetry is not None and (self._last_heartbeat is None or now - self._last_heartbeat >= self.heartbeat_interval):
            payload = dict(telemetry)
            payload["trip_id"] = self.trip_id
            self._last_heartbeat = now
            if self.client.send_heartbeat(payload):
                self.stats["heartbeats"] += 1
            else:
                self.stats["heartbeat_failures"] += 1
        if frame is not None:
            self._last_frame = now
            try:
                jpeg = encode_jpeg(frame, max_width=480, quality=70, max_bytes=FRAME_MAX_BYTES)
                if self.client.send_frame(jpeg):
                    self.stats["frames"] += 1
            except Exception as exc:
                logger.debug("Bỏ qua khung hình: %s", exc)
        if self._last_config is None or now - self._last_config >= self.config_interval:
            self._last_config = now
            config = self.client.fetch_config()
            if config:
                self._apply_config(config)
            if self.trip_id is None:
                self._try_start_trip()

    def _run(self):
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:
                logger.exception("Lỗi luồng đồng bộ backend: %s", exc)
            self._wake.wait(0.05)
            self._wake.clear()

    def stop(self, end_trip=True, timeout=15.0):
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        self._drain_events()
        self._flush()
        pending = self.client.pending_count()
        if pending:
            logger.warning("Còn %d sự kiện trong hàng đợi %s, sẽ gửi lại ở lần chạy sau", pending, self.client.outbox_dir)
        if end_trip and self.trip_id is not None:
            ended = self.client.end_trip(self.trip_id)
            if ended:
                logger.info("Đã kết thúc hành trình #%s", self.trip_id)
        self.client.close()
