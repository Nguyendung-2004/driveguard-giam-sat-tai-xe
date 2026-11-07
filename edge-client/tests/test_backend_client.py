import json
import threading
from email.parser import BytesParser
from email.policy import default as default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from edge_client.backend_client import BackendClient, BackendWorker, encode_jpeg


class FakeBackend:
    def __init__(self):
        self.requests = []
        self.event_status = 201
        self.known_event_ids = set()
        self.known_trip_ids = {41}
        self.status_by_event_id = {}
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _body(self):
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length else b""

            def _reply(self, status, body):
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _record(self, body):
                record = {"method": self.command, "path": self.path, "headers": dict(self.headers), "body": body}
                backend.requests.append(record)
                return record

            def do_GET(self):
                self._record(self._body())
                if self.headers.get("X-Device-Key") != "dgk_test":
                    return self._reply(401, {"detail": "Khóa thiết bị không hợp lệ"})
                if self.path == "/api/device/config":
                    return self._reply(200, {"device": {"id": 1, "device_code": "DG-EDGE-001"}, "vehicle": None, "driver": None, "settings": {"ear_closed_threshold": 0.19}, "server_time": "2026-09-14T16:30:00"})
                return self._reply(404, {"detail": "Không tìm thấy"})

            def do_POST(self):
                body = self._body()
                record = self._record(body)
                if self.headers.get("X-Device-Key") != "dgk_test":
                    return self._reply(401, {"detail": "Khóa thiết bị không hợp lệ"})
                if self.path == "/api/device/trips/start":
                    return self._reply(201, {"id": 41, "status": "ongoing"})
                if self.path == "/api/device/trips/41/end":
                    return self._reply(200, {"id": 41, "status": "completed"})
                if self.path == "/api/device/heartbeat":
                    return self._reply(200, {"ok": True, "server_time": "2026-09-14T16:30:01"})
                if self.path == "/api/device/frame":
                    record["parts"] = parse_multipart(self.headers.get("Content-Type"), body)
                    return self._reply(200, {"ok": True})
                if self.path == "/api/device/events":
                    parts = parse_multipart(self.headers.get("Content-Type"), body)
                    record["parts"] = parts
                    if backend.event_status not in (200, 201):
                        return self._reply(backend.event_status, {"detail": "Lỗi giả lập"})
                    payload = json.loads(parts["payload"]["content"].decode("utf-8"))
                    record["payload"] = payload
                    forced = backend.status_by_event_id.get(payload["client_event_id"])
                    if forced:
                        return self._reply(forced, {"detail": "Lỗi giả lập theo sự kiện"})
                    if payload.get("event_type") not in ("drowsiness", "no_face", "smoking"):
                        return self._reply(422, {"detail": "event_type không hợp lệ"})
                    if payload.get("trip_id") is not None and payload["trip_id"] not in backend.known_trip_ids:
                        return self._reply(404, {"detail": "Không tìm thấy hành trình"})
                    status = 200 if payload["client_event_id"] in backend.known_event_ids else 201
                    backend.known_event_ids.add(payload["client_event_id"])
                    return self._reply(status, {"id": len(backend.known_event_ids), "client_event_id": payload["client_event_id"]})
                return self._reply(404, {"detail": "Không tìm thấy"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def of_path(self, path):
        return [request for request in self.requests if request["path"] == path]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def parse_multipart(content_type, body):
    message = BytesParser(policy=default_policy).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode("ascii") + body)
    parts = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        parts[name] = {"content": part.get_payload(decode=True), "content_type": part.get_content_type(), "filename": part.get_filename()}
    return parts


@pytest.fixture()
def backend():
    server = FakeBackend()
    yield server
    server.close()


def make_payload(event_id, event_type="drowsiness"):
    return {
        "client_event_id": event_id,
        "trip_id": 41,
        "event_type": event_type,
        "level": 3,
        "confidence": 0.91,
        "duration_seconds": 3.2,
        "started_at": "2026-09-14T16:31:10",
        "metrics": {"ear": 0.11, "perclos": 0.38},
    }


def test_config_uses_device_key_header(backend, tmp_path):
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    config = client.fetch_config()
    assert config["settings"]["ear_closed_threshold"] == 0.19
    assert backend.requests[0]["headers"]["X-Device-Key"] == "dgk_test"
    wrong = BackendClient(backend.url, "sai", tmp_path / "outbox2")
    assert wrong.fetch_config() is None


def test_trip_start_and_end(backend, tmp_path):
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    trip = client.start_trip(driver_id=3)
    assert trip["id"] == 41
    start_request = backend.of_path("/api/device/trips/start")[0]
    assert json.loads(start_request["body"]) == {"driver_id": 3}
    assert client.end_trip(41)["status"] == "completed"


def test_event_multipart_contains_payload_and_snapshot(backend, tmp_path):
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    snapshot = encode_jpeg(np.full((120, 160, 3), 200, dtype=np.uint8))
    summary = client.submit_event(make_payload("11111111-1111-4111-8111-111111111111"), snapshot)
    assert summary == {"sent": 1, "rejected": 0, "remaining": 0}
    request = backend.of_path("/api/device/events")[0]
    assert request["headers"]["Content-Type"].startswith("multipart/form-data")
    assert request["headers"]["X-Device-Key"] == "dgk_test"
    payload = json.loads(request["parts"]["payload"]["content"].decode("utf-8"))
    assert payload["client_event_id"] == "11111111-1111-4111-8111-111111111111"
    assert payload["event_type"] == "drowsiness"
    assert request["parts"]["snapshot"]["content_type"] == "image/jpeg"
    assert request["parts"]["snapshot"]["content"][:2] == b"\xff\xd8"
    assert client.pending_count() == 0


def test_outbox_keeps_events_when_backend_down_then_resends_in_order(backend, tmp_path):
    outbox = tmp_path / "outbox"
    offline = BackendClient("http://127.0.0.1:9", "dgk_test", outbox, timeout=0.5)
    ids = [f"2222222{index}-2222-4222-8222-222222222222" for index in range(3)]
    for index, event_id in enumerate(ids):
        summary = offline.submit_event(make_payload(event_id), b"\xff\xd8jpeg" if index != 1 else None)
        assert summary["sent"] == 0
    assert offline.pending_count() == 3
    assert len(list(outbox.glob("*.jpg"))) == 2

    backend.event_status = 503
    flaky = BackendClient(backend.url, "dgk_test", outbox)
    summary = flaky.flush_outbox()
    assert summary == {"sent": 0, "rejected": 0, "remaining": 3}
    assert flaky.pending_count() == 3

    backend.event_status = 201
    summary = flaky.flush_outbox()
    assert summary["sent"] == 3
    assert flaky.pending_count() == 0
    assert list(outbox.glob("*.jpg")) == []
    accepted = [request for request in backend.of_path("/api/device/events") if "payload" in request.get("parts", {})]
    sent_ids = [json.loads(request["parts"]["payload"]["content"])["client_event_id"] for request in accepted[-3:]]
    assert sent_ids == ids
    assert "snapshot" not in accepted[-2]["parts"]


def test_rejected_event_moves_to_failed_folder(backend, tmp_path):
    backend.event_status = 422
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    summary = client.submit_event(make_payload("33333333-3333-4333-8333-333333333333"), b"\xff\xd8x")
    assert summary["rejected"] == 1
    assert client.pending_count() == 0
    assert len(list((tmp_path / "outbox" / "failed").glob("*.json"))) == 1


def event_payloads(backend):
    return [request["payload"] for request in backend.of_path("/api/device/events") if "payload" in request]


def test_stale_trip_event_is_resent_without_trip_and_does_not_block_queue(backend, tmp_path):
    outbox = tmp_path / "outbox"
    offline = BackendClient("http://127.0.0.1:9", "dgk_test", outbox, timeout=0.5)
    stale = dict(make_payload("55555555-5555-4555-8555-555555555551"), trip_id=99999999)
    invalid = make_payload("55555555-5555-4555-8555-555555555552", event_type="khong_hop_le")
    fresh = make_payload("55555555-5555-4555-8555-555555555553")
    for payload in (stale, invalid, fresh):
        offline.submit_event(payload)
    assert offline.pending_count() == 3

    client = BackendClient(backend.url, "dgk_test", outbox)
    summary = client.flush_outbox()
    assert summary == {"sent": 2, "rejected": 1, "remaining": 0}
    payloads = event_payloads(backend)
    stale_attempts = [payload["trip_id"] for payload in payloads if payload["client_event_id"] == stale["client_event_id"]]
    assert stale_attempts == [99999999, None]
    assert invalid["client_event_id"] in {payload["client_event_id"] for payload in payloads}
    assert fresh["client_event_id"] in backend.known_event_ids
    assert client.stale_trip_ids == {99999999}
    assert len(list((outbox / "failed").glob("*.json"))) == 1


def test_event_failing_on_server_does_not_block_later_events(backend, tmp_path):
    outbox = tmp_path / "outbox"
    client = BackendClient(backend.url, "dgk_test", outbox)
    poison = make_payload("66666666-6666-4666-8666-666666666661")
    backend.status_by_event_id[poison["client_event_id"]] = 500
    client.enqueue_event(poison)
    later = [make_payload(f"6666666{index}-6666-4666-8666-666666666662") for index in range(2, 5)]
    for payload in later:
        client.enqueue_event(payload)
    summary = client.flush_outbox()
    assert summary == {"sent": 3, "rejected": 0, "remaining": 1}
    assert all(payload["client_event_id"] in backend.known_event_ids for payload in later)

    newer = make_payload("66666666-6666-4666-8666-666666666669")
    client.enqueue_event(newer)
    before = len(backend.of_path("/api/device/events"))
    summary = client.flush_outbox()
    assert summary == {"sent": 1, "rejected": 0, "remaining": 1}
    order = [payload["client_event_id"] for payload in event_payloads(backend)[before:]]
    assert order == [newer["client_event_id"], poison["client_event_id"]]

    for _ in range(30):
        client.enqueue_event(make_payload(str(__import__("uuid").uuid4())))
        client.flush_outbox()
        if client.pending_count() == 0:
            break
    assert client.pending_count() == 0
    assert len(list((outbox / "failed").glob("*.json"))) == 1


def test_systemic_server_error_stops_after_few_attempts(backend, tmp_path):
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    for index in range(6):
        client.enqueue_event(make_payload(f"7777777{index}-7777-4777-8777-777777777777"))
    backend.event_status = 503
    summary = client.flush_outbox()
    assert summary == {"sent": 0, "rejected": 0, "remaining": 6}
    assert len(backend.of_path("/api/device/events")) == 3


def test_worker_restarts_trip_when_backend_lost_it(backend, tmp_path):
    clock = {"now": 0.0}
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    worker = BackendWorker(client, clock=lambda: clock["now"])
    worker._try_start_trip()
    assert worker.trip_id == 41
    backend.known_trip_ids.clear()
    worker.submit_event(make_payload("88888888-8888-4888-8888-888888888888"))
    worker.tick()
    assert client.pending_count() == 0
    assert event_payloads(backend)[-1]["trip_id"] is None
    assert len(backend.of_path("/api/device/trips/start")) == 2


def test_heartbeat_and_frame_failures_are_not_queued(tmp_path):
    client = BackendClient("http://127.0.0.1:9", "dgk_test", tmp_path / "outbox", timeout=0.5)
    assert client.send_heartbeat({"state": "normal"}) is False
    assert client.send_frame(b"\xff\xd8") is False
    assert client.pending_count() == 0


def test_worker_heartbeat_frame_event_and_trip(backend, tmp_path):
    clock = {"now": 0.0}
    client = BackendClient(backend.url, "dgk_test", tmp_path / "outbox")
    worker = BackendWorker(client, driver_id=None, clock=lambda: clock["now"])
    worker._thread = None
    config = client.fetch_config()
    worker._apply_config(config)
    worker._last_config = 0.0
    worker._try_start_trip()
    assert worker.trip_id == 41
    assert worker.pop_settings() == {"ear_closed_threshold": 0.19}
    assert worker.pop_settings() is None

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    worker.update_telemetry({"state": "normal", "face_detected": True})
    assert worker.offer_frame(frame)
    worker.submit_event({"client_event_id": "44444444-4444-4444-8444-444444444444", "event_type": "no_face", "level": 1, "confidence": 1.0, "duration_seconds": 5.0, "started_at": "2026-09-14T16:31:10", "metrics": {}, "trip_id": None}, frame)
    worker.tick()
    heartbeat = json.loads(backend.of_path("/api/device/heartbeat")[0]["body"])
    assert heartbeat["trip_id"] == 41
    frame_part = backend.of_path("/api/device/frame")[0]["parts"]["frame"]
    import cv2

    decoded = cv2.imdecode(np.frombuffer(frame_part["content"], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[1] == 480
    event_payload = json.loads(backend.of_path("/api/device/events")[0]["parts"]["payload"]["content"])
    assert event_payload["trip_id"] == 41

    clock["now"] = 0.3
    worker.update_telemetry({"state": "level1", "face_detected": True})
    assert worker.offer_frame(frame) is False
    worker.tick()
    assert len(backend.of_path("/api/device/heartbeat")) == 1
    clock["now"] = 1.1
    worker.tick()
    assert len(backend.of_path("/api/device/heartbeat")) == 2
    clock["now"] = 61.0
    worker.tick()
    assert len(backend.of_path("/api/device/config")) == 2

    worker.stop(end_trip=True)
    assert backend.of_path("/api/device/trips/41/end")
