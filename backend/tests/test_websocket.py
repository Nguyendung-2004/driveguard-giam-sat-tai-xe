import json
import uuid
from datetime import datetime

import pytest
from starlette.websockets import WebSocketDisconnect

from app.services.live_hub import hub
from tests.conftest import DEVICE_KEYS, device_headers
from tests.test_device_protocol import JPEG_BYTES, heartbeat_payload


def receive_type(websocket, message_type, limit=30):
    for _ in range(limit):
        message = websocket.receive_json()
        if message.get("type") == message_type:
            return message
    raise AssertionError(f"Không nhận được thông điệp {message_type}")


def collect_types(websocket, message_types, limit=30):
    wanted = set(message_types)
    found = {}
    for _ in range(limit):
        message = websocket.receive_json()
        message_type = message.get("type")
        if message_type in wanted and message_type not in found:
            found[message_type] = message
        if wanted.issubset(found):
            return found
    raise AssertionError(f"Thiếu thông điệp: {wanted - set(found)}")


def test_websocket_rejects_invalid_token(client, data):
    for token in ("sai", data.driver1_token, data.locked_token):
        with client.websocket_connect(f"/ws/live?token={token}") as websocket:
            with pytest.raises(WebSocketDisconnect) as error:
                websocket.receive_json()
            assert error.value.code == 4401
    with client.websocket_connect("/ws/live") as websocket:
        with pytest.raises(WebSocketDisconnect) as error:
            websocket.receive_json()
        assert error.value.code == 4401


def test_websocket_ping_pong(client, data):
    with client.websocket_connect(f"/ws/live?token={data.admin_token}") as websocket:
        websocket.send_text("ping")
        assert websocket.receive_json() == {"type": "pong"}
        websocket.send_text(json.dumps({"type": "ping"}))
        assert websocket.receive_json() == {"type": "pong"}


def test_websocket_receives_device_messages(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    with client.websocket_connect(f"/ws/live?token={data.manager_token}") as websocket:
        websocket.send_text("ping")
        receive_type(websocket, "pong")

        trip_response = client.post("/api/device/trips/start", headers=headers)
        assert trip_response.status_code == 201
        found = collect_types(websocket, {"device_status", "trip"})
        status_message = found["device_status"]
        assert status_message["data"] == {"device_id": data.device1_id, "vehicle_id": data.vehicle1_id, "status": "online"}
        trip_message = found["trip"]
        assert trip_message["data"]["action"] == "started"
        assert trip_message["data"]["trip"]["id"] == trip_response.json()["id"]

        client.post("/api/device/heartbeat", json=heartbeat_payload(trip_response.json()["id"], "level1"), headers=headers)
        telemetry = receive_type(websocket, "telemetry")
        assert telemetry["data"]["device_id"] == data.device1_id
        assert telemetry["data"]["vehicle_id"] == data.vehicle1_id
        assert telemetry["data"]["telemetry"]["state"] == "level1"

        payload = {
            "client_event_id": str(uuid.uuid4()), "trip_id": trip_response.json()["id"], "event_type": "yawning",
            "level": 2, "confidence": 0.8, "duration_seconds": 2.0,
            "started_at": datetime.now().replace(microsecond=0).isoformat(), "metrics": {"mar": 0.7},
        }
        created = client.post("/api/device/events", data={"payload": json.dumps(payload)}, headers=headers)
        assert created.status_code == 201
        event_message = receive_type(websocket, "event")
        assert event_message["data"]["id"] == created.json()["id"]
        assert event_message["data"]["event_label"] == "Ngáp nhiều lần"

        client.post("/api/device/frame", files={"frame": ("f.jpg", JPEG_BYTES, "image/jpeg")}, headers=headers)
        frame = receive_type(websocket, "frame")
        assert frame["data"]["device_id"] == data.device1_id
        assert frame["data"]["image"].startswith("data:image/jpeg;base64,")

        client.post(f"/api/device/trips/{trip_response.json()['id']}/end", headers=headers)
        ended = receive_type(websocket, "trip")
        assert ended["data"]["action"] == "ended"
        assert ended["data"]["trip"]["event_count"] == 1


def test_broadcast_survives_disconnected_client(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    first_context = client.websocket_connect(f"/ws/live?token={data.admin_token}")
    first = first_context.__enter__()
    first.send_text("ping")
    receive_type(first, "pong")
    first_context.__exit__(None, None, None)

    with client.websocket_connect(f"/ws/live?token={data.manager_token}") as second:
        second.send_text("ping")
        receive_type(second, "pong")
        response = client.post("/api/device/heartbeat", json=heartbeat_payload(), headers=headers)
        assert response.status_code == 200
        message = receive_type(second, "telemetry")
        assert message["data"]["device_id"] == data.device1_id
    assert hub.viewer_count >= 0
