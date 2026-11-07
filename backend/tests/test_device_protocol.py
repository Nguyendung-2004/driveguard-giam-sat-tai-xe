import json
import uuid
from datetime import datetime, timedelta

from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.models import Device, Trip
from app.services.live_hub import LiveHub, hub
from dgcore.constants import DEFAULT_SETTINGS
from tests.conftest import DEVICE_KEYS, auth, device_headers

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00\x10JFIF\x00" + b"\x11" * 200 + b"\xff\xd9"


def heartbeat_payload(trip_id=None, state="normal"):
    return {
        "trip_id": trip_id, "state": state, "active_alerts": [],
        "face_detected": True, "ear": 0.28, "mar": 0.06, "perclos": 0.03, "yaw": 3.2, "pitch": -1.5,
        "fps": 25.1, "latency_ms": 36.0, "model_version": "1.2.0", "captured_at": "2026-09-14T16:30:01",
    }


def event_payload(**overrides):
    payload = {
        "client_event_id": str(uuid.uuid4()),
        "trip_id": None, "event_type": "drowsiness", "level": 3, "confidence": 0.91,
        "duration_seconds": 3.2, "started_at": datetime.now().replace(microsecond=0).isoformat(),
        "metrics": {"ear": 0.11, "perclos": 0.38, "eye_closed_prob": 0.94},
    }
    payload.update(overrides)
    return payload


def test_device_key_validation(client, data):
    assert client.get("/api/device/config").status_code == 401
    wrong = client.get("/api/device/config", headers=device_headers("dgk_sai"))
    assert wrong.status_code == 401
    assert wrong.json() == {"detail": "Khóa thiết bị không hợp lệ"}
    disabled = client.get("/api/device/config", headers=device_headers(DEVICE_KEYS["device4"]))
    assert disabled.status_code == 401


def test_device_config_and_last_seen(client, data):
    response = client.get("/api/device/config", headers=device_headers(DEVICE_KEYS["device1"]))
    assert response.status_code == 200
    body = response.json()
    assert body["device"] == {"id": data.device1_id, "device_code": "DG-TEST-001", "name": "Camera cabin xe 51B-111.11"}
    assert body["vehicle"] == {"id": data.vehicle1_id, "plate_number": "51B-111.11"}
    assert body["driver"] == {"id": data.driver1_id, "full_name": "Trần Văn Bình"}
    assert list(body["settings"].keys()) == list(DEFAULT_SETTINGS.keys())
    assert "." not in body["server_time"]
    with SessionLocal() as db:
        device = db.get(Device, data.device1_id)
        assert device.last_seen_at is not None
        assert (datetime.now() - device.last_seen_at).total_seconds() < 10
    devices = client.get("/api/devices", headers=auth(data.manager_token)).json()["items"]
    assert next(item for item in devices if item["id"] == data.device1_id)["status"] == "online"

    client.put("/api/settings", json={"values": {"ear_closed_threshold": 0.19}}, headers=auth(data.admin_token))
    synced = client.get("/api/device/config", headers=device_headers(DEVICE_KEYS["device1"])).json()
    assert synced["settings"]["ear_closed_threshold"] == 0.19


def test_trip_start_validation(client, data):
    no_vehicle = client.post("/api/device/trips/start", headers=device_headers(DEVICE_KEYS["device3"]))
    assert no_vehicle.status_code == 400
    assert no_vehicle.json()["detail"] == "Thiết bị chưa được gắn với phương tiện"
    client.put(f"/api/vehicles/{data.vehicle2_id}", json={"current_driver_id": None}, headers=auth(data.manager_token))
    no_driver = client.post("/api/device/trips/start", json={}, headers=device_headers(DEVICE_KEYS["device2"]))
    assert no_driver.status_code == 400
    assert no_driver.json()["detail"] == "Chưa phân công tài xế cho phương tiện"
    explicit = client.post("/api/device/trips/start", json={"driver_id": data.driver3_id}, headers=device_headers(DEVICE_KEYS["device2"]))
    assert explicit.status_code == 201
    assert explicit.json()["driver"]["id"] == data.driver3_id


def test_trip_start_ends_previous_ongoing_and_end(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    first = client.post("/api/device/trips/start", headers=headers)
    assert first.status_code == 201
    first_trip = first.json()
    assert first_trip["status"] == "ongoing"
    assert first_trip["ended_at"] is None
    assert first_trip["driver"]["id"] == data.driver1_id
    assert first_trip["device_id"] == data.device1_id
    assert first_trip["event_count"] == 0 and first_trip["max_level"] == 0

    second = client.post("/api/device/trips/start", json={}, headers=headers)
    assert second.status_code == 201
    second_trip = second.json()
    with SessionLocal() as db:
        old = db.get(Trip, first_trip["id"])
        assert old.status == "completed"
        assert old.ended_at is not None
        ongoing = db.scalars(select(Trip).where(Trip.device_id == data.device1_id, Trip.status == "ongoing")).all()
        assert [trip.id for trip in ongoing] == [second_trip["id"]]

    overview = client.get("/api/stats/overview", headers=auth(data.manager_token)).json()
    assert overview["trips_ongoing"] == 1

    other_device = client.post(f"/api/device/trips/{second_trip['id']}/end", headers=device_headers(DEVICE_KEYS["device2"]))
    assert other_device.status_code == 404
    ended = client.post(f"/api/device/trips/{second_trip['id']}/end", headers=headers)
    assert ended.status_code == 200
    assert ended.json()["status"] == "completed"
    again = client.post(f"/api/device/trips/{second_trip['id']}/end", headers=headers)
    assert again.status_code == 200
    assert again.json()["ended_at"] == ended.json()["ended_at"]


def test_heartbeat_updates_live_fleet(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    trip = client.post("/api/device/trips/start", headers=headers).json()
    response = client.post("/api/device/heartbeat", json=heartbeat_payload(trip["id"], "level2"), headers=headers)
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "server_time" in response.json()

    fleet = client.get("/api/live/fleet", headers=auth(data.manager_token)).json()
    assert len(fleet) == 3
    item = next(entry for entry in fleet if entry["vehicle"]["id"] == data.vehicle1_id)
    assert set(item) == {"vehicle", "driver", "device", "trip", "telemetry", "last_event", "events_today"}
    assert item["vehicle"] == {"id": data.vehicle1_id, "plate_number": "51B-111.11", "name": "Thaco Mobihome 34 giường"}
    assert item["device"]["status"] == "online"
    assert item["trip"]["id"] == trip["id"]
    telemetry = item["telemetry"]
    assert set(telemetry) == {
        "state", "active_alerts", "face_detected", "ear", "mar", "perclos", "yaw", "pitch",
        "fps", "latency_ms", "model_version", "trip_id", "updated_at",
    }
    assert telemetry["state"] == "level2"
    assert telemetry["trip_id"] == trip["id"]
    assert telemetry["model_version"] == "1.2.0"
    assert item["last_event"]["id"] == data.event_driver1_id or item["last_event"]["vehicle"]["id"] == data.vehicle1_id

    other = next(entry for entry in fleet if entry["vehicle"]["id"] == data.vehicle2_id)
    assert other["telemetry"] is None
    assert other["device"]["status"] == "offline"

    no_face = {**heartbeat_payload(trip["id"], "no_face"), "face_detected": None, "ear": None, "mar": None, "yaw": None, "pitch": None}
    assert client.post("/api/device/heartbeat", json=no_face, headers=headers).status_code == 200
    assert hub.get_telemetry(data.device1_id)["face_detected"] is False
    invalid_state = client.post("/api/device/heartbeat", json=heartbeat_payload(None, "ngu"), headers=headers)
    assert invalid_state.status_code == 422

    with SessionLocal() as db:
        assert db.get(Device, data.device1_id).model_version == "1.2.0"


def test_offline_device_hides_telemetry_and_status_change(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    client.post("/api/device/heartbeat", json=heartbeat_payload(), headers=headers)
    assert hub.get_telemetry(data.device1_id) is not None
    local_hub = LiveHub()
    assert local_hub.collect_status_changes() == []
    assert local_hub.device_statuses[data.device1_id] == "online"
    local_hub.set_telemetry(data.device1_id, {"state": "normal"})
    with SessionLocal() as db:
        device = db.get(Device, data.device1_id)
        device.last_seen_at = datetime.now().replace(microsecond=0) - timedelta(seconds=90)
        db.commit()
    changes = local_hub.collect_status_changes()
    assert {"device_id": data.device1_id, "vehicle_id": data.vehicle1_id, "status": "offline"} in changes
    assert local_hub.get_telemetry(data.device1_id) is None
    assert local_hub.collect_status_changes() == []
    fleet = client.get("/api/live/fleet", headers=auth(data.manager_token)).json()
    item = next(entry for entry in fleet if entry["vehicle"]["id"] == data.vehicle1_id)
    assert item["device"]["status"] == "offline"
    assert item["telemetry"] is None


def test_event_upload_with_snapshot_and_idempotency(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    trip = client.post("/api/device/trips/start", headers=headers).json()
    payload = event_payload(trip_id=trip["id"], confidence=1.7)
    response = client.post(
        "/api/device/events",
        data={"payload": json.dumps(payload)},
        files={"snapshot": ("snapshot.jpg", JPEG_BYTES, "image/jpeg")},
        headers=headers,
    )
    assert response.status_code == 201
    event = response.json()
    assert event["confidence"] == 1.0
    assert event["trip_id"] == trip["id"]
    assert event["driver"]["id"] == data.driver1_id
    assert event["vehicle"]["id"] == data.vehicle1_id
    assert event["device_id"] == data.device1_id
    assert event["status"] == "new"
    assert event["metrics"] == payload["metrics"]
    assert event["started_at"] == payload["started_at"]
    now = datetime.now()
    assert event["snapshot_url"].startswith(f"/uploads/snapshots/{now:%Y}/{now:%m}/")
    assert event["snapshot_url"].endswith(".jpg")
    stored = settings.upload_dir / event["snapshot_url"].removeprefix("/uploads/")
    assert stored.read_bytes() == JPEG_BYTES
    served = client.get(event["snapshot_url"])
    assert served.status_code == 200
    assert served.content == JPEG_BYTES

    duplicate = client.post("/api/device/events", data={"payload": json.dumps(payload)}, headers=headers)
    assert duplicate.status_code == 200
    assert duplicate.json()["id"] == event["id"]
    listing = client.get("/api/events", params={"trip_id": trip["id"]}, headers=auth(data.manager_token)).json()
    assert listing["total"] == 1

    trip_detail = client.post(f"/api/device/trips/{trip['id']}/end", headers=headers).json()
    assert trip_detail["event_count"] == 1
    assert trip_detail["max_level"] == 3


def test_event_upload_without_trip_uses_vehicle_assignment(client, data):
    headers = device_headers(DEVICE_KEYS["device2"])
    payload = event_payload(event_type="phone_usage", level=2, confidence=-0.3, client_event_id=None)
    response = client.post("/api/device/events", data={"payload": json.dumps(payload)}, headers=headers)
    assert response.status_code == 201
    body = response.json()
    assert body["trip_id"] is None
    assert body["driver"]["id"] == data.driver2_id
    assert body["vehicle"]["id"] == data.vehicle2_id
    assert body["confidence"] == 0.0
    assert body["snapshot_url"] is None


def test_event_upload_validation(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    bad_type = client.post("/api/device/events", data={"payload": json.dumps(event_payload(event_type="ngu_gat"))}, headers=headers)
    assert bad_type.status_code == 422
    bad_level = client.post("/api/device/events", data={"payload": json.dumps(event_payload(level=4))}, headers=headers)
    assert bad_level.status_code == 422
    bad_json = client.post("/api/device/events", data={"payload": "{khong-phai-json"}, headers=headers)
    assert bad_json.status_code == 422
    missing = client.post("/api/device/events", headers=headers)
    assert missing.status_code == 422
    foreign_trip = client.post("/api/device/events", data={"payload": json.dumps(event_payload(trip_id=data.trip2_id))}, headers=headers)
    assert foreign_trip.status_code == 404
    not_jpeg = client.post(
        "/api/device/events",
        data={"payload": json.dumps(event_payload())},
        files={"snapshot": ("a.jpg", b"PNG-data", "image/jpeg")},
        headers=headers,
    )
    assert not_jpeg.status_code == 400
    too_big = client.post(
        "/api/device/events",
        data={"payload": json.dumps(event_payload())},
        files={"snapshot": ("a.jpg", b"\xff\xd8" + b"0" * (2 * 1024 * 1024), "image/jpeg")},
        headers=headers,
    )
    assert too_big.status_code == 400


def test_frame_endpoint(client, data):
    headers = device_headers(DEVICE_KEYS["device1"])
    ok = client.post("/api/device/frame", files={"frame": ("f.jpg", JPEG_BYTES, "image/jpeg")}, headers=headers)
    assert ok.status_code == 200
    assert ok.json() == {"ok": True}
    too_big = client.post("/api/device/frame", files={"frame": ("f.jpg", b"\xff\xd8" + b"0" * (300 * 1024), "image/jpeg")}, headers=headers)
    assert too_big.status_code == 400
    assert client.post("/api/device/frame", files={"frame": ("f.jpg", JPEG_BYTES, "image/jpeg")}).status_code == 401
