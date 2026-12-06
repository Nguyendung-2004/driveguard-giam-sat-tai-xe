import json
from pathlib import Path

import pytest
from starlette.websockets import WebSocketDisconnect

from tests.conftest import auth

FIXTURES = Path(__file__).resolve().parents[2] / "frontend" / "tests" / "fixtures"
PHONE_IMAGE = FIXTURES / "analysis-phone.jpg"
CLIP = FIXTURES / "analysis-clip.mp4"


def test_image_requires_manager(client, data):
    payload = {"file": ("anh.jpg", PHONE_IMAGE.read_bytes(), "image/jpeg")}
    assert client.post("/api/analysis/image", files=payload).status_code == 401
    response = client.post("/api/analysis/image", files=payload, headers=auth(data.driver1_token))
    assert response.status_code == 403


def test_image_rejects_invalid_file(client, data):
    response = client.post("/api/analysis/image", files={"file": ("x.jpg", b"khong phai anh", "image/jpeg")}, headers=auth(data.manager_token))
    assert response.status_code == 400
    assert response.json()["detail"].startswith("Không đọc được ảnh")


def test_image_detects_phone(client, data):
    response = client.post("/api/analysis/image", files={"file": ("anh.jpg", PHONE_IMAGE.read_bytes(), "image/jpeg")}, headers=auth(data.manager_token))
    assert response.status_code == 200
    body = response.json()
    findings = {item["event_type"]: item for item in body["findings"]}
    assert body["face_detected"] is True
    assert body["verdict"] == "danger"
    assert findings["phone_usage"]["active"] is True
    assert findings["phone_usage"]["value"] >= findings["phone_usage"]["threshold"]
    assert any(item["class_name"] == "phone" for item in body["detections"])
    assert body["image"].startswith("data:image/jpeg;base64,")
    assert {model["name"] for model in body["models"]} >= {"dms_objects", "eye_state", "yawn"}


def test_video_upload_rejects_unknown_format(client, data):
    response = client.post("/api/analysis/video", files={"file": ("a.txt", b"abc", "text/plain")}, headers=auth(data.manager_token))
    assert response.status_code == 400


def test_video_stream_reports_drowsiness(client, data):
    upload = client.post("/api/analysis/video", files={"file": ("clip.mp4", CLIP.read_bytes(), "video/mp4")}, headers=auth(data.manager_token))
    assert upload.status_code == 201
    info = upload.json()
    assert info["fps"] > 0 and info["frames"] > 0
    with client.websocket_connect(f"/ws/analysis?token={data.manager_token}") as websocket:
        websocket.send_text(json.dumps({"mode": "video", "video_id": info["video_id"], "speed": 0}))
        assert websocket.receive_json()["type"] == "ready"
        assert websocket.receive_json()["type"] == "started"
        frames = 0
        while True:
            message = websocket.receive_json()
            if message["type"] == "done":
                break
            assert message["type"] == "frame"
            frames += 1
    summary = message["summary"]
    assert frames > 0
    assert summary["frames"] == info["frames"]
    assert any(event["event_type"] == "drowsiness" for event in summary["events"])
    with client.websocket_connect(f"/ws/analysis?token={data.manager_token}") as websocket:
        websocket.send_text(json.dumps({"mode": "video", "video_id": info["video_id"]}))
        assert websocket.receive_json()["type"] == "error"


def test_camera_stream_processes_frames(client, data):
    with client.websocket_connect(f"/ws/analysis?token={data.manager_token}") as websocket:
        websocket.send_text(json.dumps({"mode": "camera"}))
        assert websocket.receive_json()["type"] == "ready"
        for _ in range(3):
            websocket.send_bytes(PHONE_IMAGE.read_bytes())
            message = websocket.receive_json()
            assert message["type"] == "frame"
            assert message["image"].startswith("data:image/jpeg;base64,")
            assert message["telemetry"]["face_detected"] is True
        websocket.send_bytes(b"hong")
        assert websocket.receive_json()["type"] == "error"
        websocket.send_text("stop")
        done = websocket.receive_json()
        assert done["type"] == "done"
        assert done["summary"]["frames"] == 3


def test_analysis_socket_rejects_driver(client, data):
    with client.websocket_connect(f"/ws/analysis?token={data.driver1_token}") as websocket:
        with pytest.raises(WebSocketDisconnect) as error:
            websocket.receive_json()
        assert error.value.code == 4401
