from tests.conftest import auth

EVENT_KEYS = {
    "id", "event_type", "event_label", "level", "level_label", "confidence", "duration_seconds", "started_at",
    "snapshot_url", "metrics", "status", "status_label", "note", "reviewed_by", "reviewed_at", "trip_id",
    "driver", "vehicle", "device_id", "created_at",
}
TRIP_KEYS = {"id", "driver", "vehicle", "device_id", "started_at", "ended_at", "status", "duration_minutes", "event_count", "max_level"}


def test_event_list_filters_and_shape(client, data):
    headers = auth(data.manager_token)
    body = client.get("/api/events", headers=headers).json()
    assert body["total"] == 7
    first = body["items"][0]
    assert set(first) == EVENT_KEYS
    assert first["started_at"] >= body["items"][-1]["started_at"]
    assert "." not in first["started_at"] and "+" not in first["started_at"]

    level3 = client.get("/api/events", params={"level": 3}, headers=headers).json()
    assert level3["total"] == 1
    assert level3["items"][0]["event_label"] == "Buồn ngủ"
    assert level3["items"][0]["level_label"] == "Nguy hiểm"
    assert level3["items"][0]["status_label"] == "Mới"
    assert level3["items"][0]["snapshot_url"] is None

    assert client.get("/api/events", params={"event_type": "phone_usage"}, headers=headers).json()["total"] == 2
    assert client.get("/api/events", params={"status": "false_alarm"}, headers=headers).json()["total"] == 1
    assert client.get("/api/events", params={"driver_id": data.driver2_id}, headers=headers).json()["total"] == 2
    assert client.get("/api/events", params={"vehicle_id": data.vehicle1_id}, headers=headers).json()["total"] == 5
    assert client.get("/api/events", params={"trip_id": data.trip2_id}, headers=headers).json()["total"] == 2

    day = data.yesterday.isoformat()
    assert client.get("/api/events", params={"date_from": day, "date_to": day}, headers=headers).json()["total"] == 5
    older = data.two_days_ago.isoformat()
    assert client.get("/api/events", params={"date_to": older}, headers=headers).json()["total"] == 2
    paged = client.get("/api/events", params={"page": 2, "size": 5}, headers=headers).json()
    assert len(paged["items"]) == 2 and paged["size"] == 5


def test_event_detail_and_review(client, data):
    headers = auth(data.manager_token)
    detail = client.get(f"/api/events/{data.event_driver1_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["driver"] == {"id": data.driver1_id, "full_name": "Trần Văn Bình"}
    assert detail.json()["vehicle"] == {"id": data.vehicle1_id, "plate_number": "51B-111.11"}

    review = client.patch(
        f"/api/events/{data.event_driver1_id}/review",
        json={"status": "resolved", "note": "Đã gọi nhắc nhở tài xế dừng nghỉ"},
        headers=headers,
    )
    assert review.status_code == 200
    reviewed = review.json()
    assert reviewed["status"] == "resolved"
    assert reviewed["status_label"] == "Đã xử lý"
    assert reviewed["note"] == "Đã gọi nhắc nhở tài xế dừng nghỉ"
    assert reviewed["reviewed_by"] == {"id": data.manager_id, "full_name": "Phạm Thị Thu Hà"}
    assert reviewed["reviewed_at"] is not None

    invalid = client.patch(f"/api/events/{data.event_driver1_id}/review", json={"status": "khong-ton-tai"}, headers=headers)
    assert invalid.status_code == 422
    assert client.get("/api/events/99999", headers=headers).status_code == 404
    assert client.patch("/api/events/99999/review", json={"status": "resolved"}, headers=headers).status_code == 404


def test_trip_list_and_detail(client, data):
    headers = auth(data.manager_token)
    body = client.get("/api/trips", headers=headers).json()
    assert body["total"] == 2
    assert set(body["items"][0]) == TRIP_KEYS
    assert body["items"][0]["id"] == data.trip1_id
    first = body["items"][0]
    assert first["duration_minutes"] == 240
    assert first["event_count"] == 5
    assert first["max_level"] == 3
    assert first["status"] == "completed"
    assert client.get("/api/trips", params={"driver_id": data.driver2_id}, headers=headers).json()["total"] == 1
    assert client.get("/api/trips", params={"status": "ongoing"}, headers=headers).json()["total"] == 0
    day = data.yesterday.isoformat()
    assert client.get("/api/trips", params={"date_from": day, "date_to": day}, headers=headers).json()["total"] == 1

    detail = client.get(f"/api/trips/{data.trip1_id}", headers=headers).json()
    assert [event["id"] for event in detail["events"]] == data.trip1_event_ids
    times = [event["started_at"] for event in detail["events"]]
    assert times == sorted(times)
    assert client.get("/api/trips/99999", headers=headers).status_code == 404
