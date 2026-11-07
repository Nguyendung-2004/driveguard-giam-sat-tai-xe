from app.services.safety_score import compute_penalty, compute_safety_score
from dgcore.constants import DEFAULT_SETTINGS
from tests.conftest import auth


def test_safety_score_formula():
    assert compute_penalty({1: 2, 2: 1, 3: 1}) == 11
    assert compute_safety_score({1: 2, 2: 1, 3: 1}, 4.0, 1) == 72.5
    assert compute_safety_score({1: 1}, 0.2, 1) == 90.0
    assert compute_safety_score({3: 100}, 2.0, 3) == 0.0
    assert compute_safety_score({}, 5.0, 2) == 100.0
    assert compute_safety_score({1: 3}, 10.0, 0) is None
    assert compute_safety_score({1: 1}, 3.0, 1) == 96.7


def test_stats_overview_shape(client, data):
    body = client.get("/api/stats/overview", headers=auth(data.manager_token)).json()
    assert body["vehicles_total"] == 3
    assert body["vehicles_online"] == 0
    assert body["drivers_total"] == 3
    assert body["devices_total"] == 4
    assert body["trips_ongoing"] == 0
    assert body["events_today"] == 0
    assert body["events_level3_today"] == 0
    assert body["events_new"] == 4
    assert len(body["events_by_day"]) == 14
    assert set(body["events_by_day"][0]) == {"date", "count", "level1", "level2", "level3"}
    assert sum(item["count"] for item in body["events_by_day"]) == 7
    assert len(body["events_by_type_7d"]) == 8
    assert set(body["events_by_type_7d"][0]) == {"event_type", "label", "count"}
    assert len(body["top_risk_drivers"]) <= 5
    assert [item["driver"]["id"] for item in body["top_risk_drivers"]] == [data.driver1_id, data.driver2_id]
    assert body["top_risk_drivers"][0] == {"driver": {"id": data.driver1_id, "full_name": "Trần Văn Bình"}, "events": 5, "safety_score": 72.5}
    assert body["top_risk_drivers"][1]["safety_score"] == 94.0
    assert len(body["recent_events"]) == 7
    assert len(body["vehicle_tapes"]) == 3
    tape = body["vehicle_tapes"][0]
    assert set(tape) == {"vehicle", "driver", "events"}
    assert body["vehicle_tapes"][2]["driver"] is None
    for item in body["vehicle_tapes"]:
        for event in item["events"]:
            assert set(event) == {"id", "event_type", "level", "started_at"}


def test_stats_behavior_shape(client, data):
    body = client.get("/api/stats/behavior", params={"days": 30}, headers=auth(data.manager_token)).json()
    assert body["days"] == 30
    assert len(body["by_type"]) == 8
    assert len(body["by_hour"]) == 24
    assert set(body["by_hour"][0]) == {"hour", "count", "level1", "level2", "level3"}
    assert len(body["by_weekday"]) == 7
    assert body["by_weekday"][0]["label"] == "Thứ Hai"
    assert body["by_weekday"][6]["label"] == "Chủ Nhật"
    assert body["by_level"] == {"1": 3, "2": 3, "3": 1}
    assert body["status_breakdown"] == {"new": 4, "acknowledged": 1, "resolved": 1, "false_alarm": 1}
    assert sum(item["count"] for item in body["by_hour"]) == 7


def test_stats_drivers_sorted(client, data):
    body = client.get("/api/stats/drivers", headers=auth(data.manager_token)).json()
    assert len(body) == 3
    assert set(body[0]) == {"driver", "trips", "driving_hours", "events", "level3", "safety_score", "top_event_type", "top_event_label"}
    assert [item["safety_score"] for item in body] == [72.5, 94.0, None]
    assert body[0]["level3"] == 1
    assert body[0]["top_event_type"] == "yawning"
    assert body[0]["top_event_label"] == "Ngáp nhiều lần"
    assert body[2]["top_event_type"] is None


def test_settings_get_update_reset(client, data):
    headers = auth(data.admin_token)
    items = client.get("/api/settings", headers=headers).json()
    assert [item["key"] for item in items] == list(DEFAULT_SETTINGS.keys())
    assert set(items[0]) == {"key", "value", "description", "default_value", "updated_at"}

    updated = client.put("/api/settings", json={"values": {"ear_closed_threshold": 0.2, "event_cooldown_seconds": 15}}, headers=headers)
    assert updated.status_code == 200
    values = {item["key"]: item for item in updated.json()}
    assert values["ear_closed_threshold"]["value"] == 0.2
    assert values["ear_closed_threshold"]["default_value"] == 0.21
    assert values["event_cooldown_seconds"]["value"] == 15.0

    unknown = client.put("/api/settings", json={"values": {"khoa_la": 1}}, headers=headers)
    assert unknown.status_code == 400
    assert "khoa_la" in unknown.json()["detail"]
    negative = client.put("/api/settings", json={"values": {"ear_closed_threshold": -1}}, headers=headers)
    assert negative.status_code == 400

    reset = client.post("/api/settings/reset", headers=headers)
    assert reset.status_code == 200
    assert {item["key"]: item["value"] for item in reset.json()}["ear_closed_threshold"] == 0.21
