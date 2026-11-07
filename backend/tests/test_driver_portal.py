from tests.conftest import auth


def test_summary_only_contains_own_data(client, data):
    body = client.get("/api/me/summary", headers=auth(data.driver1_token)).json()
    assert body["driver"]["id"] == data.driver1_id
    assert body["driver"]["stats"]["safety_score"] == 72.5
    assert body["days"] == 30
    assert body["trips"] == 1
    assert body["events"] == 5
    assert len(body["by_type"]) == 8
    assert len(body["by_day"]) == 30
    assert len(body["by_hour"]) == 24
    assert len(body["recent_events"]) == 5
    assert all(event["driver"]["id"] == data.driver1_id for event in body["recent_events"])


def test_my_trips_and_events(client, data):
    trips = client.get("/api/me/trips", headers=auth(data.driver2_token)).json()
    assert trips["total"] == 1
    assert trips["items"][0]["id"] == data.trip2_id
    events = client.get("/api/me/events", headers=auth(data.driver2_token)).json()
    assert events["total"] == 2
    assert sorted(event["id"] for event in events["items"]) == sorted(data.driver2_event_ids)
    filtered = client.get("/api/me/events", params={"event_type": "yawning"}, headers=auth(data.driver1_token)).json()
    assert filtered["total"] == 2
    level_filtered = client.get("/api/me/events", params={"level": 3}, headers=auth(data.driver1_token)).json()
    assert level_filtered["total"] == 1


def test_driver_can_only_open_own_trip_and_event(client, data):
    own_trip = client.get(f"/api/trips/{data.trip1_id}", headers=auth(data.driver1_token))
    assert own_trip.status_code == 200
    assert len(own_trip.json()["events"]) == 5
    assert client.get(f"/api/trips/{data.trip2_id}", headers=auth(data.driver1_token)).status_code == 403
    assert client.get(f"/api/events/{data.event_driver1_id}", headers=auth(data.driver1_token)).status_code == 200
    assert client.get(f"/api/events/{data.event_driver2_id}", headers=auth(data.driver1_token)).status_code == 403
    assert client.get("/api/trips", headers=auth(data.driver1_token)).status_code == 403


def test_unlinked_driver_account_returns_404(client, data):
    for path in ("/api/me/summary", "/api/me/trips", "/api/me/events"):
        response = client.get(path, headers=auth(data.orphan_token))
        assert response.status_code == 404
        assert response.json() == {"detail": "Tài khoản chưa được liên kết hồ sơ tài xế"}
