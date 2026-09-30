from tests.conftest import auth, device_headers

DRIVER_KEYS = {
    "id", "user_id", "email", "full_name", "license_number", "license_class", "phone",
    "date_of_birth", "hire_date", "status", "created_at", "vehicle", "stats",
}
VEHICLE_KEYS = {"id", "plate_number", "name", "vehicle_type", "capacity", "status", "created_at", "current_driver", "device"}
DEVICE_KEYS = {"id", "device_code", "name", "vehicle", "status", "last_seen_at", "model_version", "is_enabled", "created_at"}


def test_driver_list_detail_and_options(client, data):
    headers = auth(data.manager_token)
    body = client.get("/api/drivers", headers=headers).json()
    assert body["total"] == 3
    first = body["items"][0]
    assert set(first) == DRIVER_KEYS
    assert set(first["stats"]) == {"trips_30d", "driving_hours_30d", "events_30d", "level3_30d", "safety_score"}
    assert first["vehicle"] == {"id": data.vehicle1_id, "plate_number": "51B-111.11"}
    assert first["email"] == "taixe01@test.vn"
    assert first["stats"]["trips_30d"] == 1
    assert first["stats"]["events_30d"] == 5
    assert first["stats"]["safety_score"] == 72.5
    third = client.get(f"/api/drivers/{data.driver3_id}", headers=headers).json()
    assert third["stats"]["safety_score"] is None
    assert third["vehicle"] is None
    options = client.get("/api/drivers/options", headers=headers).json()
    assert {"id": data.driver3_id, "full_name": "Võ Thanh Sơn"} in options
    assert client.get("/api/drivers", params={"q": "790100000002"}, headers=headers).json()["total"] == 1
    assert client.get("/api/drivers/99999", headers=headers).status_code == 404


def test_driver_create_update_delete(client, data):
    headers = auth(data.manager_token)
    payload = {
        "full_name": "Bùi Xuân Trường", "license_number": "790100000009", "license_class": "B2",
        "phone": "0967234518", "date_of_birth": "1993-02-28", "hire_date": "2021-04-01", "status": "active",
        "create_account": True, "email": "truong@test.vn", "password": "Taixe@123",
    }
    created = client.post("/api/drivers", json=payload, headers=headers)
    assert created.status_code == 201
    driver = created.json()
    assert driver["email"] == "truong@test.vn"
    assert driver["date_of_birth"] == "1993-02-28"
    login = client.post("/api/auth/login", json={"email": "truong@test.vn", "password": "Taixe@123"}).json()
    assert login["user"]["driver_id"] == driver["id"]

    duplicate = client.post("/api/drivers", json={**payload, "email": "khac@test.vn"}, headers=headers)
    assert duplicate.status_code == 409
    duplicate_email = client.post("/api/drivers", json={**payload, "license_number": "790100000010"}, headers=headers)
    assert duplicate_email.status_code == 409

    updated = client.put(f"/api/drivers/{driver['id']}", json={"status": "suspended", "phone": "0900000001"}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["status"] == "suspended"
    conflict = client.put(f"/api/drivers/{driver['id']}", json={"license_number": "790100000001"}, headers=headers)
    assert conflict.status_code == 409

    assert client.delete(f"/api/drivers/{driver['id']}", headers=headers).status_code == 204
    assert client.get(f"/api/drivers/{driver['id']}", headers=headers).status_code == 404


def test_driver_delete_with_related_data_returns_409(client, data):
    headers = auth(data.manager_token)
    response = client.delete(f"/api/drivers/{data.driver1_id}", headers=headers)
    assert response.status_code == 409
    assert "không thể xóa" in response.json()["detail"]
    assert "Nghỉ việc" in response.json()["detail"]
    assert "Ngừng hoạt động" not in response.json()["detail"]
    assert client.delete(f"/api/drivers/{data.driver3_id}", headers=headers).status_code == 204


def test_driver_stats_lengths(client, data):
    headers = auth(data.manager_token)
    stats = client.get(f"/api/drivers/{data.driver1_id}/stats", params={"days": 30}, headers=headers).json()
    assert stats["driver"] == {"id": data.driver1_id, "full_name": "Trần Văn Bình"}
    assert stats["days"] == 30
    assert len(stats["by_type"]) == 8
    assert len(stats["by_day"]) == 30
    assert len(stats["by_hour"]) == 24
    assert stats["by_level"] == {"1": 3, "2": 1, "3": 1}
    assert stats["trips"] == 1 and stats["driving_hours"] == 4.0 and stats["events"] == 5
    assert stats["safety_score"] == 72.5
    assert sum(item["count"] for item in stats["by_day"]) == 5
    assert stats["by_day"][-1]["date"] > stats["by_day"][0]["date"]
    week = client.get(f"/api/drivers/{data.driver1_id}/stats", params={"days": 7}, headers=headers).json()
    assert len(week["by_day"]) == 7


def test_vehicle_crud_and_conflicts(client, data):
    headers = auth(data.manager_token)
    listing = client.get("/api/vehicles", headers=headers).json()
    assert listing["total"] == 3
    assert set(listing["items"][0]) == VEHICLE_KEYS
    assert listing["items"][0]["device"]["device_code"] == "DG-TEST-001"
    assert listing["items"][0]["device"]["status"] == "offline"
    assert client.get("/api/vehicles", params={"vehicle_type": "truck"}, headers=headers).json()["total"] == 1

    payload = {"plate_number": "43C-456.78", "name": "Isuzu QKR 2,5 tấn", "vehicle_type": "truck", "capacity": "2,5 tấn", "status": "active", "current_driver_id": data.driver3_id}
    created = client.post("/api/vehicles", json=payload, headers=headers)
    assert created.status_code == 201
    vehicle = created.json()
    assert vehicle["current_driver"] == {"id": data.driver3_id, "full_name": "Võ Thanh Sơn"}
    assert vehicle["device"] is None

    duplicate = client.post("/api/vehicles", json={**payload, "current_driver_id": None}, headers=headers)
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "Biển số xe đã tồn tại"

    assigned = client.put(f"/api/vehicles/{vehicle['id']}", json={"current_driver_id": data.driver1_id}, headers=headers)
    assert assigned.status_code == 409
    assert assigned.json()["detail"] == "Tài xế đã được phân công cho xe khác"

    updated = client.put(f"/api/vehicles/{vehicle['id']}", json={"status": "maintenance", "current_driver_id": None}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["status"] == "maintenance"
    assert updated.json()["current_driver"] is None

    options = client.get("/api/vehicles/options", headers=headers).json()
    assert {"id": vehicle["id"], "plate_number": "43C-456.78"} in options

    assert client.delete(f"/api/vehicles/{data.vehicle1_id}", headers=headers).status_code == 409
    assert client.delete(f"/api/vehicles/{vehicle['id']}", headers=headers).status_code == 204
    assert client.delete(f"/api/vehicles/{data.vehicle3_id}", headers=headers).status_code == 204
    assert client.get(f"/api/vehicles/{data.vehicle3_id}", headers=headers).status_code == 404


def test_device_crud_keys_and_conflicts(client, data):
    headers = auth(data.manager_token)
    listing = client.get("/api/devices", headers=headers).json()
    assert listing["total"] == 4
    assert set(listing["items"][0]) == DEVICE_KEYS
    assert "api_key" not in listing["items"][0]

    created = client.post("/api/devices", json={"device_code": "DG-TEST-009", "name": "Camera mới", "vehicle_id": None, "is_enabled": True}, headers=headers)
    assert created.status_code == 201
    device = created.json()
    assert device["api_key"].startswith("dgk_")
    config = client.get("/api/device/config", headers=device_headers(device["api_key"]))
    assert config.status_code == 200
    assert config.json()["vehicle"] is None

    duplicate = client.post("/api/devices", json={"device_code": "DG-TEST-009", "name": "Trùng"}, headers=headers)
    assert duplicate.status_code == 409
    taken = client.put(f"/api/devices/{device['id']}", json={"vehicle_id": data.vehicle1_id}, headers=headers)
    assert taken.status_code == 409

    old_key = device["api_key"]
    regenerated = client.post(f"/api/devices/{device['id']}/regenerate-key", headers=headers)
    assert regenerated.status_code == 200
    new_key = regenerated.json()["api_key"]
    assert new_key != old_key
    assert client.get("/api/device/config", headers=device_headers(old_key)).status_code == 401
    assert client.get("/api/device/config", headers=device_headers(new_key)).status_code == 200

    moved = client.put(f"/api/devices/{data.device4_id}", json={"vehicle_id": None, "is_enabled": True, "name": "Camera bật lại"}, headers=headers)
    assert moved.status_code == 200
    assert moved.json()["vehicle"] is None and moved.json()["is_enabled"] is True
    attach = client.put(f"/api/devices/{device['id']}", json={"vehicle_id": data.vehicle3_id}, headers=headers)
    assert attach.status_code == 200
    assert attach.json()["vehicle"] == {"id": data.vehicle3_id, "plate_number": "51D-333.33"}

    assert client.delete(f"/api/devices/{data.device1_id}", headers=headers).status_code == 409
    assert client.delete(f"/api/devices/{device['id']}", headers=headers).status_code == 204
    assert client.delete(f"/api/devices/{data.device3_id}", headers=headers).status_code == 204
    assert client.delete("/api/devices/99999", headers=headers).status_code == 404
