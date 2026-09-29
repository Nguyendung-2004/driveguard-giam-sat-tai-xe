import pytest

from tests.conftest import auth


def test_health_and_meta(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    meta = client.get("/api/meta").json()
    assert meta["event_types"]["drowsiness"] == "Buồn ngủ"
    assert meta["levels"] == {"1": "Nhắc nhở", "2": "Cảnh báo", "3": "Nguy hiểm"}
    assert set(meta["event_statuses"]) == {"new", "acknowledged", "resolved", "false_alarm"}
    assert meta["roles"]["manager"] == "Quản lý đội xe"
    assert "calibrating" in meta["telemetry_states"]


def test_login_success_returns_token_and_user(client, data):
    response = client.post("/api/auth/login", json={"email": "ADMIN@test.vn", "password": "Admin@123"})
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["user"]["role"] == "admin"
    assert body["user"]["driver_id"] is None
    assert set(body["user"]) == {"id", "full_name", "email", "phone", "role", "is_active", "driver_id", "created_at"}

    driver_login = client.post("/api/auth/login", json={"email": "taixe01@test.vn", "password": "Taixe@123"}).json()
    assert driver_login["user"]["driver_id"] == data.driver1_id

    me = client.get("/api/auth/me", headers=auth(body["access_token"]))
    assert me.status_code == 200
    assert me.json()["email"] == "admin@test.vn"


def test_login_wrong_password(client, data):
    response = client.post("/api/auth/login", json={"email": "admin@test.vn", "password": "sai-mat-khau"})
    assert response.status_code == 401
    assert response.json() == {"detail": "Email hoặc mật khẩu không đúng"}
    unknown = client.post("/api/auth/login", json={"email": "khongco@test.vn", "password": "Admin@123"})
    assert unknown.status_code == 401


def test_login_locked_account(client, data):
    response = client.post("/api/auth/login", json={"email": "khoa@test.vn", "password": "Quanly@123"})
    assert response.status_code == 403
    assert response.json() == {"detail": "Tài khoản đã bị khóa"}


def test_missing_invalid_and_locked_token_return_401(client, data):
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers=auth("khong-hop-le")).status_code == 401
    locked = client.get("/api/auth/me", headers=auth(data.locked_token))
    assert locked.status_code == 401
    assert locked.json()["detail"] == "Tài khoản đã bị khóa"


def test_change_password_flow(client, data):
    headers = auth(data.manager_token)
    wrong = client.post("/api/auth/change-password", json={"current_password": "sai", "new_password": "MoiMoi@1"}, headers=headers)
    assert wrong.status_code == 400
    short = client.post("/api/auth/change-password", json={"current_password": "Quanly@123", "new_password": "123"}, headers=headers)
    assert short.status_code == 400
    ok = client.post("/api/auth/change-password", json={"current_password": "Quanly@123", "new_password": "MoiMoi@1"}, headers=headers)
    assert ok.status_code == 200
    assert ok.json() == {"message": "Đổi mật khẩu thành công"}
    assert client.post("/api/auth/login", json={"email": "quanly@test.vn", "password": "MoiMoi@1"}).status_code == 200
    assert client.post("/api/auth/login", json={"email": "quanly@test.vn", "password": "Quanly@123"}).status_code == 401


ADMIN_ONLY = ["/api/users", "/api/settings"]
MANAGER_ENDPOINTS = [
    "/api/drivers",
    "/api/drivers/options",
    "/api/vehicles",
    "/api/vehicles/options",
    "/api/devices",
    "/api/trips",
    "/api/events",
    "/api/stats/overview",
    "/api/stats/behavior",
    "/api/stats/drivers",
    "/api/live/fleet",
]
DRIVER_ENDPOINTS = ["/api/me/summary", "/api/me/trips", "/api/me/events"]


@pytest.mark.parametrize("path", ADMIN_ONLY)
def test_admin_only_permissions(client, data, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers=auth(data.admin_token)).status_code == 200
    manager = client.get(path, headers=auth(data.manager_token))
    assert manager.status_code == 403
    assert manager.json()["detail"] == "Bạn không có quyền thực hiện thao tác này"
    assert client.get(path, headers=auth(data.driver1_token)).status_code == 403


@pytest.mark.parametrize("path", MANAGER_ENDPOINTS)
def test_manager_permissions(client, data, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers=auth(data.admin_token)).status_code == 200
    assert client.get(path, headers=auth(data.manager_token)).status_code == 200
    assert client.get(path, headers=auth(data.driver1_token)).status_code == 403


@pytest.mark.parametrize("path", DRIVER_ENDPOINTS)
def test_driver_portal_permissions(client, data, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers=auth(data.driver1_token)).status_code == 200
    assert client.get(path, headers=auth(data.admin_token)).status_code == 403
    assert client.get(path, headers=auth(data.manager_token)).status_code == 403


def test_manager_cannot_write_admin_resources(client, data):
    headers = auth(data.manager_token)
    assert client.put("/api/settings", json={"values": {}}, headers=headers).status_code == 403
    assert client.post("/api/settings/reset", headers=headers).status_code == 403
    assert client.post(
        "/api/users",
        json={"full_name": "A", "email": "a@test.vn", "password": "123456", "role": "manager"},
        headers=headers,
    ).status_code == 403
    driver_headers = auth(data.driver1_token)
    assert client.post("/api/vehicles", json={"plate_number": "51B-999.99", "name": "X", "vehicle_type": "bus"}, headers=driver_headers).status_code == 403
    assert client.patch(f"/api/events/{data.event_driver1_id}/review", json={"status": "resolved"}, headers=driver_headers).status_code == 403
