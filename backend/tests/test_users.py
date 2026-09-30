from tests.conftest import auth


def test_list_users_with_filters(client, data):
    headers = auth(data.admin_token)
    body = client.get("/api/users", headers=headers).json()
    assert body["total"] == 6
    assert body["page"] == 1 and body["size"] == 20
    drivers = client.get("/api/users", params={"role": "driver"}, headers=headers).json()
    assert drivers["total"] == 3
    locked = client.get("/api/users", params={"is_active": "false"}, headers=headers).json()
    assert [item["email"] for item in locked["items"]] == ["khoa@test.vn"]
    search = client.get("/api/users", params={"q": "Bình"}, headers=headers).json()
    assert search["total"] == 1
    assert search["items"][0]["driver_id"] == data.driver1_id
    paged = client.get("/api/users", params={"page": 2, "size": 4}, headers=headers).json()
    assert len(paged["items"]) == 2


def test_create_manager_and_duplicate_email(client, data):
    headers = auth(data.admin_token)
    payload = {"full_name": "Đỗ Thị Mai", "email": "mai@test.vn", "password": "Matkhau1", "phone": "0909111222", "role": "manager"}
    created = client.post("/api/users", json=payload, headers=headers)
    assert created.status_code == 201
    assert created.json()["role"] == "manager"
    duplicate = client.post("/api/users", json=payload, headers=headers)
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "Email đã được sử dụng"
    login = client.post("/api/auth/login", json={"email": "mai@test.vn", "password": "Matkhau1"})
    assert login.status_code == 200


def test_create_driver_user_requires_unlinked_profile(client, data):
    headers = auth(data.admin_token)
    base = {"full_name": "Võ Thanh Sơn", "email": "son@test.vn", "password": "Matkhau1", "role": "driver"}
    assert client.post("/api/users", json=base, headers=headers).status_code == 400
    linked = client.post("/api/users", json={**base, "driver_id": data.driver1_id}, headers=headers)
    assert linked.status_code == 409
    ok = client.post("/api/users", json={**base, "driver_id": data.driver3_id}, headers=headers)
    assert ok.status_code == 201
    assert ok.json()["driver_id"] == data.driver3_id
    driver = client.get(f"/api/drivers/{data.driver3_id}", headers=headers).json()
    assert driver["email"] == "son@test.vn"


def test_update_user_and_self_protection(client, data):
    headers = auth(data.admin_token)
    updated = client.put(f"/api/users/{data.manager_id}", json={"full_name": "Phạm Thu Hà", "phone": "0911222333", "role": "admin"}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["role"] == "admin"
    assert updated.json()["full_name"] == "Phạm Thu Hà"
    self_demote = client.put(f"/api/users/{data.admin_id}", json={"role": "manager"}, headers=headers)
    assert self_demote.status_code == 400
    self_lock = client.patch(f"/api/users/{data.admin_id}/status", json={"is_active": False}, headers=headers)
    assert self_lock.status_code == 400
    assert client.put("/api/users/99999", json={"full_name": "X"}, headers=headers).status_code == 404


def test_null_or_blank_optional_phone_is_accepted(client, data):
    headers = auth(data.admin_token)
    cleared = client.put(f"/api/users/{data.manager_id}", json={"full_name": "Phạm Thị Thu Hà", "phone": None, "role": "manager"}, headers=headers)
    assert cleared.status_code == 200
    assert cleared.json()["phone"] is None
    blank = client.put(f"/api/users/{data.manager_id}", json={"full_name": "Phạm Thị Thu Hà", "phone": "   ", "role": "manager"}, headers=headers)
    assert blank.status_code == 200
    assert blank.json()["phone"] is None
    trimmed = client.put(f"/api/users/{data.manager_id}", json={"phone": " 0909123456 "}, headers=headers)
    assert trimmed.status_code == 200
    assert trimmed.json()["phone"] == "0909123456"
    too_long = client.put(f"/api/users/{data.manager_id}", json={"phone": "0" * 21}, headers=headers)
    assert too_long.status_code == 422
    created = client.post("/api/users", json={"full_name": "Không Số Điện Thoại", "email": "khongso@test.vn", "password": "Matkhau1", "phone": None, "role": "manager"}, headers=headers)
    assert created.status_code == 201
    assert created.json()["phone"] is None
    driver = client.post("/api/drivers", json={"full_name": "Tài Xế Không Số", "license_number": "790100000099", "license_class": "C", "phone": ""}, headers=auth(data.manager_token))
    assert driver.status_code == 201
    assert driver.json()["phone"] is None


def test_change_role_to_driver_links_profile_and_back(client, data):
    headers = auth(data.admin_token)
    url = f"/api/users/{data.manager_id}"
    body = {"full_name": "Phạm Thị Thu Hà", "phone": "0901000000", "role": "driver"}
    missing = client.put(url, json=body, headers=headers)
    assert missing.status_code == 400
    assert missing.json()["detail"] == "Tài khoản tài xế phải liên kết với một hồ sơ tài xế"
    taken = client.put(url, json={**body, "driver_id": data.driver1_id}, headers=headers)
    assert taken.status_code == 409
    unknown = client.put(url, json={**body, "driver_id": 99999}, headers=headers)
    assert unknown.status_code == 404
    unchanged = client.get("/api/users", params={"q": "quanly@test.vn"}, headers=headers).json()["items"][0]
    assert unchanged["role"] == "manager" and unchanged["driver_id"] is None

    linked = client.put(url, json={**body, "driver_id": data.driver3_id}, headers=headers)
    assert linked.status_code == 200
    assert linked.json()["role"] == "driver"
    assert linked.json()["driver_id"] == data.driver3_id
    assert client.get(f"/api/drivers/{data.driver3_id}", headers=headers).json()["email"] == "quanly@test.vn"

    keep = client.put(url, json={"full_name": "Phạm Thị Thu Hà", "phone": "0901000000", "role": "driver"}, headers=headers)
    assert keep.status_code == 200
    assert keep.json()["driver_id"] == data.driver3_id

    demoted = client.put(url, json={**body, "role": "manager"}, headers=headers)
    assert demoted.status_code == 200
    assert demoted.json()["driver_id"] is None
    assert client.get(f"/api/drivers/{data.driver3_id}", headers=headers).json()["email"] is None

    relinked = client.put(url, json={**body, "driver_id": data.driver3_id}, headers=headers)
    assert relinked.status_code == 200
    assert relinked.json()["driver_id"] == data.driver3_id


def test_lock_and_unlock_user(client, data):
    headers = auth(data.admin_token)
    locked = client.patch(f"/api/users/{data.driver2_user_id}/status", json={"is_active": False}, headers=headers)
    assert locked.status_code == 200
    assert locked.json()["is_active"] is False
    assert client.post("/api/auth/login", json={"email": "taixe02@test.vn", "password": "Taixe@123"}).status_code == 403
    assert client.get("/api/me/summary", headers=auth(data.driver2_token)).status_code == 401
    unlocked = client.patch(f"/api/users/{data.driver2_user_id}/status", json={"is_active": True}, headers=headers)
    assert unlocked.json()["is_active"] is True
    assert client.post("/api/auth/login", json={"email": "taixe02@test.vn", "password": "Taixe@123"}).status_code == 200
