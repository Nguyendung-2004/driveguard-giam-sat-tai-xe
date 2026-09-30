import os
import shutil
import sys
import tempfile
from datetime import datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace

BACKEND_DIR = Path(__file__).resolve().parents[1]
TEST_DATABASE_URL = "mysql+pymysql://root:root@localhost:3306/driveguard_test?charset=utf8mb4"
TEST_UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="driveguard_test_uploads_"))

os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["UPLOAD_DIR"] = str(TEST_UPLOAD_DIR)
os.environ["STATUS_CHECK_INTERVAL"] = "1"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.config import settings
from app.database import Base, SessionLocal, drop_database, engine, ensure_database
from app.main import app
from app.models import Device, Driver, Event, Setting, Trip, User, Vehicle
from app.security import create_access_token, hash_device_key, hash_password
from app.services.live_hub import hub
from app.utils import now_local
from dgcore.constants import DEFAULT_SETTINGS

PASSWORD_HASHES = {
    "Admin@123": hash_password("Admin@123"),
    "Quanly@123": hash_password("Quanly@123"),
    "Taixe@123": hash_password("Taixe@123"),
}

DEVICE_KEYS = {
    "device1": "dgk_test_001",
    "device2": "dgk_test_002",
    "device3": "dgk_test_003",
    "device4": "dgk_test_004",
}


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def device_headers(key: str) -> dict:
    return {"X-Device-Key": key}


@pytest.fixture(scope="session")
def database():
    assert settings.database_url == TEST_DATABASE_URL
    ensure_database(TEST_DATABASE_URL)
    with engine.begin() as connection:
        connection.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        Base.metadata.drop_all(bind=connection)
        connection.execute(text("SET FOREIGN_KEY_CHECKS=1"))
    Base.metadata.create_all(bind=engine)
    yield
    engine.dispose()
    drop_database(TEST_DATABASE_URL)
    shutil.rmtree(TEST_UPLOAD_DIR, ignore_errors=True)


@pytest.fixture(scope="session")
def client(database):
    with TestClient(app) as test_client:
        yield test_client


def clear_tables() -> None:
    with engine.begin() as connection:
        connection.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        for table in reversed(Base.metadata.sorted_tables):
            connection.execute(text(f"TRUNCATE TABLE `{table.name}`"))
        connection.execute(text("SET FOREIGN_KEY_CHECKS=1"))


def make_user(db, full_name, email, password, role, is_active=True):
    timestamp = now_local() - timedelta(days=40)
    user = User(
        full_name=full_name,
        email=email,
        password_hash=PASSWORD_HASHES[password],
        phone="0901000000",
        role=role,
        is_active=is_active,
        created_at=timestamp,
        updated_at=timestamp,
    )
    db.add(user)
    db.flush()
    return user


def make_event(db, trip, event_type, level, started_at, status="new"):
    event = Event(
        trip_id=trip.id,
        driver_id=trip.driver_id,
        vehicle_id=trip.vehicle_id,
        device_id=trip.device_id,
        event_type=event_type,
        level=level,
        confidence=0.9,
        duration_seconds=2.5,
        started_at=started_at,
        metrics={"ear": 0.15},
        status=status,
        created_at=started_at + timedelta(seconds=5),
    )
    db.add(event)
    db.flush()
    return event


@pytest.fixture
def data(client):
    clear_tables()
    hub.reset()
    reference = now_local()
    yesterday = reference.date() - timedelta(days=1)
    two_days_ago = reference.date() - timedelta(days=2)
    with SessionLocal() as db:
        admin = make_user(db, "Lê Minh Quân", "admin@test.vn", "Admin@123", "admin")
        manager = make_user(db, "Phạm Thị Thu Hà", "quanly@test.vn", "Quanly@123", "manager")
        locked = make_user(db, "Hoàng Đức Thắng", "khoa@test.vn", "Quanly@123", "manager", is_active=False)
        driver1_user = make_user(db, "Trần Văn Bình", "taixe01@test.vn", "Taixe@123", "driver")
        driver2_user = make_user(db, "Nguyễn Hữu Phước", "taixe02@test.vn", "Taixe@123", "driver")
        orphan_user = make_user(db, "Lê Quốc Tuấn", "taixe03@test.vn", "Taixe@123", "driver")

        driver1 = Driver(user_id=driver1_user.id, full_name="Trần Văn Bình", license_number="790100000001", license_class="E", status="active", created_at=reference)
        driver2 = Driver(user_id=driver2_user.id, full_name="Nguyễn Hữu Phước", license_number="790100000002", license_class="C", status="active", created_at=reference)
        driver3 = Driver(full_name="Võ Thanh Sơn", license_number="790100000003", license_class="FC", status="active", created_at=reference)
        db.add_all([driver1, driver2, driver3])
        db.flush()

        vehicle1 = Vehicle(plate_number="51B-111.11", name="Thaco Mobihome 34 giường", vehicle_type="bus", capacity="34 giường", status="active", current_driver_id=driver1.id, created_at=reference)
        vehicle2 = Vehicle(plate_number="29C-222.22", name="Hino FL 15 tấn", vehicle_type="truck", capacity="15 tấn", status="active", current_driver_id=driver2.id, created_at=reference)
        vehicle3 = Vehicle(plate_number="51D-333.33", name="Ford Transit 16 chỗ", vehicle_type="van", capacity="16 chỗ", status="active", created_at=reference)
        db.add_all([vehicle1, vehicle2, vehicle3])
        db.flush()

        device1 = Device(device_code="DG-TEST-001", name="Camera cabin xe 51B-111.11", api_key_hash=hash_device_key(DEVICE_KEYS["device1"]), vehicle_id=vehicle1.id, model_version="1.0.0", is_enabled=True, created_at=reference)
        device2 = Device(device_code="DG-TEST-002", name="Camera cabin xe 29C-222.22", api_key_hash=hash_device_key(DEVICE_KEYS["device2"]), vehicle_id=vehicle2.id, is_enabled=True, created_at=reference)
        device3 = Device(device_code="DG-TEST-003", name="Camera dự phòng", api_key_hash=hash_device_key(DEVICE_KEYS["device3"]), vehicle_id=None, is_enabled=True, created_at=reference)
        device4 = Device(device_code="DG-TEST-004", name="Camera đã tắt", api_key_hash=hash_device_key(DEVICE_KEYS["device4"]), vehicle_id=vehicle3.id, is_enabled=False, created_at=reference)
        db.add_all([device1, device2, device3, device4])
        db.flush()

        trip1_start = datetime.combine(yesterday, time(8, 0))
        trip1 = Trip(driver_id=driver1.id, vehicle_id=vehicle1.id, device_id=device1.id, started_at=trip1_start, ended_at=trip1_start + timedelta(hours=4), status="completed")
        trip2_start = datetime.combine(two_days_ago, time(6, 0))
        trip2 = Trip(driver_id=driver2.id, vehicle_id=vehicle2.id, device_id=device2.id, started_at=trip2_start, ended_at=trip2_start + timedelta(hours=10), status="completed")
        db.add_all([trip1, trip2])
        db.flush()

        e1 = make_event(db, trip1, "yawning", 1, trip1_start + timedelta(minutes=30))
        e2 = make_event(db, trip1, "drowsiness", 3, trip1_start + timedelta(hours=3))
        e3 = make_event(db, trip1, "phone_usage", 2, trip1_start + timedelta(hours=1))
        e4 = make_event(db, trip1, "head_turned", 1, trip1_start + timedelta(hours=2), status="false_alarm")
        e5 = make_event(db, trip1, "yawning", 1, trip1_start + timedelta(hours=2, minutes=30), status="resolved")
        e6 = make_event(db, trip2, "hands_off_wheel", 2, trip2_start + timedelta(hours=2))
        e7 = make_event(db, trip2, "phone_usage", 2, trip2_start + timedelta(hours=5), status="acknowledged")

        for key, (value, description) in DEFAULT_SETTINGS.items():
            db.add(Setting(key=key, value=float(value), description=description, updated_at=reference))
        db.commit()

        namespace = SimpleNamespace(
            admin_id=admin.id,
            manager_id=manager.id,
            locked_id=locked.id,
            driver1_user_id=driver1_user.id,
            driver2_user_id=driver2_user.id,
            orphan_user_id=orphan_user.id,
            driver1_id=driver1.id,
            driver2_id=driver2.id,
            driver3_id=driver3.id,
            vehicle1_id=vehicle1.id,
            vehicle2_id=vehicle2.id,
            vehicle3_id=vehicle3.id,
            device1_id=device1.id,
            device2_id=device2.id,
            device3_id=device3.id,
            device4_id=device4.id,
            trip1_id=trip1.id,
            trip2_id=trip2.id,
            trip1_event_ids=[e1.id, e3.id, e4.id, e5.id, e2.id],
            driver1_event_ids=[e1.id, e2.id, e3.id, e4.id, e5.id],
            driver2_event_ids=[e6.id, e7.id],
            event_driver1_id=e2.id,
            event_driver2_id=e6.id,
            yesterday=yesterday,
            two_days_ago=two_days_ago,
        )
    namespace.admin_token = create_access_token(namespace.admin_id, "admin")
    namespace.manager_token = create_access_token(namespace.manager_id, "manager")
    namespace.locked_token = create_access_token(namespace.locked_id, "manager")
    namespace.driver1_token = create_access_token(namespace.driver1_user_id, "driver")
    namespace.driver2_token = create_access_token(namespace.driver2_user_id, "driver")
    namespace.orphan_token = create_access_token(namespace.orphan_user_id, "driver")
    yield namespace
    hub.reset()
