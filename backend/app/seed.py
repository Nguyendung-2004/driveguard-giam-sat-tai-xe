import math
import random
import uuid
from datetime import date, datetime, time, timedelta

from sqlalchemy import func, select, text

from app.config import settings
from app.database import Base, SessionLocal, engine, ensure_database
from app.models import Device, Driver, Event, Setting, Trip, User, Vehicle
from app.security import hash_device_key, hash_password
from app.utils import now_local
from dgcore.constants import DEFAULT_SETTINGS

RANDOM_SEED = 20260914

ADMIN_ACCOUNTS = [
    ("Lê Minh Quân", "admin@driveguard.vn", "Admin@123", "0903125478", "admin"),
    ("Phạm Thị Thu Hà", "quanly@driveguard.vn", "Quanly@123", "0918234561", "manager"),
    ("Hoàng Đức Thắng", "quanly2@driveguard.vn", "Quanly@123", "0936471825", "manager"),
]

DRIVER_PROFILES = [
    ("Trần Văn Bình", "taixe01@driveguard.vn", "0912345678", "790184512367", "E", date(1983, 4, 12), date(2016, 3, 1)),
    ("Nguyễn Hữu Phước", "taixe02@driveguard.vn", "0987612345", "790186723451", "E", date(1987, 9, 25), date(2018, 7, 15)),
    ("Lê Quốc Tuấn", "taixe03@driveguard.vn", "0978123456", "010189034512", "FC", date(1985, 1, 8), date(2017, 5, 20)),
    ("Võ Thanh Sơn", "taixe04@driveguard.vn", "0934567812", "480190215634", "C", date(1990, 11, 3), date(2019, 2, 11)),
    ("Đặng Văn Hùng", "taixe05@driveguard.vn", "0945671234", "310188456723", "FC", date(1984, 6, 17), date(2015, 10, 5)),
    ("Bùi Xuân Trường", "taixe06@driveguard.vn", "0967234518", "790193567812", "B2", date(1993, 2, 28), date(2021, 4, 1)),
    ("Huỳnh Công Danh", "taixe07@driveguard.vn", "0909876543", "790191678234", "E", date(1991, 8, 9), date(2020, 8, 18)),
    ("Phan Minh Khoa", "taixe08@driveguard.vn", "0923456781", "010192783415", "FC", date(1992, 12, 21), date(2022, 1, 10)),
]
DRIVER_PASSWORD = "Taixe@123"

VEHICLE_PROFILES = [
    ("51B-123.45", "Thaco Mobihome 34 giường", "bus", "34 giường", 0),
    ("51B-678.90", "Hyundai Universe 45 chỗ", "bus", "45 chỗ", 1),
    ("15C-234.56", "Đầu kéo Howo A7 kéo container 40 feet", "container", "40 feet", 2),
    ("29C-456.12", "Hino FL8JW7A thùng mui bạt", "truck", "15 tấn", 3),
    ("15C-789.01", "Đầu kéo Hyundai Xcient kéo container 20 feet", "container", "20 feet", 4),
    ("51D-345.67", "Ford Transit 16 chỗ", "van", "16 chỗ", 5),
]

SPARE_DRIVER_INDEXES = [6, 7]

TRIP_TEMPLATES = {
    "bus": [((19, 22), (7.0, 10.0), 0.65), ((6, 8), (5.0, 8.0), 0.35)],
    "container": [((3, 6), (6.0, 9.5), 0.6), ((20, 23), (5.0, 8.0), 0.4)],
    "truck": [((4, 7), (6.0, 9.0), 0.7), ((13, 15), (4.0, 6.5), 0.3)],
    "van": [((6, 9), (2.5, 5.0), 0.7), ((13, 16), (2.0, 4.0), 0.3)],
}

EVENT_TYPE_WEIGHTS = {
    "drowsiness": 0.22,
    "yawning": 0.20,
    "head_turned": 0.19,
    "phone_usage": 0.13,
    "smoking": 0.07,
    "hands_off_wheel": 0.06,
    "drinking": 0.08,
    "no_face": 0.05,
}

LEVEL_WEIGHTS_BY_TYPE = {
    "drowsiness": {1: 0.55, 2: 0.32, 3: 0.13},
    "yawning": {1: 0.75, 2: 0.25},
    "head_turned": {1: 0.66, 2: 0.26, 3: 0.08},
    "phone_usage": {2: 0.8, 3: 0.2},
    "smoking": {1: 1.0},
    "hands_off_wheel": {2: 0.82, 3: 0.18},
    "drinking": {1: 1.0},
    "no_face": {1: 0.72, 2: 0.28},
}

DRIVER_RISK = [0.9, 0.6, 1.5, 0.75, 1.9, 0.45, 1.15, 1.3]

NOTES = {
    "acknowledged": [
        "Đã gọi điện nhắc nhở tài xế",
        "Đã liên hệ tài xế, tài xế xác nhận",
        "Đã nhắn tin cảnh báo qua Zalo",
    ],
    "resolved": [
        "Đã nhắc nhở và yêu cầu dừng nghỉ tại trạm gần nhất",
        "Tài xế đã dừng nghỉ 20 phút rồi tiếp tục hành trình",
        "Đã trao đổi trực tiếp, ghi nhận vào hồ sơ tài xế",
        "Đã đổi ca tài xế phụ",
        "Đã xử lý, nhắc nhở không dùng điện thoại khi lái",
    ],
    "false_alarm": [
        "Tài xế chỉnh gương, không phải mất tập trung",
        "Ánh nắng chiếu trực tiếp vào camera",
        "Tài xế đeo kính râm gây nhận diện sai",
        "Tài xế quay sang quan sát khi lùi xe vào bến",
    ],
}


def hour_factor(event_type: str, hour: int) -> float:
    if event_type in ("drowsiness", "yawning"):
        if 0 <= hour < 5:
            return 3.2
        if hour in (5, 23):
            return 2.2
        if 13 <= hour < 16:
            return 1.6
        if 8 <= hour < 12:
            return 0.45
        return 1.0
    if event_type == "phone_usage" and 7 <= hour < 19:
        return 1.4
    if event_type in ("smoking", "drinking") and 5 <= hour < 21:
        return 1.3
    if event_type == "no_face" and (hour < 5 or hour >= 22):
        return 1.3
    return 1.0


def weighted_choice(rng: random.Random, weights: dict):
    keys = list(weights.keys())
    return rng.choices(keys, weights=[weights[key] for key in keys], k=1)[0]


def poisson(rng: random.Random, lam: float) -> int:
    limit = math.exp(-lam)
    count = 0
    product = rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def rounded(value: float, digits: int = 2) -> float:
    return round(value, digits)


def build_event_details(rng: random.Random, event_type: str, level: int) -> tuple[float, float, dict]:
    if event_type == "drowsiness":
        if level == 1:
            duration = rng.uniform(1.0, 1.5)
            perclos = rng.uniform(0.15, 0.3)
        elif level == 2:
            duration = rng.uniform(1.5, 3.0)
            perclos = rng.uniform(0.25, 0.42)
        else:
            duration = rng.uniform(3.0, 5.8)
            perclos = rng.uniform(0.38, 0.62)
        prob = rng.uniform(0.72, 0.99)
        metrics = {
            "ear": rounded(rng.uniform(0.08, 0.19), 3),
            "perclos": rounded(perclos, 3),
            "eye_closed_prob": rounded(prob, 3),
            "mar": rounded(rng.uniform(0.03, 0.12), 3),
        }
        confidence = prob
    elif event_type == "yawning":
        duration = rng.uniform(1.2, 3.2)
        prob = rng.uniform(0.62, 0.97)
        metrics = {
            "mar": rounded(rng.uniform(0.55, 0.92), 3),
            "yawn_prob": rounded(prob, 3),
            "yawn_count": rng.randint(2, 3) if level == 1 else rng.randint(4, 6),
            "window_seconds": 300,
        }
        confidence = prob
    elif event_type == "head_turned":
        if level == 1:
            duration = rng.uniform(2.0, 4.0)
        elif level == 2:
            duration = rng.uniform(4.0, 6.0)
        else:
            duration = rng.uniform(6.0, 9.5)
        yaw = rng.uniform(31.0, 58.0) * rng.choice([-1, 1])
        metrics = {
            "yaw": rounded(yaw, 1),
            "pitch": rounded(rng.uniform(-12.0, 10.0), 1),
            "looking_away_prob": rounded(rng.uniform(0.6, 0.95), 3),
        }
        confidence = rng.uniform(0.66, 0.95)
    elif event_type == "phone_usage":
        duration = rng.uniform(1.5, 4.0) if level == 2 else rng.uniform(4.0, 9.0)
        prob = rng.uniform(0.64, 0.98)
        metrics = {"phone_prob": rounded(prob, 3), "yaw": rounded(rng.uniform(-18.0, 18.0), 1)}
        confidence = prob
    elif event_type == "smoking":
        duration = rng.uniform(2.0, 6.5)
        prob = rng.uniform(0.61, 0.94)
        metrics = {"smoking_prob": rounded(prob, 3)}
        confidence = prob
    elif event_type == "hands_off_wheel":
        duration = rng.uniform(2.0, 5.0) if level == 2 else rng.uniform(5.0, 9.0)
        prob = rng.uniform(0.62, 0.96)
        metrics = {"hands_off_prob": rounded(prob, 3)}
        confidence = prob
    elif event_type == "drinking":
        duration = rng.uniform(2.0, 5.5)
        prob = rng.uniform(0.61, 0.93)
        metrics = {"drinking_prob": rounded(prob, 3)}
        confidence = prob
    else:
        duration = rng.uniform(5.0, 10.0) if level == 1 else rng.uniform(10.0, 24.0)
        metrics = {"face_detected": False, "no_face_seconds": rounded(duration, 1)}
        confidence = rng.uniform(0.8, 0.99)
    return rounded(confidence, 2), rounded(duration, 1), metrics


def choose_status(rng: random.Random, started_at: datetime, reference: datetime) -> str:
    age = reference - started_at
    if age <= timedelta(hours=24):
        return weighted_choice(rng, {"new": 0.72, "acknowledged": 0.2, "resolved": 0.06, "false_alarm": 0.02})
    if age <= timedelta(days=3):
        return weighted_choice(rng, {"new": 0.35, "acknowledged": 0.3, "resolved": 0.28, "false_alarm": 0.07})
    return weighted_choice(rng, {"new": 0.08, "acknowledged": 0.2, "resolved": 0.62, "false_alarm": 0.1})


def reset_schema() -> None:
    ensure_database()
    with engine.begin() as connection:
        connection.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        Base.metadata.drop_all(bind=connection)
        connection.execute(text("SET FOREIGN_KEY_CHECKS=1"))
    Base.metadata.create_all(bind=engine)


def seed_accounts(db, base_time: datetime) -> tuple[list[User], list[Driver]]:
    staff = []
    for index, (full_name, email, password, phone, role) in enumerate(ADMIN_ACCOUNTS):
        created = base_time + timedelta(minutes=index * 5)
        user = User(
            full_name=full_name,
            email=email,
            password_hash=hash_password(password),
            phone=phone,
            role=role,
            is_active=True,
            created_at=created,
            updated_at=created,
        )
        db.add(user)
        staff.append(user)
    db.flush()

    driver_hash = hash_password(DRIVER_PASSWORD)
    drivers = []
    for index, (full_name, email, phone, license_number, license_class, birth, hired) in enumerate(DRIVER_PROFILES):
        created = base_time + timedelta(hours=1, minutes=index * 7)
        user = User(
            full_name=full_name,
            email=email,
            password_hash=driver_hash,
            phone=phone,
            role="driver",
            is_active=True,
            created_at=created,
            updated_at=created,
        )
        db.add(user)
        db.flush()
        driver = Driver(
            user_id=user.id,
            full_name=full_name,
            license_number=license_number,
            license_class=license_class,
            phone=phone,
            date_of_birth=birth,
            hire_date=hired,
            status="active",
            created_at=created,
        )
        db.add(driver)
        drivers.append(driver)
    db.flush()
    return staff, drivers


def seed_fleet(db, drivers: list[Driver], base_time: datetime) -> tuple[list[Vehicle], list[Device]]:
    vehicles = []
    devices = []
    for index, (plate, name, vehicle_type, capacity, driver_index) in enumerate(VEHICLE_PROFILES):
        created = base_time + timedelta(hours=2, minutes=index * 10)
        vehicle = Vehicle(
            plate_number=plate,
            name=name,
            vehicle_type=vehicle_type,
            capacity=capacity,
            status="active",
            current_driver_id=drivers[driver_index].id,
            created_at=created,
        )
        db.add(vehicle)
        vehicles.append(vehicle)
    db.flush()
    for index, vehicle in enumerate(vehicles, start=1):
        device = Device(
            device_code=f"DG-EDGE-{index:03d}",
            name=f"Camera cabin xe {vehicle.plate_number}",
            api_key_hash=hash_device_key(f"dgk_demo_{index:03d}"),
            vehicle_id=vehicle.id,
            model_version="1.0.0",
            is_enabled=True,
            created_at=vehicle.created_at + timedelta(minutes=30),
        )
        db.add(device)
        devices.append(device)
    db.flush()
    return vehicles, devices


def overlaps(intervals: list[tuple[datetime, datetime]], start: datetime, end: datetime) -> bool:
    margin = timedelta(hours=2)
    return any(start < existing_end + margin and end + margin > existing_start for existing_start, existing_end in intervals)


def seed_trips(rng, db, drivers, vehicles, devices, reference: datetime) -> list[Trip]:
    driver_busy: dict[int, list] = {driver.id: [] for driver in drivers}
    vehicle_busy: dict[int, list] = {vehicle.id: [] for vehicle in vehicles}
    spare_drivers = [drivers[index] for index in SPARE_DRIVER_INDEXES]
    trips = []
    today = reference.date()
    for day_offset in range(29, -1, -1):
        day = today - timedelta(days=day_offset)
        for vehicle_index, vehicle in enumerate(vehicles):
            if rng.random() > 0.96:
                continue
            templates = TRIP_TEMPLATES[vehicle.vehicle_type]
            template = rng.choices(templates, weights=[item[2] for item in templates], k=1)[0]
            (hour_low, hour_high), (duration_low, duration_high), _ = template
            start = datetime.combine(day, time(rng.randint(hour_low, hour_high), rng.choice([0, 15, 30, 45])))
            start += timedelta(minutes=rng.randint(0, 9))
            end = start + timedelta(minutes=int(rng.uniform(duration_low, duration_high) * 60))
            if end >= reference - timedelta(minutes=20) or start < datetime.combine(today - timedelta(days=29), time.min):
                continue
            if overlaps(vehicle_busy[vehicle.id], start, end):
                continue
            driver = next(item for item in drivers if item.id == vehicle.current_driver_id)
            if rng.random() < 0.16 or overlaps(driver_busy[driver.id], start, end):
                candidates = [item for item in spare_drivers if not overlaps(driver_busy[item.id], start, end)]
                if candidates:
                    driver = rng.choice(candidates)
                elif overlaps(driver_busy[driver.id], start, end):
                    continue
            trip = Trip(
                driver_id=driver.id,
                vehicle_id=vehicle.id,
                device_id=devices[vehicle_index].id,
                started_at=start,
                ended_at=end,
                status="completed",
            )
            db.add(trip)
            trips.append(trip)
            driver_busy[driver.id].append((start, end))
            vehicle_busy[vehicle.id].append((start, end))
    db.flush()
    return trips


def seed_events(rng, db, trips, drivers, staff, reference: datetime) -> int:
    risk_by_driver = {driver.id: DRIVER_RISK[index] for index, driver in enumerate(drivers)}
    reviewers = [user for user in staff]
    total = 0
    for trip in trips:
        hours = (trip.ended_at - trip.started_at).total_seconds() / 3600.0
        night_share = sum(
            1
            for minute in range(0, int(hours * 60), 30)
            if (trip.started_at + timedelta(minutes=minute)).hour < 5
        ) / max(int(hours * 2), 1)
        lam = hours * 0.49 * risk_by_driver[trip.driver_id] * (1.0 + night_share * 0.8)
        count = poisson(rng, lam)
        used_moments: list[datetime] = []
        for _ in range(count):
            offset_seconds = rng.uniform(300, max((trip.ended_at - trip.started_at).total_seconds() - 300, 600))
            started_at = (trip.started_at + timedelta(seconds=offset_seconds)).replace(microsecond=0)
            if started_at >= trip.ended_at or any(abs((started_at - moment).total_seconds()) < 60 for moment in used_moments):
                continue
            weights = {
                event_type: weight * hour_factor(event_type, started_at.hour)
                for event_type, weight in EVENT_TYPE_WEIGHTS.items()
            }
            event_type = weighted_choice(rng, weights)
            level_weights = dict(LEVEL_WEIGHTS_BY_TYPE[event_type])
            if event_type == "drowsiness" and started_at.hour < 5 and 3 in level_weights:
                level_weights[3] *= 1.6
            level = weighted_choice(rng, level_weights)
            confidence, duration, metrics = build_event_details(rng, event_type, level)
            created_at = started_at + timedelta(seconds=int(math.ceil(duration)) + rng.randint(1, 4))
            status = choose_status(rng, started_at, reference)
            reviewed_by = None
            reviewed_at = None
            note = None
            if status != "new":
                reviewer = rng.choice(reviewers)
                reviewed_by = reviewer.id
                reviewed_at = created_at + timedelta(minutes=rng.randint(3, 240))
                if reviewed_at > reference:
                    reviewed_at = reference - timedelta(minutes=1)
                if status == "false_alarm" or rng.random() < 0.7:
                    note = rng.choice(NOTES[status])
            db.add(
                Event(
                    client_event_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                    trip_id=trip.id,
                    driver_id=trip.driver_id,
                    vehicle_id=trip.vehicle_id,
                    device_id=trip.device_id,
                    event_type=event_type,
                    level=level,
                    confidence=confidence,
                    duration_seconds=duration,
                    started_at=started_at,
                    snapshot_path=None,
                    metrics=metrics,
                    status=status,
                    note=note,
                    reviewed_by=reviewed_by,
                    reviewed_at=reviewed_at,
                    created_at=created_at,
                )
            )
            used_moments.append(started_at)
            total += 1
    db.flush()
    return total


def seed_settings(db, reference: datetime) -> None:
    for key, (value, description) in DEFAULT_SETTINGS.items():
        db.add(Setting(key=key, value=float(value), description=description, updated_at=reference))
    db.flush()


def update_device_last_seen(db, devices: list[Device], reference: datetime) -> None:
    for device in devices:
        last_end = db.scalar(select(func.max(Trip.ended_at)).where(Trip.device_id == device.id))
        device.last_seen_at = last_end if last_end is not None else reference - timedelta(days=1)


def run() -> dict:
    rng = random.Random(RANDOM_SEED)
    reference = now_local()
    base_time = datetime.combine(reference.date() - timedelta(days=45), time(8, 0))
    reset_schema()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        staff, drivers = seed_accounts(db, base_time)
        vehicles, devices = seed_fleet(db, drivers, base_time)
        trips = seed_trips(rng, db, drivers, vehicles, devices, reference)
        event_count = seed_events(rng, db, trips, drivers, staff, reference)
        seed_settings(db, reference)
        update_device_last_seen(db, devices, reference)
        db.commit()
        summary = {
            "users": db.scalar(select(func.count(User.id))),
            "drivers": db.scalar(select(func.count(Driver.id))),
            "vehicles": db.scalar(select(func.count(Vehicle.id))),
            "devices": db.scalar(select(func.count(Device.id))),
            "trips": db.scalar(select(func.count(Trip.id))),
            "events": db.scalar(select(func.count(Event.id))),
            "settings": db.scalar(select(func.count()).select_from(Setting)),
        }
        level_rows = db.execute(select(Event.level, func.count(Event.id)).group_by(Event.level)).all()
        summary["events_by_level"] = {int(level): int(count) for level, count in level_rows}
        status_rows = db.execute(select(Event.status, func.count(Event.id)).group_by(Event.status)).all()
        summary["events_by_status"] = {status: int(count) for status, count in status_rows}
    return summary


def main() -> None:
    summary = run()
    print("Đã tạo dữ liệu mẫu DriveGuard:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
