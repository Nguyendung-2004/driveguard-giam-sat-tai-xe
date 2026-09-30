from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Device, Driver, Event, Trip, User, Vehicle
from app.utils import iso, iso_date, now_local
from dgcore.constants import EVENT_LEVELS, EVENT_STATUSES, EVENT_TYPES


def device_status(device: Device | None, reference: datetime | None = None) -> str:
    if device is None or device.last_seen_at is None:
        return "offline"
    reference = reference or now_local()
    elapsed = (reference - device.last_seen_at).total_seconds()
    return "online" if elapsed <= settings.device_online_seconds else "offline"


def user_ref(user: User | None) -> dict | None:
    if user is None:
        return None
    return {"id": user.id, "full_name": user.full_name}


def driver_ref(driver: Driver | None) -> dict | None:
    if driver is None:
        return None
    return {"id": driver.id, "full_name": driver.full_name}


def vehicle_ref(vehicle: Vehicle | None) -> dict | None:
    if vehicle is None:
        return None
    return {"id": vehicle.id, "plate_number": vehicle.plate_number}


def user_out(user: User) -> dict:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "phone": user.phone,
        "role": user.role,
        "is_active": bool(user.is_active),
        "driver_id": user.driver.id if user.role == "driver" and user.driver is not None else None,
        "created_at": iso(user.created_at),
    }


def driver_out(driver: Driver, stats: dict) -> dict:
    return {
        "id": driver.id,
        "user_id": driver.user_id,
        "email": driver.user.email if driver.user is not None else None,
        "full_name": driver.full_name,
        "license_number": driver.license_number,
        "license_class": driver.license_class,
        "phone": driver.phone,
        "date_of_birth": iso_date(driver.date_of_birth),
        "hire_date": iso_date(driver.hire_date),
        "status": driver.status,
        "created_at": iso(driver.created_at),
        "vehicle": vehicle_ref(driver.vehicle),
        "stats": {
            "trips_30d": stats["trips"],
            "driving_hours_30d": stats["driving_hours"],
            "events_30d": stats["events"],
            "level3_30d": stats["level3"],
            "safety_score": stats["safety_score"],
        },
    }


def vehicle_out(vehicle: Vehicle, reference: datetime | None = None) -> dict:
    device = vehicle.device
    return {
        "id": vehicle.id,
        "plate_number": vehicle.plate_number,
        "name": vehicle.name,
        "vehicle_type": vehicle.vehicle_type,
        "capacity": vehicle.capacity,
        "status": vehicle.status,
        "created_at": iso(vehicle.created_at),
        "current_driver": driver_ref(vehicle.current_driver),
        "device": (
            {"id": device.id, "device_code": device.device_code, "status": device_status(device, reference)}
            if device is not None
            else None
        ),
    }


def device_out(device: Device, api_key: str | None = None, reference: datetime | None = None) -> dict:
    data = {
        "id": device.id,
        "device_code": device.device_code,
        "name": device.name,
        "vehicle": vehicle_ref(device.vehicle),
        "status": device_status(device, reference),
        "last_seen_at": iso(device.last_seen_at),
        "model_version": device.model_version,
        "is_enabled": bool(device.is_enabled),
        "created_at": iso(device.created_at),
    }
    if api_key is not None:
        data["api_key"] = api_key
    return data


def snapshot_url(path: str | None) -> str | None:
    if not path:
        return None
    return "/uploads/" + path.replace("\\", "/").lstrip("/")


def event_out(event: Event) -> dict:
    return {
        "id": event.id,
        "event_type": event.event_type,
        "event_label": EVENT_TYPES.get(event.event_type, event.event_type),
        "level": int(event.level),
        "level_label": EVENT_LEVELS.get(int(event.level), str(event.level)),
        "confidence": round(float(event.confidence), 4),
        "duration_seconds": round(float(event.duration_seconds), 2),
        "started_at": iso(event.started_at),
        "snapshot_url": snapshot_url(event.snapshot_path),
        "metrics": event.metrics,
        "status": event.status,
        "status_label": EVENT_STATUSES.get(event.status, event.status),
        "note": event.note,
        "reviewed_by": user_ref(event.reviewer),
        "reviewed_at": iso(event.reviewed_at),
        "trip_id": event.trip_id,
        "driver": driver_ref(event.driver),
        "vehicle": vehicle_ref(event.vehicle),
        "device_id": event.device_id,
        "created_at": iso(event.created_at),
    }


def trip_aggregates(db: Session, trip_ids: list[int]) -> dict[int, tuple[int, int]]:
    if not trip_ids:
        return {}
    rows = db.execute(
        select(Event.trip_id, func.count(Event.id), func.max(Event.level))
        .where(Event.trip_id.in_(trip_ids))
        .group_by(Event.trip_id)
    ).all()
    return {trip_id: (int(count), int(max_level or 0)) for trip_id, count, max_level in rows}


def trip_duration_minutes(trip: Trip, reference: datetime | None = None) -> int:
    end = trip.ended_at or reference or now_local()
    seconds = max((end - trip.started_at).total_seconds(), 0)
    return int(round(seconds / 60))


def trip_out(trip: Trip, event_count: int = 0, max_level: int = 0, reference: datetime | None = None) -> dict:
    return {
        "id": trip.id,
        "driver": driver_ref(trip.driver),
        "vehicle": vehicle_ref(trip.vehicle),
        "device_id": trip.device_id,
        "started_at": iso(trip.started_at),
        "ended_at": iso(trip.ended_at),
        "status": trip.status,
        "duration_minutes": trip_duration_minutes(trip, reference),
        "event_count": event_count,
        "max_level": max_level,
    }


def trips_out(db: Session, trips: list[Trip]) -> list[dict]:
    aggregates = trip_aggregates(db, [trip.id for trip in trips])
    reference = now_local()
    result = []
    for trip in trips:
        count, max_level = aggregates.get(trip.id, (0, 0))
        result.append(trip_out(trip, count, max_level, reference))
    return result


def single_trip_out(db: Session, trip: Trip) -> dict:
    return trips_out(db, [trip])[0]
