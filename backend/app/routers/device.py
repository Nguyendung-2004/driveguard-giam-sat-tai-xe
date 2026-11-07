import base64
import json
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, Depends, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.deps import get_current_device
from app.models import Device, Driver, Event, Trip, Vehicle
from app.schemas.device import EventPayloadIn, HeartbeatIn, TripStartIn
from app.services.live_hub import hub
from app.services.queries import load_event, load_trip
from app.services.serializers import driver_ref, event_out, single_trip_out, vehicle_ref
from app.services.settings_store import current_values
from app.utils import http_error, iso, now_local, to_local_naive

router = APIRouter(prefix="/api/device", tags=["device"])


def announce_online(device: Device) -> None:
    if hub.device_statuses.get(device.id) != "online":
        hub.mark_status(device.id, "online")
        hub.publish("device_status", {"device_id": device.id, "vehicle_id": device.vehicle_id, "status": "online"})


def payload_error(message: str, error_type: str, raw) -> RequestValidationError:
    return RequestValidationError([{"type": error_type, "loc": ("body", "payload"), "msg": message, "input": raw}])


def parse_event_payload(raw_payload: str) -> EventPayloadIn:
    try:
        raw = json.loads(raw_payload)
    except (TypeError, ValueError):
        raise payload_error("Payload phải là chuỗi JSON hợp lệ", "json_invalid", raw_payload)
    if not isinstance(raw, dict):
        raise payload_error("Payload phải là đối tượng JSON", "dict_type", raw)
    try:
        return EventPayloadIn.model_validate(raw)
    except ValidationError as exc:
        errors = [
            {
                "type": error["type"],
                "loc": ("body", "payload", *error["loc"]),
                "msg": error["msg"],
                "input": error.get("input") if isinstance(error.get("input"), (str, int, float, bool, type(None))) else None,
            }
            for error in exc.errors(include_url=False)
        ]
        raise RequestValidationError(errors)


def read_limited(upload: UploadFile, limit: int) -> bytes:
    upload.file.seek(0)
    return upload.file.read(limit + 1)


@router.get("/config")
def device_config(device: Device = Depends(get_current_device), db: Session = Depends(get_db)):
    announce_online(device)
    vehicle = db.get(Vehicle, device.vehicle_id) if device.vehicle_id else None
    driver = db.get(Driver, vehicle.current_driver_id) if vehicle is not None and vehicle.current_driver_id else None
    return {
        "device": {"id": device.id, "device_code": device.device_code, "name": device.name},
        "vehicle": vehicle_ref(vehicle),
        "driver": driver_ref(driver),
        "settings": current_values(db),
        "server_time": iso(now_local()),
    }


@router.post("/trips/start", status_code=201)
def start_trip(
    body: Optional[TripStartIn] = Body(default=None),
    device: Device = Depends(get_current_device),
    db: Session = Depends(get_db),
):
    announce_online(device)
    vehicle = db.get(Vehicle, device.vehicle_id) if device.vehicle_id else None
    if vehicle is None:
        raise http_error(400, "Thiết bị chưa được gắn với phương tiện")
    driver_id = body.driver_id if body is not None and body.driver_id is not None else vehicle.current_driver_id
    if driver_id is None:
        raise http_error(400, "Chưa phân công tài xế cho phương tiện")
    if db.get(Driver, driver_id) is None:
        raise http_error(404, "Không tìm thấy tài xế")

    timestamp = now_local()
    previous_trips = db.scalars(
        select(Trip).where(Trip.device_id == device.id, Trip.status == "ongoing")
    ).all()
    previous_ids = []
    for previous in previous_trips:
        previous.ended_at = timestamp
        previous.status = "completed"
        previous_ids.append(previous.id)
    trip = Trip(
        driver_id=driver_id,
        vehicle_id=vehicle.id,
        device_id=device.id,
        started_at=timestamp,
        status="ongoing",
    )
    db.add(trip)
    db.commit()

    for previous_id in previous_ids:
        hub.publish("trip", {"action": "ended", "trip": single_trip_out(db, load_trip(db, previous_id))})
    data = single_trip_out(db, load_trip(db, trip.id))
    hub.publish("trip", {"action": "started", "trip": data})
    return data


@router.post("/trips/{trip_id}/end")
def end_trip(trip_id: int, device: Device = Depends(get_current_device), db: Session = Depends(get_db)):
    announce_online(device)
    trip = load_trip(db, trip_id)
    if trip is None or trip.device_id != device.id:
        raise http_error(404, "Không tìm thấy hành trình")
    if trip.status == "completed":
        return single_trip_out(db, trip)
    trip.ended_at = now_local()
    trip.status = "completed"
    db.commit()
    data = single_trip_out(db, load_trip(db, trip.id))
    hub.publish("trip", {"action": "ended", "trip": data})
    return data


@router.post("/heartbeat")
def heartbeat(body: HeartbeatIn, device: Device = Depends(get_current_device), db: Session = Depends(get_db)):
    received_at = now_local()
    if body.model_version and body.model_version != device.model_version:
        device.model_version = body.model_version
        db.commit()
    telemetry = {
        "state": body.state,
        "active_alerts": body.active_alerts,
        "face_detected": body.face_detected if body.face_detected is not None else body.state != "no_face",
        "ear": body.ear,
        "mar": body.mar,
        "perclos": body.perclos,
        "yaw": body.yaw,
        "pitch": body.pitch,
        "fps": body.fps,
        "latency_ms": body.latency_ms,
        "model_version": body.model_version or device.model_version,
        "trip_id": body.trip_id,
        "updated_at": iso(received_at),
    }
    hub.set_telemetry(device.id, telemetry)
    announce_online(device)
    hub.publish("telemetry", {"device_id": device.id, "vehicle_id": device.vehicle_id, "telemetry": telemetry})
    return {"ok": True, "server_time": iso(received_at)}


@router.post("/events")
def create_event(
    payload: str = Form(...),
    snapshot: Optional[UploadFile] = File(default=None),
    device: Device = Depends(get_current_device),
    db: Session = Depends(get_db),
):
    announce_online(device)
    data = parse_event_payload(payload)

    if data.client_event_id:
        existing_id = db.scalar(select(Event.id).where(Event.client_event_id == data.client_event_id))
        if existing_id is not None:
            return JSONResponse(status_code=200, content=event_out(load_event(db, existing_id)))

    trip_id = None
    driver_id = None
    vehicle_id = None
    if data.trip_id is not None:
        trip = db.get(Trip, data.trip_id)
        if trip is None or trip.device_id != device.id:
            raise http_error(404, "Không tìm thấy hành trình")
        trip_id, driver_id, vehicle_id = trip.id, trip.driver_id, trip.vehicle_id
    elif device.vehicle_id is not None:
        vehicle = db.get(Vehicle, device.vehicle_id)
        if vehicle is not None:
            vehicle_id = vehicle.id
            driver_id = vehicle.current_driver_id

    snapshot_bytes = b""
    if snapshot is not None:
        snapshot_bytes = read_limited(snapshot, settings.snapshot_max_bytes)
        if len(snapshot_bytes) > settings.snapshot_max_bytes:
            raise http_error(400, "Ảnh minh chứng vượt quá 2 MB")
        if snapshot_bytes and not snapshot_bytes.startswith(b"\xff\xd8"):
            raise http_error(400, "Ảnh minh chứng phải là tệp JPEG")

    received_at = now_local()
    relative_path = None
    absolute_path: Path | None = None
    if snapshot_bytes:
        relative_path = f"snapshots/{received_at:%Y}/{received_at:%m}/{uuid.uuid4().hex}.jpg"
        absolute_path = settings.upload_dir / relative_path
        absolute_path.parent.mkdir(parents=True, exist_ok=True)
        absolute_path.write_bytes(snapshot_bytes)

    event = Event(
        client_event_id=data.client_event_id,
        trip_id=trip_id,
        driver_id=driver_id,
        vehicle_id=vehicle_id,
        device_id=device.id,
        event_type=data.event_type,
        level=data.level,
        confidence=data.confidence,
        duration_seconds=data.duration_seconds,
        started_at=to_local_naive(data.started_at) if data.started_at is not None else received_at,
        snapshot_path=relative_path,
        metrics=data.metrics,
        status="new",
        created_at=received_at,
    )
    db.add(event)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if absolute_path is not None:
            absolute_path.unlink(missing_ok=True)
        existing_id = None
        if data.client_event_id:
            existing_id = db.scalar(select(Event.id).where(Event.client_event_id == data.client_event_id))
        if existing_id is None:
            raise
        return JSONResponse(status_code=200, content=event_out(load_event(db, existing_id)))

    out = event_out(load_event(db, event.id))
    hub.publish("event", out)
    return JSONResponse(status_code=201, content=out)


@router.post("/frame")
def post_frame(frame: UploadFile = File(...), device: Device = Depends(get_current_device)):
    content = read_limited(frame, settings.frame_max_bytes)
    if not content:
        raise http_error(400, "Khung hình trống")
    if len(content) > settings.frame_max_bytes:
        raise http_error(400, "Khung hình vượt quá 300 KB")
    announce_online(device)
    if hub.viewer_count:
        hub.publish(
            "frame",
            {
                "device_id": device.id,
                "vehicle_id": device.vehicle_id,
                "image": "data:image/jpeg;base64," + base64.b64encode(content).decode("ascii"),
                "captured_at": iso(now_local()),
            },
        )
    return {"ok": True}
