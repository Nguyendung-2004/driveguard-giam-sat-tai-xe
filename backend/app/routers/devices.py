from typing import Optional

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import require_manager
from app.models import Device, Event, Trip, User, Vehicle
from app.schemas.fleet import DeviceCreateIn, DeviceUpdateIn
from app.security import generate_device_key, hash_device_key
from app.services.live_hub import hub
from app.services.queries import count_rows, has_related_records
from app.services.serializers import device_out
from app.utils import http_error, normalize_page, now_local, page_response

router = APIRouter(prefix="/api/devices", tags=["devices"])


def load_device(db: Session, device_id: int) -> Device:
    device = db.scalar(select(Device).options(selectinload(Device.vehicle)).where(Device.id == device_id))
    if device is None:
        raise http_error(404, "Không tìm thấy thiết bị")
    return device


def ensure_vehicle_attachable(db: Session, vehicle_id: Optional[int], device_id: Optional[int]) -> None:
    if vehicle_id is None:
        return
    if db.get(Vehicle, vehicle_id) is None:
        raise http_error(404, "Không tìm thấy phương tiện")
    query = select(Device.id).where(Device.vehicle_id == vehicle_id)
    if device_id is not None:
        query = query.where(Device.id != device_id)
    if db.scalar(query) is not None:
        raise http_error(409, "Phương tiện đã được gắn thiết bị khác")


def issue_key(db: Session) -> tuple[str, str]:
    while True:
        api_key = generate_device_key()
        key_hash = hash_device_key(api_key)
        if db.scalar(select(Device.id).where(Device.api_key_hash == key_hash)) is None:
            return api_key, key_hash


@router.get("")
def list_devices(
    q: Optional[str] = None,
    page: int = Query(1),
    size: int = Query(20),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = select(Device)
    if q and q.strip():
        keyword = f"%{q.strip()}%"
        query = query.where(or_(Device.device_code.like(keyword), Device.name.like(keyword)))
    total = count_rows(db, query)
    devices = db.scalars(
        query.options(selectinload(Device.vehicle)).order_by(Device.id).offset((page - 1) * size).limit(size)
    ).all()
    reference = now_local()
    return page_response([device_out(device, reference=reference) for device in devices], total, page, size)


@router.post("", status_code=201)
def create_device(body: DeviceCreateIn, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    if db.scalar(select(Device.id).where(Device.device_code == body.device_code)) is not None:
        raise http_error(409, "Mã thiết bị đã tồn tại")
    ensure_vehicle_attachable(db, body.vehicle_id, None)
    api_key, key_hash = issue_key(db)
    device = Device(
        device_code=body.device_code,
        name=body.name,
        api_key_hash=key_hash,
        vehicle_id=body.vehicle_id,
        is_enabled=body.is_enabled,
        created_at=now_local(),
    )
    db.add(device)
    db.commit()
    return device_out(load_device(db, device.id), api_key=api_key)


@router.put("/{device_id}")
def update_device(
    device_id: int,
    body: DeviceUpdateIn,
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    device = load_device(db, device_id)
    data = body.model_dump(exclude_unset=True)
    if "vehicle_id" in data:
        ensure_vehicle_attachable(db, data["vehicle_id"], device.id)
        device.vehicle_id = data["vehicle_id"]
    if data.get("name") is not None:
        device.name = data["name"]
    if data.get("is_enabled") is not None:
        device.is_enabled = data["is_enabled"]
    db.commit()
    db.expire_all()
    if not device.is_enabled:
        hub.clear_telemetry(device.id)
    return device_out(load_device(db, device.id))


@router.post("/{device_id}/regenerate-key")
def regenerate_device_key(device_id: int, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    device = load_device(db, device_id)
    api_key, key_hash = issue_key(db)
    device.api_key_hash = key_hash
    db.commit()
    return device_out(load_device(db, device.id), api_key=api_key)


@router.delete("/{device_id}", status_code=204)
def delete_device(device_id: int, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    device = load_device(db, device_id)
    if has_related_records(db, Trip.device_id, Event.device_id, device.id):
        raise http_error(
            409,
            "Thiết bị đã có hành trình hoặc sự kiện nên không thể xóa. Hãy tắt thiết bị thay vì xóa.",
        )
    hub.clear_telemetry(device.id)
    db.delete(device)
    db.commit()
    return Response(status_code=204)
