from typing import Optional

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import require_manager
from app.models import Device, Driver, Event, Trip, User, Vehicle
from app.schemas.fleet import VehicleCreateIn, VehicleUpdateIn
from app.services.queries import count_rows, has_related_records
from app.services.serializers import vehicle_out
from app.utils import http_error, normalize_page, now_local, page_response

router = APIRouter(prefix="/api/vehicles", tags=["vehicles"])


def vehicle_load_options():
    return (selectinload(Vehicle.current_driver), selectinload(Vehicle.device))


def load_vehicle(db: Session, vehicle_id: int) -> Vehicle:
    vehicle = db.scalar(select(Vehicle).options(*vehicle_load_options()).where(Vehicle.id == vehicle_id))
    if vehicle is None:
        raise http_error(404, "Không tìm thấy phương tiện")
    return vehicle


def ensure_unique_plate(db: Session, plate_number: str, exclude_id: Optional[int] = None) -> None:
    query = select(Vehicle.id).where(Vehicle.plate_number == plate_number)
    if exclude_id is not None:
        query = query.where(Vehicle.id != exclude_id)
    if db.scalar(query) is not None:
        raise http_error(409, "Biển số xe đã tồn tại")


def ensure_driver_assignable(db: Session, driver_id: Optional[int], vehicle_id: Optional[int]) -> None:
    if driver_id is None:
        return
    if db.get(Driver, driver_id) is None:
        raise http_error(404, "Không tìm thấy tài xế")
    query = select(Vehicle.id).where(Vehicle.current_driver_id == driver_id)
    if vehicle_id is not None:
        query = query.where(Vehicle.id != vehicle_id)
    if db.scalar(query) is not None:
        raise http_error(409, "Tài xế đã được phân công cho xe khác")


@router.get("")
def list_vehicles(
    q: Optional[str] = None,
    status: Optional[str] = None,
    vehicle_type: Optional[str] = None,
    page: int = Query(1),
    size: int = Query(20),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = select(Vehicle)
    if q and q.strip():
        keyword = f"%{q.strip()}%"
        query = query.where(or_(Vehicle.plate_number.like(keyword), Vehicle.name.like(keyword)))
    if status:
        query = query.where(Vehicle.status == status)
    if vehicle_type:
        query = query.where(Vehicle.vehicle_type == vehicle_type)
    total = count_rows(db, query)
    vehicles = db.scalars(
        query.options(*vehicle_load_options()).order_by(Vehicle.id).offset((page - 1) * size).limit(size)
    ).all()
    reference = now_local()
    return page_response([vehicle_out(vehicle, reference) for vehicle in vehicles], total, page, size)


@router.get("/options")
def vehicle_options(_: User = Depends(require_manager), db: Session = Depends(get_db)):
    vehicles = db.scalars(select(Vehicle).order_by(Vehicle.plate_number)).all()
    return [{"id": vehicle.id, "plate_number": vehicle.plate_number} for vehicle in vehicles]


@router.post("", status_code=201)
def create_vehicle(body: VehicleCreateIn, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    ensure_unique_plate(db, body.plate_number)
    ensure_driver_assignable(db, body.current_driver_id, None)
    vehicle = Vehicle(
        plate_number=body.plate_number,
        name=body.name,
        vehicle_type=body.vehicle_type,
        capacity=body.capacity,
        status=body.status,
        current_driver_id=body.current_driver_id,
        created_at=now_local(),
    )
    db.add(vehicle)
    db.commit()
    return vehicle_out(load_vehicle(db, vehicle.id))


@router.get("/{vehicle_id}")
def get_vehicle(vehicle_id: int, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    return vehicle_out(load_vehicle(db, vehicle_id))


@router.put("/{vehicle_id}")
def update_vehicle(
    vehicle_id: int,
    body: VehicleUpdateIn,
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    vehicle = load_vehicle(db, vehicle_id)
    data = body.model_dump(exclude_unset=True)
    if data.get("plate_number"):
        ensure_unique_plate(db, data["plate_number"], vehicle.id)
    if "current_driver_id" in data:
        ensure_driver_assignable(db, data["current_driver_id"], vehicle.id)
        vehicle.current_driver_id = data["current_driver_id"]
    for field in ("plate_number", "name", "vehicle_type", "status"):
        if data.get(field) is not None:
            setattr(vehicle, field, data[field])
    if "capacity" in data:
        vehicle.capacity = data["capacity"]
    db.commit()
    db.expire_all()
    return vehicle_out(load_vehicle(db, vehicle.id))


@router.delete("/{vehicle_id}", status_code=204)
def delete_vehicle(vehicle_id: int, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    vehicle = load_vehicle(db, vehicle_id)
    if has_related_records(db, Trip.vehicle_id, Event.vehicle_id, vehicle.id):
        raise http_error(
            409,
            "Phương tiện đã có hành trình hoặc sự kiện nên không thể xóa. Hãy chuyển trạng thái sang \"Ngừng hoạt động\".",
        )
    for device in db.scalars(select(Device).where(Device.vehicle_id == vehicle.id)).all():
        device.vehicle_id = None
    db.flush()
    db.delete(vehicle)
    db.commit()
    return Response(status_code=204)
