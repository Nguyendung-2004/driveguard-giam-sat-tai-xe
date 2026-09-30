from typing import Optional

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import require_manager
from app.models import Driver, Event, Trip, User, Vehicle
from app.schemas.fleet import DriverCreateIn, DriverUpdateIn
from app.security import hash_password
from app.services.queries import count_rows, has_related_records
from app.services.safety_score import driver_stats_detail, driver_summary, drivers_summary, empty_summary
from app.services.serializers import driver_out
from app.utils import ensure_password, http_error, normalize_email, normalize_page, now_local, page_response

router = APIRouter(prefix="/api/drivers", tags=["drivers"])


def driver_load_options():
    return (selectinload(Driver.user), selectinload(Driver.vehicle))


def load_driver(db: Session, driver_id: int) -> Driver:
    driver = db.scalar(select(Driver).options(*driver_load_options()).where(Driver.id == driver_id))
    if driver is None:
        raise http_error(404, "Không tìm thấy tài xế")
    return driver


def serialize_driver(db: Session, driver: Driver) -> dict:
    return driver_out(driver, driver_summary(db, driver.id))


def ensure_unique_license(db: Session, license_number: str, exclude_id: Optional[int] = None) -> None:
    query = select(Driver.id).where(Driver.license_number == license_number)
    if exclude_id is not None:
        query = query.where(Driver.id != exclude_id)
    if db.scalar(query) is not None:
        raise http_error(409, "Số giấy phép lái xe đã tồn tại")


@router.get("")
def list_drivers(
    q: Optional[str] = None,
    status: Optional[str] = None,
    page: int = Query(1),
    size: int = Query(20),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = select(Driver)
    if q and q.strip():
        keyword = f"%{q.strip()}%"
        query = query.where(
            or_(Driver.full_name.like(keyword), Driver.license_number.like(keyword), Driver.phone.like(keyword))
        )
    if status:
        query = query.where(Driver.status == status)
    total = count_rows(db, query)
    drivers = db.scalars(
        query.options(*driver_load_options()).order_by(Driver.id).offset((page - 1) * size).limit(size)
    ).all()
    summaries = drivers_summary(db, [driver.id for driver in drivers])
    items = [driver_out(driver, summaries.get(driver.id, empty_summary())) for driver in drivers]
    return page_response(items, total, page, size)


@router.get("/options")
def driver_options(_: User = Depends(require_manager), db: Session = Depends(get_db)):
    drivers = db.scalars(select(Driver).where(Driver.status == "active").order_by(Driver.full_name)).all()
    return [{"id": driver.id, "full_name": driver.full_name} for driver in drivers]


@router.post("", status_code=201)
def create_driver(body: DriverCreateIn, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    ensure_unique_license(db, body.license_number)
    timestamp = now_local()
    driver = Driver(
        full_name=body.full_name,
        license_number=body.license_number,
        license_class=body.license_class,
        phone=body.phone,
        date_of_birth=body.date_of_birth,
        hire_date=body.hire_date,
        status=body.status,
        created_at=timestamp,
    )
    if body.create_account:
        email = normalize_email(body.email)
        ensure_password(body.password)
        if db.scalar(select(User.id).where(User.email == email)) is not None:
            raise http_error(409, "Email đã được sử dụng")
        user = User(
            full_name=body.full_name,
            email=email,
            password_hash=hash_password(body.password),
            phone=body.phone,
            role="driver",
            is_active=True,
            created_at=timestamp,
            updated_at=timestamp,
        )
        db.add(user)
        db.flush()
        driver.user_id = user.id
    db.add(driver)
    db.commit()
    return serialize_driver(db, load_driver(db, driver.id))


@router.get("/{driver_id}")
def get_driver(driver_id: int, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    return serialize_driver(db, load_driver(db, driver_id))


@router.put("/{driver_id}")
def update_driver(
    driver_id: int,
    body: DriverUpdateIn,
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    driver = load_driver(db, driver_id)
    data = body.model_dump(exclude_unset=True)
    if data.get("license_number"):
        ensure_unique_license(db, data["license_number"], driver.id)
    for field in ("full_name", "license_number", "license_class", "status"):
        if data.get(field) is not None:
            setattr(driver, field, data[field])
    for field in ("phone", "date_of_birth", "hire_date"):
        if field in data:
            setattr(driver, field, data[field])
    if driver.user is not None:
        if data.get("full_name"):
            driver.user.full_name = data["full_name"]
        if "phone" in data:
            driver.user.phone = data["phone"]
        driver.user.updated_at = now_local()
    db.commit()
    return serialize_driver(db, load_driver(db, driver.id))


@router.delete("/{driver_id}", status_code=204)
def delete_driver(driver_id: int, _: User = Depends(require_manager), db: Session = Depends(get_db)):
    driver = load_driver(db, driver_id)
    if has_related_records(db, Trip.driver_id, Event.driver_id, driver.id):
        raise http_error(
            409,
            "Tài xế đã có hành trình hoặc sự kiện nên không thể xóa. Hãy chuyển trạng thái sang \"Nghỉ việc\".",
        )
    for vehicle in db.scalars(select(Vehicle).where(Vehicle.current_driver_id == driver.id)).all():
        vehicle.current_driver_id = None
    db.flush()
    db.delete(driver)
    db.commit()
    return Response(status_code=204)


@router.get("/{driver_id}/stats")
def get_driver_stats(
    driver_id: int,
    days: int = Query(30, ge=1, le=365),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    driver = load_driver(db, driver_id)
    return driver_stats_detail(db, driver, days)
