from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import MSG_FORBIDDEN, driver_id_of, get_current_user, require_manager
from app.models import Event, Trip, User
from app.services.queries import event_load_options, filter_trips, load_trip, trips_page
from app.services.serializers import event_out, single_trip_out, trips_out
from app.utils import http_error, normalize_page, page_response

router = APIRouter(prefix="/api/trips", tags=["trips"])


@router.get("")
def list_trips(
    driver_id: Optional[int] = None,
    vehicle_id: Optional[int] = None,
    status: Optional[str] = None,
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
    page: int = Query(1),
    size: int = Query(20),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = filter_trips(select(Trip), driver_id, vehicle_id, status, date_from, date_to)
    trips, total = trips_page(db, query, page, size)
    return page_response(trips_out(db, trips), total, page, size)


def ensure_trip_access(db: Session, user: User, owner_driver_id: Optional[int]) -> None:
    if user.role in ("admin", "manager"):
        return
    own_driver_id = driver_id_of(db, user)
    if own_driver_id is None or own_driver_id != owner_driver_id:
        raise http_error(403, MSG_FORBIDDEN)


@router.get("/{trip_id}")
def get_trip(trip_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    trip = load_trip(db, trip_id)
    if trip is None:
        raise http_error(404, "Không tìm thấy hành trình")
    ensure_trip_access(db, user, trip.driver_id)
    events = db.scalars(
        select(Event)
        .options(*event_load_options())
        .where(Event.trip_id == trip.id)
        .order_by(Event.started_at.asc(), Event.id.asc())
    ).all()
    data = single_trip_out(db, trip)
    data["events"] = [event_out(event) for event in events]
    return data
