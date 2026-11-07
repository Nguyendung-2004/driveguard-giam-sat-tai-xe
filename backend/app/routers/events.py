from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import MSG_FORBIDDEN, driver_id_of, get_current_user, require_manager
from app.models import Event, User
from app.schemas.events import EventReviewIn
from app.services.queries import events_page, filter_events, load_event
from app.services.serializers import event_out
from app.utils import http_error, normalize_page, now_local, page_response

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("")
def list_events(
    event_type: Optional[str] = None,
    level: Optional[int] = None,
    status: Optional[str] = None,
    driver_id: Optional[int] = None,
    vehicle_id: Optional[int] = None,
    trip_id: Optional[int] = None,
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
    page: int = Query(1),
    size: int = Query(20),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = filter_events(
        select(Event), event_type, level, status, driver_id, vehicle_id, trip_id, date_from, date_to
    )
    events, total = events_page(db, query, page, size)
    return page_response([event_out(event) for event in events], total, page, size)


@router.get("/{event_id}")
def get_event(event_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    event = load_event(db, event_id)
    if event is None:
        raise http_error(404, "Không tìm thấy sự kiện")
    if user.role not in ("admin", "manager"):
        own_driver_id = driver_id_of(db, user)
        if own_driver_id is None or own_driver_id != event.driver_id:
            raise http_error(403, MSG_FORBIDDEN)
    return event_out(event)


@router.patch("/{event_id}/review")
def review_event(
    event_id: int,
    body: EventReviewIn,
    user: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    event = load_event(db, event_id)
    if event is None:
        raise http_error(404, "Không tìm thấy sự kiện")
    event.status = body.status
    event.note = body.note
    event.reviewed_by = user.id
    event.reviewed_at = now_local()
    db.commit()
    db.expire_all()
    return event_out(load_event(db, event_id))
