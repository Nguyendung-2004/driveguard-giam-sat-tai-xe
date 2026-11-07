from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import get_current_driver_profile
from app.models import Driver, Event, Trip
from app.services.queries import event_load_options, events_page, filter_events, trips_page
from app.services.safety_score import driver_stats_detail, driver_summary
from app.services.serializers import driver_out, event_out, trips_out
from app.utils import normalize_page, page_response

router = APIRouter(prefix="/api/me", tags=["me"])


@router.get("/summary")
def my_summary(driver: Driver = Depends(get_current_driver_profile), db: Session = Depends(get_db)):
    profile = db.scalar(
        select(Driver)
        .options(selectinload(Driver.user), selectinload(Driver.vehicle))
        .where(Driver.id == driver.id)
    )
    data = driver_stats_detail(db, profile, 30)
    data["driver"] = driver_out(profile, driver_summary(db, profile.id))
    recent = db.scalars(
        select(Event)
        .options(*event_load_options())
        .where(Event.driver_id == profile.id)
        .order_by(Event.started_at.desc(), Event.id.desc())
        .limit(5)
    ).all()
    data["recent_events"] = [event_out(event) for event in recent]
    return data


@router.get("/trips")
def my_trips(
    page: int = Query(1),
    size: int = Query(20),
    driver: Driver = Depends(get_current_driver_profile),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    trips, total = trips_page(db, select(Trip).where(Trip.driver_id == driver.id), page, size)
    return page_response(trips_out(db, trips), total, page, size)


@router.get("/events")
def my_events(
    event_type: Optional[str] = None,
    level: Optional[int] = None,
    page: int = Query(1),
    size: int = Query(20),
    driver: Driver = Depends(get_current_driver_profile),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = filter_events(select(Event).where(Event.driver_id == driver.id), event_type, level)
    events, total = events_page(db, query, page, size)
    return page_response([event_out(event) for event in events], total, page, size)
