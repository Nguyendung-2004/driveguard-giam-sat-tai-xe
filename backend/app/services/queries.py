from datetime import date, timedelta

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, selectinload

from app.models import Event, Trip
from app.utils import day_start


def event_load_options():
    return (
        selectinload(Event.driver),
        selectinload(Event.vehicle),
        selectinload(Event.reviewer),
    )


def trip_load_options():
    return (selectinload(Trip.driver), selectinload(Trip.vehicle))


def count_rows(db: Session, query: Select) -> int:
    return int(db.scalar(select(func.count()).select_from(query.order_by(None).subquery())) or 0)


def filter_events(
    query: Select,
    event_type: str | None = None,
    level: int | None = None,
    status: str | None = None,
    driver_id: int | None = None,
    vehicle_id: int | None = None,
    trip_id: int | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> Select:
    if event_type:
        query = query.where(Event.event_type == event_type)
    if level is not None:
        query = query.where(Event.level == level)
    if status:
        query = query.where(Event.status == status)
    if driver_id is not None:
        query = query.where(Event.driver_id == driver_id)
    if vehicle_id is not None:
        query = query.where(Event.vehicle_id == vehicle_id)
    if trip_id is not None:
        query = query.where(Event.trip_id == trip_id)
    if date_from is not None:
        query = query.where(Event.started_at >= day_start(date_from))
    if date_to is not None:
        query = query.where(Event.started_at < day_start(date_to + timedelta(days=1)))
    return query


def filter_trips(
    query: Select,
    driver_id: int | None = None,
    vehicle_id: int | None = None,
    status: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> Select:
    if driver_id is not None:
        query = query.where(Trip.driver_id == driver_id)
    if vehicle_id is not None:
        query = query.where(Trip.vehicle_id == vehicle_id)
    if status:
        query = query.where(Trip.status == status)
    if date_from is not None:
        query = query.where(Trip.started_at >= day_start(date_from))
    if date_to is not None:
        query = query.where(Trip.started_at < day_start(date_to + timedelta(days=1)))
    return query


def events_page(db: Session, query: Select, page: int, size: int) -> tuple[list[Event], int]:
    total = count_rows(db, query)
    items = db.scalars(
        query.options(*event_load_options())
        .order_by(Event.started_at.desc(), Event.id.desc())
        .offset((page - 1) * size)
        .limit(size)
    ).all()
    return list(items), total


def trips_page(db: Session, query: Select, page: int, size: int) -> tuple[list[Trip], int]:
    total = count_rows(db, query)
    items = db.scalars(
        query.options(*trip_load_options())
        .order_by(Trip.started_at.desc(), Trip.id.desc())
        .offset((page - 1) * size)
        .limit(size)
    ).all()
    return list(items), total


def load_event(db: Session, event_id: int) -> Event | None:
    return db.scalar(select(Event).options(*event_load_options()).where(Event.id == event_id))


def load_trip(db: Session, trip_id: int) -> Trip | None:
    return db.scalar(select(Trip).options(*trip_load_options()).where(Trip.id == trip_id))


def has_related_records(db: Session, trip_column, event_column, value: int) -> bool:
    trip_exists = db.scalar(select(Trip.id).where(trip_column == value).limit(1))
    if trip_exists is not None:
        return True
    event_exists = db.scalar(select(Event.id).where(event_column == value).limit(1))
    return event_exists is not None
