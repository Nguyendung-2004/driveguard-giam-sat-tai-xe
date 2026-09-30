from collections import Counter, defaultdict
from datetime import timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import require_manager
from app.models import Device, Driver, Event, Trip, User, Vehicle
from app.services.queries import event_load_options
from app.services.safety_score import by_day_list, by_type_list, drivers_summary
from app.services.serializers import device_status, driver_ref, event_out, vehicle_ref
from app.utils import day_start, iso, now_local, period_start
from dgcore.constants import EVENT_STATUSES

router = APIRouter(prefix="/api/stats", tags=["stats"])

WEEKDAY_LABELS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]


def risk_sort_key(item: dict):
    score = item["safety_score"]
    return (score is None, score if score is not None else 0.0, -item["events"])


def count_of(db: Session, query) -> int:
    return int(db.scalar(query) or 0)


@router.get("/overview")
def overview(_: User = Depends(require_manager), db: Session = Depends(get_db)):
    reference = now_local()
    today_start = day_start(reference.date())

    vehicles = db.scalars(
        select(Vehicle)
        .options(selectinload(Vehicle.device), selectinload(Vehicle.current_driver))
        .order_by(Vehicle.id)
    ).all()
    vehicles_online = sum(
        1 for vehicle in vehicles if vehicle.device is not None and device_status(vehicle.device, reference) == "online"
    )

    day_rows = db.execute(
        select(Event.started_at, Event.level).where(Event.started_at >= period_start(14, reference))
    ).all()
    type_rows = db.execute(
        select(Event.event_type, func.count(Event.id))
        .where(Event.started_at >= period_start(7, reference))
        .group_by(Event.event_type)
    ).all()

    drivers = db.scalars(select(Driver).order_by(Driver.id)).all()
    summaries = drivers_summary(db, [driver.id for driver in drivers], 30, reference)
    risk_items = [
        {"driver": driver_ref(driver), "events": summaries[driver.id]["events"], "safety_score": summaries[driver.id]["safety_score"]}
        for driver in drivers
        if summaries[driver.id]["safety_score"] is not None
    ]
    risk_items.sort(key=risk_sort_key)

    recent_events = db.scalars(
        select(Event).options(*event_load_options()).order_by(Event.started_at.desc(), Event.id.desc()).limit(8)
    ).all()

    tape_rows = db.execute(
        select(Event.id, Event.vehicle_id, Event.event_type, Event.level, Event.started_at)
        .where(Event.started_at >= reference - timedelta(hours=24), Event.vehicle_id.is_not(None))
        .order_by(Event.started_at.asc(), Event.id.asc())
    ).all()
    tapes: defaultdict = defaultdict(list)
    for event_id, vehicle_id, event_type, level, started_at in tape_rows:
        tapes[vehicle_id].append(
            {"id": event_id, "event_type": event_type, "level": int(level), "started_at": iso(started_at)}
        )

    return {
        "vehicles_total": len(vehicles),
        "vehicles_online": vehicles_online,
        "drivers_total": count_of(db, select(func.count(Driver.id))),
        "devices_total": count_of(db, select(func.count(Device.id))),
        "trips_ongoing": count_of(db, select(func.count(Trip.id)).where(Trip.status == "ongoing")),
        "events_today": count_of(db, select(func.count(Event.id)).where(Event.started_at >= today_start)),
        "events_level3_today": count_of(
            db, select(func.count(Event.id)).where(Event.started_at >= today_start, Event.level == 3)
        ),
        "events_new": count_of(db, select(func.count(Event.id)).where(Event.status == "new")),
        "events_by_day": by_day_list([(row[0], row[1]) for row in day_rows], 14, reference),
        "events_by_type_7d": by_type_list(Counter({event_type: count for event_type, count in type_rows})),
        "top_risk_drivers": risk_items[:5],
        "recent_events": [event_out(event) for event in recent_events],
        "vehicle_tapes": [
            {
                "vehicle": vehicle_ref(vehicle),
                "driver": driver_ref(vehicle.current_driver),
                "events": tapes.get(vehicle.id, []),
            }
            for vehicle in vehicles
        ],
    }


@router.get("/behavior")
def behavior(
    days: int = Query(30, ge=1, le=365),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    reference = now_local()
    rows = db.execute(
        select(Event.started_at, Event.level, Event.event_type, Event.status).where(
            Event.started_at >= period_start(days, reference)
        )
    ).all()

    type_counter: Counter = Counter()
    by_hour = [{"hour": hour, "count": 0, "level1": 0, "level2": 0, "level3": 0} for hour in range(24)]
    by_weekday = [{"weekday": index, "label": label, "count": 0} for index, label in enumerate(WEEKDAY_LABELS)]
    by_level = {"1": 0, "2": 0, "3": 0}
    status_breakdown = {status: 0 for status in EVENT_STATUSES}

    for started_at, level, event_type, status in rows:
        level = int(level)
        type_counter[event_type] += 1
        hour_bucket = by_hour[started_at.hour]
        hour_bucket["count"] += 1
        hour_bucket[f"level{level}"] += 1
        by_weekday[started_at.weekday()]["count"] += 1
        by_level[str(level)] += 1
        if status in status_breakdown:
            status_breakdown[status] += 1

    return {
        "days": days,
        "by_type": by_type_list(type_counter),
        "by_hour": by_hour,
        "by_weekday": by_weekday,
        "by_level": by_level,
        "status_breakdown": status_breakdown,
    }


@router.get("/drivers")
def drivers_ranking(
    days: int = Query(30, ge=1, le=365),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    drivers = db.scalars(select(Driver).order_by(Driver.id)).all()
    summaries = drivers_summary(db, [driver.id for driver in drivers], days)
    items = []
    for driver in drivers:
        summary = summaries[driver.id]
        items.append(
            {
                "driver": driver_ref(driver),
                "trips": summary["trips"],
                "driving_hours": summary["driving_hours"],
                "events": summary["events"],
                "level3": summary["level3"],
                "safety_score": summary["safety_score"],
                "top_event_type": summary["top_event_type"],
                "top_event_label": summary["top_event_label"],
            }
        )
    items.sort(key=risk_sort_key)
    return items
