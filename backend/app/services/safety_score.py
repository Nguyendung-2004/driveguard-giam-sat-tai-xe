from collections import Counter, defaultdict
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Driver, Event, Trip
from app.utils import now_local, period_start
from dgcore.constants import EVENT_TYPES

LEVEL_WEIGHTS = {1: 1, 2: 3, 3: 6}


def compute_penalty(level_counts: dict[int, int]) -> int:
    return sum(LEVEL_WEIGHTS.get(int(level), 0) * int(count) for level, count in level_counts.items())


def compute_safety_score(level_counts: dict[int, int], driving_hours: float, trip_count: int) -> float | None:
    if trip_count <= 0:
        return None
    hours = max(driving_hours, 1.0)
    score = 100.0 - compute_penalty(level_counts) * 10.0 / hours
    return round(min(max(score, 0.0), 100.0), 1)


def trip_hours(started_at: datetime, ended_at: datetime | None, reference: datetime) -> float:
    end = ended_at or reference
    return max((end - started_at).total_seconds(), 0.0) / 3600.0


def empty_summary() -> dict:
    return {
        "trips": 0,
        "driving_hours": 0.0,
        "events": 0,
        "level3": 0,
        "safety_score": None,
        "top_event_type": None,
        "top_event_label": None,
    }


def drivers_summary(
    db: Session,
    driver_ids: list[int] | None = None,
    days: int = 30,
    reference: datetime | None = None,
) -> dict[int, dict]:
    reference = reference or now_local()
    start = period_start(days, reference)

    trip_query = select(Trip.driver_id, Trip.started_at, Trip.ended_at).where(Trip.started_at >= start)
    event_query = select(Event.driver_id, Event.level, Event.status, Event.event_type).where(
        Event.started_at >= start, Event.driver_id.is_not(None)
    )
    if driver_ids is not None:
        if not driver_ids:
            return {}
        trip_query = trip_query.where(Trip.driver_id.in_(driver_ids))
        event_query = event_query.where(Event.driver_id.in_(driver_ids))

    trip_counts: Counter = Counter()
    hours: defaultdict = defaultdict(float)
    for driver_id, started_at, ended_at in db.execute(trip_query).all():
        trip_counts[driver_id] += 1
        hours[driver_id] += trip_hours(started_at, ended_at, reference)

    event_counts: Counter = Counter()
    level3_counts: Counter = Counter()
    penalty_levels: defaultdict = defaultdict(Counter)
    type_counts: defaultdict = defaultdict(Counter)
    for driver_id, level, status, event_type in db.execute(event_query).all():
        event_counts[driver_id] += 1
        type_counts[driver_id][event_type] += 1
        if int(level) == 3:
            level3_counts[driver_id] += 1
        if status != "false_alarm":
            penalty_levels[driver_id][int(level)] += 1

    ids = driver_ids if driver_ids is not None else list(set(trip_counts) | set(event_counts))
    result: dict[int, dict] = {}
    for driver_id in ids:
        summary = empty_summary()
        summary["trips"] = trip_counts.get(driver_id, 0)
        summary["driving_hours"] = round(hours.get(driver_id, 0.0), 1)
        summary["events"] = event_counts.get(driver_id, 0)
        summary["level3"] = level3_counts.get(driver_id, 0)
        summary["safety_score"] = compute_safety_score(
            penalty_levels.get(driver_id, {}), hours.get(driver_id, 0.0), summary["trips"]
        )
        if type_counts.get(driver_id):
            top_type = sorted(type_counts[driver_id].items(), key=lambda item: (-item[1], item[0]))[0][0]
            summary["top_event_type"] = top_type
            summary["top_event_label"] = EVENT_TYPES[top_type]
        result[driver_id] = summary
    return result


def driver_summary(db: Session, driver_id: int, days: int = 30, reference: datetime | None = None) -> dict:
    return drivers_summary(db, [driver_id], days, reference).get(driver_id, empty_summary())


def by_type_list(counter: Counter) -> list[dict]:
    return [
        {"event_type": event_type, "label": label, "count": int(counter.get(event_type, 0))}
        for event_type, label in EVENT_TYPES.items()
    ]


def by_day_list(events: list[tuple[datetime, int]], days: int, reference: datetime) -> list[dict]:
    today = reference.date()
    buckets = {}
    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        buckets[day] = {"date": day.isoformat(), "count": 0, "level1": 0, "level2": 0, "level3": 0}
    for started_at, level in events:
        bucket = buckets.get(started_at.date())
        if bucket is None:
            continue
        bucket["count"] += 1
        bucket[f"level{int(level)}"] += 1
    return list(buckets.values())


def driver_stats_detail(db: Session, driver: Driver, days: int = 30) -> dict:
    reference = now_local()
    summary = driver_summary(db, driver.id, days, reference)
    start = period_start(days, reference)
    rows = db.execute(
        select(Event.started_at, Event.level, Event.event_type).where(
            Event.driver_id == driver.id, Event.started_at >= start
        )
    ).all()

    by_level = {"1": 0, "2": 0, "3": 0}
    type_counter: Counter = Counter()
    hour_counter: Counter = Counter()
    for started_at, level, event_type in rows:
        by_level[str(int(level))] += 1
        type_counter[event_type] += 1
        hour_counter[started_at.hour] += 1

    return {
        "driver": {"id": driver.id, "full_name": driver.full_name},
        "days": days,
        "trips": summary["trips"],
        "driving_hours": summary["driving_hours"],
        "events": summary["events"],
        "safety_score": summary["safety_score"],
        "by_level": by_level,
        "by_type": by_type_list(type_counter),
        "by_day": by_day_list([(row[0], row[1]) for row in rows], days, reference),
        "by_hour": [{"hour": hour, "count": int(hour_counter.get(hour, 0))} for hour in range(24)],
    }
