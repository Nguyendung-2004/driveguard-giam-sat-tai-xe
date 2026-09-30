from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import require_manager
from app.models import Event, Trip, User, Vehicle
from app.services.live_hub import hub
from app.services.queries import event_load_options
from app.services.serializers import device_status, driver_ref, event_out
from app.utils import day_start, iso, now_local

router = APIRouter(prefix="/api/live", tags=["live"])


@router.get("/fleet")
def fleet(_: User = Depends(require_manager), db: Session = Depends(get_db)):
    reference = now_local()
    vehicles = db.scalars(
        select(Vehicle)
        .options(selectinload(Vehicle.device), selectinload(Vehicle.current_driver))
        .order_by(Vehicle.id)
    ).all()

    ongoing: dict[int, Trip] = {}
    for trip in db.scalars(
        select(Trip).where(Trip.status == "ongoing").order_by(Trip.started_at.desc(), Trip.id.desc())
    ).all():
        ongoing.setdefault(trip.vehicle_id, trip)

    today_counts = dict(
        db.execute(
            select(Event.vehicle_id, func.count(Event.id))
            .where(Event.started_at >= day_start(reference.date()), Event.vehicle_id.is_not(None))
            .group_by(Event.vehicle_id)
        ).all()
    )

    result = []
    for vehicle in vehicles:
        device = vehicle.device
        status = device_status(device, reference) if device is not None else None
        trip = ongoing.get(vehicle.id)
        last_event = db.scalar(
            select(Event)
            .options(*event_load_options())
            .where(Event.vehicle_id == vehicle.id)
            .order_by(Event.started_at.desc(), Event.id.desc())
            .limit(1)
        )
        result.append(
            {
                "vehicle": {"id": vehicle.id, "plate_number": vehicle.plate_number, "name": vehicle.name},
                "driver": driver_ref(trip.driver if trip is not None else vehicle.current_driver),
                "device": (
                    {
                        "id": device.id,
                        "device_code": device.device_code,
                        "status": status,
                        "last_seen_at": iso(device.last_seen_at),
                    }
                    if device is not None
                    else None
                ),
                "trip": {"id": trip.id, "started_at": iso(trip.started_at)} if trip is not None else None,
                "telemetry": hub.get_telemetry(device.id) if device is not None and status == "online" else None,
                "last_event": event_out(last_event) if last_event is not None else None,
                "events_today": int(today_counts.get(vehicle.id, 0)),
            }
        )
    return result
