from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import JSON, DateTime, Enum, Float, ForeignKey, Integer, String
from sqlalchemy.dialects.mysql import TINYINT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.utils import now_local
from dgcore.constants import EVENT_STATUSES, EVENT_TYPES

if TYPE_CHECKING:
    from app.models.driver import Driver
    from app.models.user import User
    from app.models.vehicle import Vehicle


class Event(Base):
    __tablename__ = "events"
    __table_args__ = {"mysql_charset": "utf8mb4", "mysql_collate": "utf8mb4_unicode_ci"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_event_id: Mapped[Optional[str]] = mapped_column(String(64), unique=True, nullable=True)
    trip_id: Mapped[Optional[int]] = mapped_column(ForeignKey("trips.id"), nullable=True)
    driver_id: Mapped[Optional[int]] = mapped_column(ForeignKey("drivers.id"), nullable=True)
    vehicle_id: Mapped[Optional[int]] = mapped_column(ForeignKey("vehicles.id"), nullable=True)
    device_id: Mapped[Optional[int]] = mapped_column(ForeignKey("devices.id"), nullable=True)
    event_type: Mapped[str] = mapped_column(
        Enum(*EVENT_TYPES.keys(), name="event_type"), nullable=False, index=True
    )
    level: Mapped[int] = mapped_column(TINYINT, nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    snapshot_path: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    metrics: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(
        Enum(*EVENT_STATUSES.keys(), name="event_status"),
        nullable=False,
        default="new",
        server_default="new",
    )
    note: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    reviewed_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_local)

    driver: Mapped[Optional["Driver"]] = relationship()
    vehicle: Mapped[Optional["Vehicle"]] = relationship()
    reviewer: Mapped[Optional["User"]] = relationship()
