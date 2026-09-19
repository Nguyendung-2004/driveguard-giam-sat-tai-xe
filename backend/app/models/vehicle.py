from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.utils import now_local

if TYPE_CHECKING:
    from app.models.device import Device
    from app.models.driver import Driver


class Vehicle(Base):
    __tablename__ = "vehicles"
    __table_args__ = {"mysql_charset": "utf8mb4", "mysql_collate": "utf8mb4_unicode_ci"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plate_number: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    vehicle_type: Mapped[str] = mapped_column(
        Enum("bus", "truck", "container", "van", name="vehicle_type"), nullable=False
    )
    capacity: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("active", "maintenance", "inactive", name="vehicle_status"),
        nullable=False,
        default="active",
        server_default="active",
    )
    current_driver_id: Mapped[Optional[int]] = mapped_column(ForeignKey("drivers.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_local)

    current_driver: Mapped[Optional["Driver"]] = relationship(back_populates="vehicle")
    device: Mapped[Optional["Device"]] = relationship(back_populates="vehicle", uselist=False)
