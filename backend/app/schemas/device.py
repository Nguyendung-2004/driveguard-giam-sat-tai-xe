from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from dgcore.constants import EVENT_TYPES, TELEMETRY_STATES


class TripStartIn(BaseModel):
    driver_id: Optional[int] = None


class HeartbeatIn(BaseModel):
    trip_id: Optional[int] = None
    state: str = "normal"
    active_alerts: list[dict[str, Any]] = Field(default_factory=list)
    face_detected: Optional[bool] = None
    ear: Optional[float] = None
    mar: Optional[float] = None
    perclos: Optional[float] = None
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    fps: Optional[float] = None
    latency_ms: Optional[float] = None
    model_version: Optional[str] = Field(default=None, max_length=40)
    captured_at: Optional[datetime] = None

    @field_validator("state")
    @classmethod
    def validate_state(cls, value: str) -> str:
        if value not in TELEMETRY_STATES:
            raise ValueError("Trạng thái giám sát không hợp lệ")
        return value


class EventPayloadIn(BaseModel):
    client_event_id: Optional[str] = Field(default=None, max_length=64)
    trip_id: Optional[int] = None
    event_type: str
    level: int = Field(ge=1, le=3)
    confidence: float = 0.0
    duration_seconds: float = Field(default=0.0, ge=0)
    started_at: Optional[datetime] = None
    metrics: Optional[dict[str, Any]] = None

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, value: str) -> str:
        if value not in EVENT_TYPES:
            raise ValueError("Loại sự kiện không hợp lệ")
        return value

    @field_validator("confidence", mode="after")
    @classmethod
    def clamp_confidence(cls, value: float) -> float:
        return min(max(float(value), 0.0), 1.0)

    @field_validator("client_event_id", mode="before")
    @classmethod
    def blank_client_event_id(cls, value):
        if isinstance(value, str) and value.strip() == "":
            return None
        return value
