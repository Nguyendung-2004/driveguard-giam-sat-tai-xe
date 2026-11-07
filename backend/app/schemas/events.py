from typing import Literal

from pydantic import BaseModel

from app.schemas.common import OptionalNote

EventStatusValue = Literal["new", "acknowledged", "resolved", "false_alarm"]


class EventReviewIn(BaseModel):
    status: EventStatusValue
    note: OptionalNote = None


class SettingsUpdateIn(BaseModel):
    values: dict[str, float]
