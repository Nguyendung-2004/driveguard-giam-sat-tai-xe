from typing import Literal, Optional

from pydantic import BaseModel

from app.schemas.common import OptionalPhone, RequiredName

RoleValue = Literal["admin", "manager", "driver"]


class UserCreateIn(BaseModel):
    full_name: RequiredName
    email: str
    password: str
    phone: OptionalPhone = None
    role: RoleValue
    driver_id: Optional[int] = None


class UserUpdateIn(BaseModel):
    full_name: Optional[RequiredName] = None
    phone: OptionalPhone = None
    role: Optional[RoleValue] = None
    driver_id: Optional[int] = None


class UserStatusIn(BaseModel):
    is_active: bool
