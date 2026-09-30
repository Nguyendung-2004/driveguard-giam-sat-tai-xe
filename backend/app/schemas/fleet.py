from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, StringConstraints

from app.schemas.common import OptionalPhone, OptionalText40, RequiredName

DriverStatusValue = Literal["active", "suspended", "inactive"]
VehicleStatusValue = Literal["active", "maintenance", "inactive"]
VehicleTypeValue = Literal["bus", "truck", "container", "van"]

LicenseNumber = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)]
LicenseClass = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10)]
PlateNumber = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20)]
DeviceCode = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class DriverCreateIn(BaseModel):
    full_name: RequiredName
    license_number: LicenseNumber
    license_class: LicenseClass
    phone: OptionalPhone = None
    date_of_birth: Optional[date] = None
    hire_date: Optional[date] = None
    status: DriverStatusValue = "active"
    create_account: bool = False
    email: Optional[str] = None
    password: Optional[str] = None


class DriverUpdateIn(BaseModel):
    full_name: Optional[RequiredName] = None
    license_number: Optional[LicenseNumber] = None
    license_class: Optional[LicenseClass] = None
    phone: OptionalPhone = None
    date_of_birth: Optional[date] = None
    hire_date: Optional[date] = None
    status: Optional[DriverStatusValue] = None


class VehicleCreateIn(BaseModel):
    plate_number: PlateNumber
    name: RequiredName
    vehicle_type: VehicleTypeValue
    capacity: OptionalText40 = None
    status: VehicleStatusValue = "active"
    current_driver_id: Optional[int] = None


class VehicleUpdateIn(BaseModel):
    plate_number: Optional[PlateNumber] = None
    name: Optional[RequiredName] = None
    vehicle_type: Optional[VehicleTypeValue] = None
    capacity: OptionalText40 = None
    status: Optional[VehicleStatusValue] = None
    current_driver_id: Optional[int] = None


class DeviceCreateIn(BaseModel):
    device_code: DeviceCode
    name: RequiredName
    vehicle_id: Optional[int] = None
    is_enabled: bool = True


class DeviceUpdateIn(BaseModel):
    name: Optional[RequiredName] = None
    vehicle_id: Optional[int] = None
    is_enabled: Optional[bool] = None
