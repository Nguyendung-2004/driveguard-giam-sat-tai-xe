from collections.abc import Callable

from fastapi import Depends, Header
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Device, Driver, User
from app.security import decode_access_token, hash_device_key
from app.utils import http_error, now_local

MSG_UNAUTHORIZED = "Chưa đăng nhập hoặc phiên đăng nhập đã hết hạn"
MSG_LOCKED = "Tài khoản đã bị khóa"
MSG_FORBIDDEN = "Bạn không có quyền thực hiện thao tác này"
MSG_DEVICE_KEY = "Khóa thiết bị không hợp lệ"
MSG_NOT_LINKED = "Tài khoản chưa được liên kết hồ sơ tài xế"

bearer_scheme = HTTPBearer(auto_error=False)


def resolve_user_from_token(db: Session, token: str | None) -> User | None:
    if not token:
        return None
    user_id = decode_access_token(token)
    if user_id is None:
        return None
    return db.get(User, user_id)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise http_error(401, MSG_UNAUTHORIZED)
    user = resolve_user_from_token(db, credentials.credentials)
    if user is None:
        raise http_error(401, MSG_UNAUTHORIZED)
    if not user.is_active:
        raise http_error(401, MSG_LOCKED)
    return user


def require_roles(*roles: str) -> Callable[..., User]:
    allowed = set(roles)

    def dependency(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed:
            raise http_error(403, MSG_FORBIDDEN)
        return user

    return dependency


require_admin = require_roles("admin")
require_manager = require_roles("admin", "manager")
require_driver = require_roles("driver")


def get_current_driver_profile(
    user: User = Depends(require_driver),
    db: Session = Depends(get_db),
) -> Driver:
    driver = db.scalar(select(Driver).where(Driver.user_id == user.id))
    if driver is None:
        raise http_error(404, MSG_NOT_LINKED)
    return driver


def driver_id_of(db: Session, user: User) -> int | None:
    return db.scalar(select(Driver.id).where(Driver.user_id == user.id))


def get_current_device(
    x_device_key: str | None = Header(default=None, alias="X-Device-Key"),
    db: Session = Depends(get_db),
) -> Device:
    if not x_device_key:
        raise http_error(401, MSG_DEVICE_KEY)
    device = db.scalar(select(Device).where(Device.api_key_hash == hash_device_key(x_device_key.strip())))
    if device is None or not device.is_enabled:
        raise http_error(401, MSG_DEVICE_KEY)
    device.last_seen_at = now_local()
    db.commit()
    return device
