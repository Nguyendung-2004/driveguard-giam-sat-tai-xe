import re
from datetime import date, datetime, time, timedelta

from fastapi import HTTPException


def now_local() -> datetime:
    return datetime.now().replace(microsecond=0)


def iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.replace(microsecond=0).isoformat()


def iso_date(value: date | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def to_local_naive(value: datetime) -> datetime:
    if value.tzinfo is not None:
        value = value.astimezone().replace(tzinfo=None)
    return value.replace(microsecond=0)


def period_start(days: int, reference: datetime | None = None) -> datetime:
    today = (reference or now_local()).date()
    return datetime.combine(today - timedelta(days=days - 1), time.min)


def day_start(value: date) -> datetime:
    return datetime.combine(value, time.min)


def normalize_page(page: int, size: int) -> tuple[int, int]:
    page = max(page, 1)
    size = min(max(size, 1), 100)
    return page, size


def page_response(items: list, total: int, page: int, size: int) -> dict:
    return {"items": items, "total": total, "page": page, "size": size}


def http_error(status_code: int, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail=message)


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(raw: str | None) -> str:
    email = (raw or "").strip().lower()
    if not email or len(email) > 160 or not EMAIL_PATTERN.match(email):
        raise http_error(400, "Email không hợp lệ")
    return email


def ensure_password(password: str | None, message: str = "Mật khẩu phải có ít nhất 6 ký tự") -> str:
    if password is None or len(password) < 6:
        raise http_error(400, message)
    if len(password.encode("utf-8")) > 72:
        raise http_error(400, "Mật khẩu không được dài quá 72 ký tự")
    return password
