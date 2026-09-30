import math

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import require_admin
from app.models import Setting, User
from app.schemas.events import SettingsUpdateIn
from app.services.settings_store import ensure_default_settings, list_settings
from app.utils import http_error, now_local
from dgcore.constants import DEFAULT_SETTINGS

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("")
def get_settings(_: User = Depends(require_admin), db: Session = Depends(get_db)):
    return list_settings(db)


@router.put("")
def update_settings(body: SettingsUpdateIn, _: User = Depends(require_admin), db: Session = Depends(get_db)):
    for key, value in body.values.items():
        if key not in DEFAULT_SETTINGS:
            raise http_error(400, f"Khóa cấu hình không hợp lệ: {key}")
        if not math.isfinite(value):
            raise http_error(400, f"Giá trị cấu hình không hợp lệ: {key}")
        if value < 0:
            raise http_error(400, f"Giá trị cấu hình không được âm: {key}")
    ensure_default_settings(db)
    rows = {row.key: row for row in db.scalars(select(Setting)).all()}
    timestamp = now_local()
    for key, value in body.values.items():
        rows[key].value = float(value)
        rows[key].updated_at = timestamp
    db.commit()
    return list_settings(db)


@router.post("/reset")
def reset_settings(_: User = Depends(require_admin), db: Session = Depends(get_db)):
    ensure_default_settings(db)
    rows = {row.key: row for row in db.scalars(select(Setting)).all()}
    timestamp = now_local()
    for key, (value, description) in DEFAULT_SETTINGS.items():
        rows[key].value = float(value)
        rows[key].description = description
        rows[key].updated_at = timestamp
    db.commit()
    return list_settings(db)
