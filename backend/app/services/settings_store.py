from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Setting
from app.utils import iso, now_local
from dgcore.constants import DEFAULT_SETTINGS


def ensure_default_settings(db: Session) -> None:
    existing = set(db.scalars(select(Setting.key)).all())
    created = False
    for key, (value, description) in DEFAULT_SETTINGS.items():
        if key not in existing:
            db.add(Setting(key=key, value=float(value), description=description, updated_at=now_local()))
            created = True
    if created:
        db.commit()


def list_settings(db: Session) -> list[dict]:
    ensure_default_settings(db)
    rows = {row.key: row for row in db.scalars(select(Setting)).all()}
    result = []
    for key, (default_value, description) in DEFAULT_SETTINGS.items():
        row = rows[key]
        result.append(
            {
                "key": key,
                "value": float(row.value),
                "description": description or row.description,
                "default_value": float(default_value),
                "updated_at": iso(row.updated_at),
            }
        )
    return result


def current_values(db: Session) -> dict[str, float]:
    return {item["key"]: item["value"] for item in list_settings(db)}
