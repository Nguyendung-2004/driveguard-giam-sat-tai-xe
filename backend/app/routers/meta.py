from fastapi import APIRouter

from dgcore.constants import EVENT_LEVELS, EVENT_STATUSES, EVENT_TYPES, ROLES, TELEMETRY_STATES

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/meta")
def meta():
    return {
        "event_types": dict(EVENT_TYPES),
        "levels": {str(level): label for level, label in EVENT_LEVELS.items()},
        "event_statuses": dict(EVENT_STATUSES),
        "roles": dict(ROLES),
        "telemetry_states": dict(TELEMETRY_STATES),
    }
