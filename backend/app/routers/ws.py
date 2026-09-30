import asyncio
import json
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.database import SessionLocal
from app.deps import resolve_user_from_token
from app.services.live_hub import hub

router = APIRouter(tags=["ws"])

CLOSE_UNAUTHORIZED = 4401


def is_authorized(token: Optional[str]) -> bool:
    with SessionLocal() as db:
        user = resolve_user_from_token(db, token)
        return user is not None and bool(user.is_active) and user.role in ("admin", "manager")


def is_ping(text: str) -> bool:
    cleaned = text.strip()
    if cleaned.lower() in ("ping", '"ping"'):
        return True
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return False
    return isinstance(parsed, dict) and str(parsed.get("type", "")).lower() == "ping"


@router.websocket("/ws/live")
async def live_socket(websocket: WebSocket):
    token = websocket.query_params.get("token")
    authorized = await asyncio.to_thread(is_authorized, token)
    await websocket.accept()
    if not authorized:
        await websocket.close(code=CLOSE_UNAUTHORIZED)
        return
    await hub.register(websocket)
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            text = message.get("text")
            if text is not None and is_ping(text):
                await hub.send_to(websocket, {"type": "pong"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.unregister(websocket)
