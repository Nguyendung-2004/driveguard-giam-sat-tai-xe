import asyncio
import json
import time

from fastapi import APIRouter, Depends, File, UploadFile, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal, get_db
from app.deps import require_manager, resolve_user_from_token
from app.models import User
from app.services import analysis
from app.services.settings_store import current_values
from app.utils import http_error

router = APIRouter(tags=["analysis"])

IMAGE_MAX_BYTES = 15 * 1024 * 1024
VIDEO_MAX_BYTES = 300 * 1024 * 1024
CAMERA_FRAME_MAX_BYTES = 2 * 1024 * 1024
VIDEO_SEND_INTERVAL_SECONDS = 1.0 / 12.0
CLOSE_UNAUTHORIZED = 4401
CLOSE_BAD_REQUEST = 4400
CLOSE_BUSY = 4429


async def read_limited(upload: UploadFile, limit: int, label: str) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise http_error(413, f"{label} vượt quá {limit // (1024 * 1024)} MB")
    return data


@router.post("/api/analysis/image")
async def analyze_image(
    file: UploadFile = File(...),
    _: User = Depends(require_manager),
    db: Session = Depends(get_db),
):
    data = await read_limited(file, IMAGE_MAX_BYTES, "Ảnh")
    values = current_values(db)
    try:
        return await asyncio.to_thread(analysis.analyze_image, data, values)
    except analysis.AnalysisInputError as exc:
        raise http_error(400, str(exc))
    except analysis.AnalysisBusyError as exc:
        raise http_error(429, str(exc))


@router.post("/api/analysis/video", status_code=201)
async def upload_video(file: UploadFile = File(...), _: User = Depends(require_manager)):
    data = await read_limited(file, VIDEO_MAX_BYTES, "Video")
    try:
        return await asyncio.to_thread(analysis.save_video, settings.upload_dir, file.filename or "", data)
    except analysis.AnalysisInputError as exc:
        raise http_error(400, str(exc))


def authorize(token):
    with SessionLocal() as db:
        user = resolve_user_from_token(db, token)
        if user is None or not user.is_active or user.role not in ("admin", "manager"):
            return None
        return current_values(db)


async def send_json(websocket: WebSocket, payload: dict):
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))


async def run_camera(websocket: WebSocket, session: analysis.StreamSession):
    started = time.perf_counter()
    while True:
        message = await websocket.receive()
        if message.get("type") == "websocket.disconnect":
            return False
        if message.get("text") is not None:
            if message["text"].strip().lower() == "stop":
                return True
            continue
        data = message.get("bytes") or b""
        if len(data) > CAMERA_FRAME_MAX_BYTES:
            await send_json(websocket, {"type": "error", "message": "Khung hình quá lớn"})
            continue
        try:
            frame = analysis.decode_image(data)
        except analysis.AnalysisInputError as exc:
            await send_json(websocket, {"type": "error", "message": str(exc)})
            continue
        payload = await asyncio.to_thread(session.process, frame, time.perf_counter() - started)
        await send_json(websocket, payload)


def read_video_frame(capture):
    ok, frame = capture.read()
    return frame if ok else None


async def run_video(websocket: WebSocket, session: analysis.StreamSession, path, speed: float):
    import cv2

    stop = asyncio.Event()
    disconnected = asyncio.Event()

    async def listen():
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    disconnected.set()
                    stop.set()
                    return
                if (message.get("text") or "").strip().lower() == "stop":
                    stop.set()
                    return
        except (WebSocketDisconnect, RuntimeError):
            disconnected.set()
            stop.set()

    listener = asyncio.create_task(listen())
    capture = await asyncio.to_thread(cv2.VideoCapture, str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps if 1.0 <= fps <= 240.0 else 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        await send_json(websocket, {"type": "started", "fps": round(fps, 2), "frames": total})
        wall_start = time.perf_counter()
        last_sent = None
        index = 0
        while not stop.is_set():
            frame = await asyncio.to_thread(read_video_frame, capture)
            if frame is None:
                break
            timestamp = index / fps
            index += 1
            due = last_sent is None or timestamp - last_sent >= VIDEO_SEND_INTERVAL_SECONDS
            payload = await asyncio.to_thread(session.process, frame, timestamp, due)
            if due or payload["alerts"] or payload["events"]:
                if not due:
                    payload.pop("image", None)
                else:
                    last_sent = timestamp
                payload["progress"] = round(index / total, 4) if total else None
                await send_json(websocket, payload)
            if speed > 0:
                ahead = timestamp / speed - (time.perf_counter() - wall_start)
                if ahead > 0:
                    await asyncio.sleep(ahead)
        return not disconnected.is_set()
    finally:
        listener.cancel()
        await asyncio.to_thread(capture.release)
        path.unlink(missing_ok=True)


@router.websocket("/ws/analysis")
async def analysis_socket(websocket: WebSocket):
    values = await asyncio.to_thread(authorize, websocket.query_params.get("token"))
    await websocket.accept()
    if values is None:
        await websocket.close(code=CLOSE_UNAUTHORIZED)
        return
    try:
        start = json.loads(await websocket.receive_text())
    except (ValueError, WebSocketDisconnect):
        await websocket.close(code=CLOSE_BAD_REQUEST)
        return
    mode = start.get("mode") if isinstance(start, dict) else None
    video_path = None
    if mode == "video":
        video_path = analysis.find_video(settings.upload_dir, str(start.get("video_id") or ""))
        if video_path is None:
            await send_json(websocket, {"type": "error", "message": "Không tìm thấy video đã tải lên, hãy tải lại"})
            await websocket.close(code=CLOSE_BAD_REQUEST)
            return
    elif mode != "camera":
        await websocket.close(code=CLOSE_BAD_REQUEST)
        return
    try:
        session = await asyncio.to_thread(analysis.StreamSession, values, mode == "camera")
    except analysis.AnalysisBusyError as exc:
        await send_json(websocket, {"type": "error", "message": str(exc)})
        await websocket.close(code=CLOSE_BUSY)
        return
    connected = True
    try:
        await send_json(websocket, {"type": "ready", "mode": mode, "models": analysis.models_out(session.bank)})
        if mode == "camera":
            connected = await run_camera(websocket, session)
        else:
            try:
                speed = float(start.get("speed", 1.0))
            except (TypeError, ValueError):
                speed = 1.0
            connected = await run_video(websocket, session, video_path, max(0.0, min(speed, 8.0)))
        if connected:
            await send_json(websocket, await asyncio.to_thread(session.finish))
            await websocket.close()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await asyncio.to_thread(session.close)
        if video_path is not None:
            video_path.unlink(missing_ok=True)
