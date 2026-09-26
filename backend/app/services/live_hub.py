import asyncio
import logging
from datetime import datetime

from fastapi import WebSocket
from sqlalchemy import select

from app.config import settings
from app.utils import now_local

logger = logging.getLogger("driveguard.live")


class LiveHub:
    def __init__(self) -> None:
        self.connections: dict[WebSocket, asyncio.Lock] = {}
        self.telemetry: dict[int, dict] = {}
        self.device_statuses: dict[int, str] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self._monitor_task: asyncio.Task | None = None
        self._pending: set = set()
        self._status_initialized = False

    def reset(self) -> None:
        self.telemetry.clear()
        self.device_statuses.clear()
        self._status_initialized = False

    async def register(self, websocket: WebSocket) -> None:
        self.connections[websocket] = asyncio.Lock()

    def unregister(self, websocket: WebSocket) -> None:
        self.connections.pop(websocket, None)

    @property
    def viewer_count(self) -> int:
        return len(self.connections)

    async def send_to(self, websocket: WebSocket, message: dict) -> bool:
        lock = self.connections.get(websocket)
        if lock is None:
            return False
        try:
            async with lock:
                await asyncio.wait_for(websocket.send_json(message), timeout=5)
            return True
        except Exception:
            self.unregister(websocket)
            return False

    async def broadcast(self, message: dict) -> None:
        targets = list(self.connections.keys())
        if not targets:
            return
        await asyncio.gather(*(self.send_to(websocket, message) for websocket in targets), return_exceptions=True)

    def publish(self, message_type: str, data) -> None:
        if not self.connections:
            return
        message = {"type": message_type, "data": data}
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        try:
            if running_loop is not None:
                task = running_loop.create_task(self.broadcast(message))
                self._pending.add(task)
                task.add_done_callback(self._pending.discard)
            elif self.loop is not None and self.loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)
                self._pending.add(future)
                future.add_done_callback(self._pending.discard)
        except Exception:
            logger.exception("Không phát được thông điệp trực tiếp")

    def set_telemetry(self, device_id: int, telemetry: dict) -> None:
        self.telemetry[device_id] = telemetry

    def get_telemetry(self, device_id: int) -> dict | None:
        return self.telemetry.get(device_id)

    def clear_telemetry(self, device_id: int) -> None:
        self.telemetry.pop(device_id, None)

    def mark_status(self, device_id: int, status: str) -> None:
        self.device_statuses[device_id] = status

    def collect_status_changes(self, reference: datetime | None = None) -> list[dict]:
        from app.database import SessionLocal
        from app.models import Device

        reference = reference or now_local()
        changes: list[dict] = []
        with SessionLocal() as db:
            rows = db.execute(select(Device.id, Device.vehicle_id, Device.last_seen_at)).all()
        seen_ids = set()
        for device_id, vehicle_id, last_seen_at in rows:
            seen_ids.add(device_id)
            online = (
                last_seen_at is not None
                and (reference - last_seen_at).total_seconds() <= settings.device_online_seconds
            )
            status = "online" if online else "offline"
            previous = self.device_statuses.get(device_id)
            self.device_statuses[device_id] = status
            if status == "offline":
                self.clear_telemetry(device_id)
            if previous is None and not self._status_initialized:
                continue
            if previous is None and status == "offline":
                continue
            if previous != status:
                changes.append({"device_id": device_id, "vehicle_id": vehicle_id, "status": status})
        for device_id in list(self.device_statuses.keys()):
            if device_id not in seen_ids:
                self.device_statuses.pop(device_id, None)
                self.clear_telemetry(device_id)
        self._status_initialized = True
        return changes

    async def check_statuses_once(self) -> list[dict]:
        changes = await asyncio.to_thread(self.collect_status_changes)
        for change in changes:
            await self.broadcast({"type": "device_status", "data": change})
        return changes

    async def _monitor_loop(self) -> None:
        while True:
            try:
                await self.check_statuses_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Lỗi khi kiểm tra trạng thái thiết bị")
            await asyncio.sleep(settings.status_check_interval)

    def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        if self._monitor_task is None or self._monitor_task.done():
            self._monitor_task = self.loop.create_task(self._monitor_loop())

    async def stop(self) -> None:
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except (asyncio.CancelledError, Exception):
                pass
            self._monitor_task = None
        for websocket in list(self.connections.keys()):
            try:
                await websocket.close()
            except Exception:
                pass
        self.connections.clear()
        self.loop = None


hub = LiveHub()
