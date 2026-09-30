from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import SessionLocal, create_tables, ensure_database
from app.routers import analysis, auth, device, devices, drivers, events, live, me, meta, stats, trips, users, vehicles, ws
from app.routers import settings as settings_router
from app.services.live_hub import hub
from app.services.settings_store import ensure_default_settings


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_database()
    create_tables()
    with SessionLocal() as db:
        ensure_default_settings(db)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    hub.start()
    try:
        yield
    finally:
        await hub.stop()


def create_app() -> FastAPI:
    application = FastAPI(title="DriveGuard API", version="1.0.0", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for module in (meta, auth, users, drivers, vehicles, devices, trips, events, stats, live, settings_router, me, device, ws, analysis):
        application.include_router(module.router)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/uploads", StaticFiles(directory=str(settings.upload_dir), check_dir=False), name="uploads")
    return application


app = create_app()
