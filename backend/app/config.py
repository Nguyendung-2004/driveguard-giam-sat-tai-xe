import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env", override=False)


def _resolve_dir(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path


class Settings:
    def __init__(self) -> None:
        self.database_url = os.getenv(
            "DATABASE_URL",
            "mysql+pymysql://root:root@localhost:3306/driveguard?charset=utf8mb4",
        )
        self.jwt_secret = os.getenv("JWT_SECRET", "driveguard-dev-secret")
        self.jwt_algorithm = "HS256"
        self.jwt_expire_minutes = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))
        self.upload_dir = _resolve_dir(os.getenv("UPLOAD_DIR", "uploads"))
        self.cors_origins = [
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
            if origin.strip()
        ]
        self.device_online_seconds = 30
        self.status_check_interval = float(os.getenv("STATUS_CHECK_INTERVAL", "5"))
        self.snapshot_max_bytes = 2 * 1024 * 1024
        self.frame_max_bytes = 300 * 1024


settings = Settings()
