import json
import os
import sys
from pathlib import Path

import pymysql

BACKEND_DIR = Path(__file__).resolve().parents[3] / "backend"


def load_trip_ids(state_path):
    if state_path is None or not state_path.exists():
        return []
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except ValueError:
        return []
    return [int(value) for value in state.get("trips", [])]


def main():
    state_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    trip_ids = load_trip_ids(state_path)
    connection = pymysql.connect(
        host=os.environ.get("DG_DB_HOST", "localhost"),
        user=os.environ.get("DG_DB_USER", "root"),
        password=os.environ.get("DG_DB_PASSWORD", "root"),
        database=os.environ.get("DG_DB_NAME", "driveguard"),
        charset="utf8mb4",
        autocommit=False,
    )
    removed = {}
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT snapshot_path FROM events WHERE client_event_id LIKE 'e2e-%' AND snapshot_path IS NOT NULL")
            snapshot_paths = [row[0] for row in cursor.fetchall()]
            removed["events"] = cursor.execute("DELETE FROM events WHERE client_event_id LIKE 'e2e-%'")
            removed["trips"] = 0
            for trip_id in trip_ids:
                cursor.execute("SELECT COUNT(*) FROM events WHERE trip_id = %s", (trip_id,))
                if cursor.fetchone()[0] == 0:
                    removed["trips"] += cursor.execute("DELETE FROM trips WHERE id = %s AND status = 'completed'", (trip_id,))
            removed["devices"] = cursor.execute("DELETE FROM devices WHERE device_code LIKE 'DG-E2E-%'")
            removed["vehicles"] = cursor.execute("DELETE FROM vehicles WHERE plate_number LIKE '99E-%'")
            removed["drivers"] = cursor.execute("DELETE FROM drivers WHERE license_number LIKE 'E2E%'")
            removed["users"] = cursor.execute("DELETE FROM users WHERE email LIKE 'e2e.%@driveguard.vn'")
        connection.commit()
    finally:
        connection.close()
    files = 0
    for relative in snapshot_paths:
        target = BACKEND_DIR / "uploads" / relative
        if target.exists():
            target.unlink()
            files += 1
    removed["snapshot_files"] = files
    print("Dọn dữ liệu kiểm thử E2E:", json.dumps(removed, ensure_ascii=False))


if __name__ == "__main__":
    main()
