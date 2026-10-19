import time
from datetime import timedelta

import cv2
import numpy as np
import pytest

from edge_client.alerts import AlertPlayer
from edge_client.camera import ImageFolderSource, SourceError, VideoFileSource, create_source
from edge_client.hud import HudRenderer, format_number
from edge_client.main import build_event_payload, build_heartbeat


def write_images(directory, count):
    directory.mkdir()
    for index in range(count):
        cv2.imwrite(str(directory / f"{index:03d}.png"), np.full((40, 60, 3), index * 20, dtype=np.uint8))


def test_image_folder_uses_simulated_timestamps_and_loop(tmp_path):
    folder = tmp_path / "frames"
    write_images(folder, 3)
    source = create_source(str(folder), loop=True, image_fps=10.0)
    assert isinstance(source, ImageFolderSource)
    packets = [source.read() for _ in range(5)]
    assert [packet.timestamp for packet in packets] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])
    assert packets[3].frame.mean() == pytest.approx(packets[0].frame.mean())
    assert packets[4].captured_at - packets[0].captured_at == timedelta(seconds=0.4)


def test_video_source_timestamps_follow_frame_index(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (64, 48))
    for index in range(6):
        writer.write(np.full((48, 64, 3), index * 30, dtype=np.uint8))
    writer.release()
    source = VideoFileSource(path)
    constructed_wall = source.started_wall
    time.sleep(0.05)
    packets = list(source)
    assert [packet.timestamp for packet in packets] == pytest.approx([index / 20.0 for index in range(6)])
    assert source.started_wall > constructed_wall
    assert packets[0].captured_at == source.started_wall
    source.close()


def test_missing_source_raises(tmp_path):
    with pytest.raises(SourceError):
        create_source(str(tmp_path / "khong_co.mp4"))


def test_hud_renders_vietnamese_overlay():
    renderer = HudRenderer()
    frame = np.full((480, 640, 3), 90, dtype=np.uint8)
    telemetry = {
        "state": "level2",
        "active_alerts": [{"event_type": "phone_usage", "level": 2}],
        "face_detected": True,
        "ear": 0.27,
        "mar": 0.08,
        "perclos": 0.05,
        "yaw": 4.1,
        "pitch": -2.0,
    }
    output = renderer.render(frame, telemetry, fps=24.6, latency_ms=38.2, calibrating=True, yawn_count=1, smoothed={"phone_usage": 0.82})
    assert output.shape == frame.shape
    assert not np.array_equal(output, frame)
    assert np.array_equal(frame, np.full((480, 640, 3), 90, dtype=np.uint8))
    assert tuple(output[5, 320]) == (0x1A, 0x55, 0xC4)
    assert renderer.font_file is not None


def test_format_number_uses_comma():
    assert format_number(3.25, 1) == "3,2" or format_number(3.25, 1) == "3,3"
    assert format_number(None) == "—"


def test_alert_player_collapses_to_highest_level():
    calls = []
    player = AlertPlayer(muted=False, beep=lambda frequency, duration: calls.append((frequency, duration)), sleep=lambda seconds: None)
    player.notify(1)
    player.notify(3)
    player.stop()
    assert player.played
    assert max(player.played) == 3
    assert calls


def test_alert_player_muted_does_nothing():
    calls = []
    player = AlertPlayer(muted=True, beep=lambda frequency, duration: calls.append(frequency))
    player.notify(3)
    player.stop()
    assert calls == []


def test_payload_builders_match_device_protocol():
    from datetime import datetime

    from edge_client.analyzer import AnalyzerEvent
    from edge_client.camera import FramePacket

    packet = FramePacket(frame=None, timestamp=12.0, index=120, captured_at=datetime(2026, 9, 14, 16, 31, 13))
    event = AnalyzerEvent("5b8a2c0e-3f7e-4d7e-9b0e-1f2a3b4c5d6e", "drowsiness", 3, 0.912345, 3.2, 9.0, 12.0, {"ear": 0.11})
    payload = build_event_payload(event, packet, trip_id=41)
    assert payload == {
        "client_event_id": "5b8a2c0e-3f7e-4d7e-9b0e-1f2a3b4c5d6e",
        "event_type": "drowsiness",
        "level": 3,
        "confidence": 0.9123,
        "duration_seconds": 3.2,
        "metrics": {"ear": 0.11},
        "trip_id": 41,
        "started_at": "2026-09-14T16:31:10",
    }
    telemetry = {"state": "normal", "active_alerts": [], "face_detected": False, "ear": None, "mar": None, "perclos": None, "yaw": None, "pitch": None}
    heartbeat = build_heartbeat(telemetry, 25.123, 36.04, "1.0.0", packet.captured_at)
    assert set(heartbeat) == {"trip_id", "state", "active_alerts", "face_detected", "ear", "mar", "perclos", "yaw", "pitch", "fps", "latency_ms", "model_version", "captured_at"}
    assert heartbeat["fps"] == 25.1
    assert heartbeat["captured_at"] == "2026-09-14T16:31:13"
