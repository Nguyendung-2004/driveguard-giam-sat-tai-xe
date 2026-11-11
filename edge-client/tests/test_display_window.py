import numpy as np
import pytest

from edge_client.main import DisplayWindow, TkWindow


def make_window():
    window = TkWindow.create("DriveGuard Kiểm thử")
    if window is None:
        pytest.skip("Máy không có màn hình cho Tkinter")
    return window


def test_display_disabled_returns_no_key():
    display = DisplayWindow(False)
    assert display.enabled is False
    assert display.show(np.zeros((10, 10, 3), dtype=np.uint8)) == -1
    display.close()


def test_tk_window_shows_frame_and_reads_quit_key():
    window = make_window()
    try:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        assert window.show(frame) == -1
        assert window._photo.width() == 160
        window._on_key(type("KeyEvent", (), {"char": "q", "keysym": "q"})())
        assert window.show(frame) == ord("q")
        assert window.show(frame) == -1
    finally:
        window.close()


def test_tk_window_closed_by_user_requests_quit():
    window = make_window()
    try:
        window._on_close()
        assert window.show(np.zeros((40, 40, 3), dtype=np.uint8)) == 27
    finally:
        window.close()


def test_display_falls_back_to_tk_when_opencv_is_headless():
    display = DisplayWindow(True)
    try:
        if display.backend == "opencv":
            pytest.skip("OpenCV có cửa sổ, không cần Tkinter")
        if not display.enabled:
            pytest.skip("Máy không có màn hình cho Tkinter")
        assert display.backend == "tk"
        assert display.show(np.zeros((60, 80, 3), dtype=np.uint8)) == -1
    finally:
        display.close()
