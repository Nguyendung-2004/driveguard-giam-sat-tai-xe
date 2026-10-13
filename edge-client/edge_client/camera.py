import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SourceError(Exception):
    pass


@dataclass
class FramePacket:
    frame: object
    timestamp: float
    index: int
    captured_at: datetime


class FrameSource:
    is_live = False
    kind = "base"

    def __init__(self):
        self.index = 0
        self.started_wall = datetime.now()
        self.fps = 0.0

    def read(self):
        raise NotImplementedError

    def close(self):
        pass

    def wall_time(self, timestamp):
        return self.started_wall + timedelta(seconds=float(timestamp))

    def describe(self):
        return self.kind

    def __iter__(self):
        while True:
            packet = self.read()
            if packet is None:
                return
            yield packet

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class WebcamSource(FrameSource):
    is_live = True
    kind = "webcam"

    def __init__(self, device_index, width=640, height=480, max_failures=30):
        super().__init__()
        self.device_index = int(device_index)
        self.max_failures = max_failures
        self.capture = self._open(self.device_index)
        if width:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        reported = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = float(reported) if reported and 0 < reported < 240 else 30.0
        self._start = time.monotonic()
        self.started_wall = datetime.now()

    @staticmethod
    def _open(device_index):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            capture = cv2.VideoCapture(device_index, backend)
            if capture.isOpened():
                return capture
            capture.release()
        raise SourceError(f"Không mở được webcam {device_index}. Kiểm tra camera đã cắm và không bị ứng dụng khác chiếm dụng.")

    def read(self):
        failures = 0
        while failures < self.max_failures:
            ok, frame = self.capture.read()
            if ok and frame is not None:
                if self.index == 0:
                    self._start = time.monotonic()
                    self.started_wall = datetime.now()
                timestamp = time.monotonic() - self._start
                packet = FramePacket(frame=frame, timestamp=timestamp, index=self.index, captured_at=datetime.now())
                self.index += 1
                return packet
            failures += 1
            time.sleep(0.01)
        return None

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def describe(self):
        return f"webcam {self.device_index}"


class VideoFileSource(FrameSource):
    kind = "video"

    def __init__(self, path, loop=False):
        super().__init__()
        self.path = Path(path)
        self.loop = loop
        self.capture = self._open()
        reported = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = float(reported) if reported and 0 < reported < 240 else 25.0

    def _open(self):
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise SourceError(f"Không đọc được file video: {self.path}")
        return capture

    def read(self):
        ok, frame = self.capture.read()
        if (not ok or frame is None) and self.loop and self.index > 0:
            self.capture.release()
            self.capture = self._open()
            ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        if self.index == 0:
            self.started_wall = datetime.now()
        timestamp = self.index / self.fps
        packet = FramePacket(frame=frame, timestamp=timestamp, index=self.index, captured_at=self.wall_time(timestamp))
        self.index += 1
        return packet

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def describe(self):
        return f"video {self.path.name} ({self.fps:.1f} khung/giây)"


class ImageFolderSource(FrameSource):
    kind = "images"

    def __init__(self, directory, fps=15.0, loop=False):
        super().__init__()
        self.directory = Path(directory)
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.loop = loop
        self.files = sorted(path for path in self.directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.files:
            raise SourceError(f"Thư mục không có ảnh: {self.directory}")
        self._cursor = 0

    def read(self):
        attempts = 0
        while attempts < len(self.files) + 1:
            if self._cursor >= len(self.files):
                if not self.loop:
                    return None
                self._cursor = 0
            path = self.files[self._cursor]
            self._cursor += 1
            attempts += 1
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            if self.index == 0:
                self.started_wall = datetime.now()
            timestamp = self.index / self.fps
            packet = FramePacket(frame=frame, timestamp=timestamp, index=self.index, captured_at=self.wall_time(timestamp))
            self.index += 1
            return packet
        return None

    def describe(self):
        return f"thư mục ảnh {self.directory.name} ({len(self.files)} ảnh, {self.fps:.1f} khung/giây)"


def create_source(source, loop=False, image_fps=15.0):
    text = str(source).strip()
    if text.isdigit():
        return WebcamSource(int(text))
    path = Path(text).expanduser()
    if path.is_dir():
        return ImageFolderSource(path, fps=image_fps, loop=loop)
    if path.is_file():
        return VideoFileSource(path, loop=loop)
    raise SourceError(f"Không tìm thấy nguồn khung hình: {text}")
