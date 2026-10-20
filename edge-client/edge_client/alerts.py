import logging
import queue
import sys
import threading
import time

logger = logging.getLogger("edge_client.alerts")

LEVEL_PATTERNS = {
    1: ((880, 180),),
    2: ((1100, 160), (0, 90), (1100, 160)),
    3: ((1500, 120), (0, 60), (1500, 120), (0, 60), (1500, 120), (0, 60), (1500, 260)),
}


def _default_beep():
    try:
        import winsound

        return winsound.Beep
    except ImportError:
        def terminal_bell(frequency, duration_ms):
            sys.stdout.write("\a")
            sys.stdout.flush()
            time.sleep(duration_ms / 1000.0)

        return terminal_bell


class AlertPlayer:
    def __init__(self, muted=False, beep=None, sleep=time.sleep):
        self.muted = muted
        self._beep = beep or _default_beep()
        self._sleep = sleep
        self._queue = queue.Queue()
        self._thread = None
        self._beep_failed = False
        self.played = []
        if not muted:
            self._thread = threading.Thread(target=self._run, name="driveguard-alerts", daemon=True)
            self._thread.start()

    def notify(self, level):
        if self.muted:
            return
        level = max(1, min(3, int(level)))
        self._queue.put(level)

    def _collapse(self, level):
        stop = False
        while True:
            try:
                more = self._queue.get_nowait()
            except queue.Empty:
                break
            if more is None:
                stop = True
                break
            level = max(level, more)
        return level, stop

    def _play(self, level):
        for frequency, duration_ms in LEVEL_PATTERNS[level]:
            if frequency <= 0:
                self._sleep(duration_ms / 1000.0)
                continue
            try:
                self._beep(int(frequency), int(duration_ms))
            except Exception as exc:
                if not self._beep_failed:
                    logger.warning("Không phát được âm thanh cảnh báo: %s", exc)
                    self._beep_failed = True
                self._sleep(duration_ms / 1000.0)
        self.played.append(level)

    def _run(self):
        while True:
            level = self._queue.get()
            if level is None:
                return
            level, stop = self._collapse(level)
            self._play(level)
            if stop:
                return

    def stop(self, timeout=3.0):
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout)
        self._thread = None
