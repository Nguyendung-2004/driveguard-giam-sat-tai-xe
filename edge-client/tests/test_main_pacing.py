import pytest

from edge_client.config import parse_config
from edge_client.main import FramePacer


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_disabled_never_sleeps():
    clock = FakeClock()
    pacer = FramePacer(0, clock=clock, sleep=clock.sleep)
    for _ in range(5):
        assert pacer.wait() == 0.0
    assert clock.sleeps == []


def test_pacer_follows_deadlines_and_absorbs_slow_frames():
    clock = FakeClock()
    pacer = FramePacer(10, clock=clock, sleep=clock.sleep)
    read_times = []
    work = [0.01, 0.25, 0.01, 0.01, 0.01, 0.01]
    for duration in work:
        pacer.wait()
        read_times.append(round(clock.now - 100.0, 6))
        clock.now += duration
    assert read_times == [0.0, 0.1, 0.35, 0.36, 0.4, 0.5]
    assert len(read_times) / (clock.now - 100.0) == pytest.approx(6 / 0.51)


def test_pacer_resets_after_long_stall():
    clock = FakeClock()
    pacer = FramePacer(15, clock=clock, sleep=clock.sleep, max_lag_seconds=1.0)
    pacer.wait()
    clock.now += 5.0
    assert pacer.wait() == 0.0
    start = clock.now
    pacer.wait()
    assert clock.now - start == pytest.approx(1 / 15)


def test_max_seconds_option_is_parsed():
    config = parse_config(["--source", "0", "--max-seconds", "10", "--no-show", "--no-backend"])
    assert config.max_seconds == 10.0
    assert parse_config(["--source", "0", "--max-seconds", "-3"]).max_seconds == 0.0
