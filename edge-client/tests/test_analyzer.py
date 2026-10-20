import pytest

from dgcore.constants import default_settings_values
from edge_client import analyzer as analyzer_module
from edge_client.analyzer import TemporalAnalyzer, geometric_confidence

FPS = 10
STEP = 1.0 / FPS


def face(ear=0.3, mar=0.05, yaw=0.0, pitch=0.0):
    return {"ear": ear, "ear_left": ear, "ear_right": ear, "mar": mar, "yaw": yaw, "pitch": pitch, "roll": 0.0}


LOGIC_TEST_SETTINGS = {
    "smoothing_window_seconds": 1.0,
    "episode_gap_tolerance_seconds": 0.7,
    "eye_closed_prob_threshold": 0.5,
    "eye_closed_seconds_level2": 1.5,
    "head_pitch_threshold_deg": 25.0,
    "phone_prob_threshold": 0.6,
    "drinking_prob_threshold": 0.6,
    "drinking_seconds_level1": 2.0,
}


class Driver:
    def __init__(self, require_driver_for_objects=False, **settings):
        merged = dict(LOGIC_TEST_SETTINGS)
        merged.update(settings)
        self.analyzer = TemporalAnalyzer(merged, require_driver_for_objects=require_driver_for_objects)
        self.time = 0.0
        self.index = 0
        self.alerts = []
        self.events = []
        self.results = []

    def run(self, seconds, face_detected=True, features=None, probabilities=None, snapshot=None):
        frames = int(round(seconds * FPS))
        for _ in range(frames):
            timestamp = round(self.index * STEP, 6)
            result = self.analyzer.update(
                timestamp,
                face_detected,
                features if features is not None else (face() if face_detected else None),
                probabilities,
                snapshot=snapshot if snapshot is not None else self.index,
            )
            self.alerts.extend((timestamp, alert["event_type"], alert["level"]) for alert in result.alerts)
            self.events.extend(result.events)
            self.results.append(result)
            self.index += 1
        return self.results[-1] if self.results else None

    @property
    def now(self):
        return round((self.index - 1) * STEP, 6)

    def events_of(self, event_type):
        return [event for event in self.events if event.event_type == event_type]

    def alerts_of(self, event_type):
        return [(timestamp, level) for timestamp, kind, level in self.alerts if kind == event_type]


def no_calibration_delay():
    return {"calibration_seconds": 0.0}


def test_settings_override_only_known_keys():
    analyzer = TemporalAnalyzer({"ear_closed_threshold": "0.25", "unknown_key": 5})
    assert analyzer.settings["ear_closed_threshold"] == 0.25
    assert "unknown_key" not in analyzer.settings
    changed = analyzer.update_settings({"eye_closed_seconds_level2": 2.5, "perclos_level1": default_settings_values()["perclos_level1"]})
    assert changed == {"eye_closed_seconds_level2": 2.5}


def test_calibration_uses_median_and_state_calibrating():
    driver = Driver()
    first = driver.run(0.1, face_detected=False)
    assert first.telemetry["state"] == "no_face"
    yaws = [10.0, 12.0, 40.0, 11.0, 13.0]
    for index in range(30):
        yaw = yaws[index % len(yaws)]
        result = driver.run(0.1, features=face(yaw=yaw, pitch=-5.0))
        assert result.telemetry["state"] == "calibrating"
    assert driver.analyzer.is_calibrating
    result = driver.run(0.1, features=face(yaw=12.0, pitch=-5.0))
    assert driver.analyzer.calibrated
    assert driver.analyzer.neutral_yaw == pytest.approx(12.0)
    assert driver.analyzer.neutral_pitch == pytest.approx(-5.0)
    assert result.telemetry["state"] == "normal"


def test_head_turn_ignored_during_calibration_but_other_types_evaluated():
    driver = Driver(calibration_seconds=10.0, eye_closed_max_yaw_deg=0.0)
    driver.run(4.0, features=face(yaw=60.0, ear=0.1))
    assert driver.alerts_of("head_turned") == []
    assert driver.alerts_of("drowsiness")
    assert driver.results[-1].telemetry["state"] == "level3"


def test_head_turn_relative_to_neutral_levels():
    driver = Driver(calibration_seconds=1.0)
    driver.run(1.0, features=face(yaw=10.0, pitch=0.0))
    driver.run(1.0, features=face(yaw=30.0))
    assert driver.alerts_of("head_turned") == []
    driver.run(6.5, features=face(yaw=45.0))
    levels = [level for _, level in driver.alerts_of("head_turned")]
    assert levels == [1, 2, 3]
    events = driver.events_of("head_turned")
    assert len(events) == 1
    assert events[0].level == 3
    assert events[0].duration_seconds == pytest.approx(6.0, abs=1e-6)
    assert events[0].metrics["yaw_offset"] == pytest.approx(35.0)
    assert events[0].confidence == pytest.approx(geometric_confidence(35.0, 30.0))


def test_pitch_triggers_head_turn():
    driver = Driver(calibration_seconds=0.5)
    driver.run(0.5, features=face(pitch=5.0))
    driver.run(2.5, features=face(pitch=-25.0))
    assert driver.alerts_of("head_turned") == [(pytest.approx(2.5), 1)]


def test_gap_tolerance_joins_short_breaks_and_splits_long_ones():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0, features=face(ear=0.1))
    driver.run(0.6, features=face(ear=0.3))
    driver.run(1.0, features=face(ear=0.1))
    assert driver.alerts_of("drowsiness") == [(pytest.approx(1.6), 2)]

    other = Driver(calibration_seconds=0.0)
    other.run(1.0, features=face(ear=0.1))
    other.run(0.8, features=face(ear=0.3))
    other.run(1.0, features=face(ear=0.1))
    assert other.alerts_of("drowsiness") == []


def test_drowsiness_duration_levels_and_emit_at_max_level():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0)
    driver.run(4.0, features=face(ear=0.1), snapshot="closed")
    assert driver.alerts_of("drowsiness") == [(pytest.approx(2.5), 2), (pytest.approx(4.0), 3)]
    events = driver.events_of("drowsiness")
    assert len(events) == 1
    event = events[0]
    assert event.level == 3
    assert event.emitted_at == pytest.approx(4.0)
    assert event.duration_seconds == pytest.approx(3.0)
    assert event.started_at == pytest.approx(1.0)
    assert event.snapshot == "closed"
    assert event.metrics["ear"] == pytest.approx(0.1)
    assert event.confidence == pytest.approx(geometric_confidence(0.42 - 0.1, 0.21))
    driver.run(2.0)
    assert len(driver.events_of("drowsiness")) == 1


def test_event_emitted_when_episode_ends_below_max_level():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.0, features=face(ear=0.1))
    assert driver.events_of("drowsiness") == []
    driver.run(0.7, features=face(ear=0.3))
    assert driver.events_of("drowsiness") == []
    driver.run(0.1, features=face(ear=0.3))
    events = driver.events_of("drowsiness")
    assert len(events) == 1
    assert events[0].level == 2
    assert events[0].duration_seconds == pytest.approx(1.9)
    assert events[0].emitted_at == pytest.approx(2.7)


def test_episode_below_level_one_is_not_emitted():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0, features=face(ear=0.1))
    driver.run(2.0)
    assert driver.events_of("drowsiness") == []
    assert driver.alerts_of("drowsiness") == []


def test_model_probability_is_smoothed_and_overrides_ear():
    driver = Driver(calibration_seconds=0.0)
    driver.run(0.5, features=face(ear=0.1), probabilities={"eye_closed": 0.1})
    assert driver.results[-1].conditions["eye_closed"] is False
    driver.run(0.3, features=face(ear=0.35), probabilities={"eye_closed": 0.95})
    result = driver.results[-1]
    assert result.smoothed["eye_closed"] == pytest.approx((5 * 0.1 + 3 * 0.95) / 8)
    assert result.conditions["eye_closed"] is False
    driver.run(0.4, features=face(ear=0.35), probabilities={"eye_closed": 0.95})
    result = driver.results[-1]
    assert result.smoothed["eye_closed"] == pytest.approx((4 * 0.1 + 7 * 0.95) / 11)
    assert result.conditions["eye_closed"] is True


def test_smoothing_window_drops_old_values():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.0, probabilities={"phone_usage": 0.0})
    driver.run(1.1, probabilities={"phone_usage": 0.9})
    assert driver.results[-1].smoothed["phone_usage"] == pytest.approx(0.9)


def test_perclos_requires_half_window_and_levels():
    driver = Driver(calibration_seconds=0.0, perclos_window_seconds=20.0, eye_closed_seconds_level2=100.0, eye_closed_seconds_level3=200.0)
    pattern_closed = face(ear=0.1)
    pattern_open = face(ear=0.3)
    for _ in range(9):
        driver.run(0.4, features=pattern_closed)
        driver.run(0.6, features=pattern_open)
    assert driver.results[-1].telemetry["perclos"] == pytest.approx(0.4)
    assert driver.alerts_of("drowsiness") == []
    driver.run(0.4, features=pattern_closed)
    driver.run(0.6, features=pattern_open)
    driver.run(0.1, features=pattern_closed)
    alerts = driver.alerts_of("drowsiness")
    assert alerts and alerts[0][1] == 2
    assert alerts[0][0] == pytest.approx(10.0)
    assert driver.results[-1].telemetry["state"] == "level2"


def test_perclos_level_one():
    driver = Driver(calibration_seconds=0.0, perclos_window_seconds=10.0, eye_closed_seconds_level2=100.0, eye_closed_seconds_level3=200.0)
    for _ in range(6):
        driver.run(0.2, features=face(ear=0.1))
        driver.run(0.8, features=face(ear=0.3))
    assert [level for _, level in driver.alerts_of("drowsiness")] == [1]
    assert driver.results[-1].telemetry["state"] == "level1"


def test_repeated_microsleeps_emit_each_time_while_perclos_stays_high():
    driver = Driver(calibration_seconds=0.0, perclos_window_seconds=60.0)
    for _ in range(12):
        driver.run(10.0)
        driver.run(3.5, features=face(ear=0.1))
        driver.run(6.5)
    events = [event for event in driver.events_of("drowsiness") if event.level == 3]
    assert len(events) == 12
    level3_alerts = [timestamp for timestamp, level in driver.alerts_of("drowsiness") if level == 3]
    assert len(level3_alerts) == 12
    open_states = {result.telemetry["state"] for result in driver.results if result.timestamp >= 60.0 and 3.0 <= result.timestamp % 20.0 < 9.0}
    assert "level3" not in open_states
    assert open_states <= {"level1", "level2", "normal"}


def test_perclos_ignores_stale_samples_after_long_face_loss():
    driver = Driver(calibration_seconds=0.0)
    driver.run(0.1)
    driver.run(40.0, face_detected=False)
    driver.run(0.2)
    driver.run(0.4, features=face(ear=0.1))
    driver.run(4.0)
    assert driver.alerts_of("drowsiness") == []
    assert driver.events_of("drowsiness") == []


def test_higher_level_event_bypasses_cooldown():
    driver = Driver(calibration_seconds=0.0)
    driver.run(5.0)
    driver.run(1.8, features=face(ear=0.1))
    driver.run(5.2)
    driver.run(4.0, features=face(ear=0.1))
    driver.run(2.0)
    levels = [event.level for event in driver.events_of("drowsiness")]
    assert levels == [2, 3]
    assert driver.events_of("drowsiness")[1].emitted_at - driver.events_of("drowsiness")[0].emitted_at < 10.0


def test_yawn_level_two_event_not_lost_to_cooldown():
    driver = Driver(calibration_seconds=0.0)
    driver.run(5.0)
    for _ in range(4):
        driver.run(1.5, features=face(mar=0.8))
        driver.run(1.0)
    driver.run(3.0)
    assert [event.level for event in driver.events_of("yawning")] == [1, 2]


def test_episode_closed_during_cooldown_is_deferred_not_dropped():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0)
    driver.run(3.2, features=face(ear=0.1))
    driver.run(1.0)
    driver.run(2.0, features=face(ear=0.1))
    driver.run(1.0)
    assert [event.level for event in driver.events_of("drowsiness")] == [3]
    driver.run(6.0)
    events = driver.events_of("drowsiness")
    assert [event.level for event in events] == [3, 2]
    assert events[1].emitted_at - events[0].emitted_at >= 10.0 - 1e-6
    assert events[1].duration_seconds == pytest.approx(1.9)


def test_flush_releases_deferred_event():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.5, probabilities={"smoking": 0.9})
    driver.run(1.0, probabilities={"smoking": 0.0})
    driver.run(2.5, probabilities={"smoking": 0.9})
    driver.run(1.0, probabilities={"smoking": 0.0})
    assert len(driver.events_of("smoking")) == 1
    flushed = driver.analyzer.flush()
    assert [event.event_type for event in flushed] == ["smoking"]


def test_yawn_counting_emits_level_one_then_two():
    driver = Driver(calibration_seconds=0.0, event_cooldown_seconds=1.0)
    driver.run(1.0)
    for index in range(4):
        driver.run(1.5, features=face(mar=0.8), snapshot=f"yawn{index}")
        driver.run(2.0)
    events = driver.events_of("yawning")
    assert [event.level for event in events] == [1, 2]
    assert events[0].metrics["yawn_count"] == 2
    assert events[1].metrics["yawn_count"] == 4
    assert events[0].snapshot == "yawn1"
    assert events[0].started_at == pytest.approx(1.0)
    assert events[0].emitted_at == pytest.approx(1.0 + 3.5 + 1.4 + 0.8)
    assert [level for _, level in driver.alerts_of("yawning")] == [1, 2]
    assert driver.analyzer.yawn_count == 4
    assert {"event_type": "yawning", "level": 2} in driver.results[-1].telemetry["active_alerts"]


def test_short_mouth_opening_is_not_a_yawn_and_window_expires():
    driver = Driver(calibration_seconds=0.0, yawn_window_seconds=20.0)
    driver.run(1.0, features=face(mar=0.8))
    driver.run(2.0)
    assert driver.analyzer.yawn_count == 0
    driver.run(1.5, features=face(mar=0.8))
    driver.run(1.0)
    assert driver.analyzer.yawn_count == 1
    driver.run(21.0)
    assert driver.analyzer.yawn_count == 0


def test_yawn_model_probability_threshold():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.0, features=face(mar=0.9), probabilities={"yawn": 0.2})
    driver.run(1.0, probabilities={"yawn": 0.0})
    assert driver.analyzer.yawn_count == 0
    driver.run(2.0, features=face(mar=0.1), probabilities={"yawn": 0.9})
    driver.run(2.0, probabilities={"yawn": 0.0})
    assert driver.analyzer.yawn_count == 1


def test_cooldown_blocks_new_event_but_alerts_still_fire():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.5, probabilities={"smoking": 0.9})
    assert len(driver.events_of("smoking")) == 1
    driver.run(2.0, probabilities={"smoking": 0.0})
    driver.run(3.5, probabilities={"smoking": 0.9})
    assert len(driver.alerts_of("smoking")) == 2
    assert len(driver.events_of("smoking")) == 1
    driver.run(2.0, probabilities={"smoking": 0.0})
    assert len(driver.events_of("smoking")) == 1
    driver.run(4.0, probabilities={"smoking": 0.9})
    events = driver.events_of("smoking")
    assert len(events) == 2
    assert events[1].emitted_at - events[0].emitted_at >= 10.0


def test_cooldown_blocked_episode_emits_after_cooldown_while_at_max_level():
    driver = Driver(calibration_seconds=0.0, event_cooldown_seconds=5.0)
    driver.run(2.5, probabilities={"drinking": 0.9})
    driver.run(1.0, probabilities={"drinking": 0.0})
    driver.run(4.0, probabilities={"drinking": 0.9})
    events = driver.events_of("drinking")
    assert len(events) == 2
    assert events[1].emitted_at == pytest.approx(events[0].emitted_at + 5.0)


def test_phone_usage_levels_two_and_three_only():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.4, probabilities={"phone_usage": 0.9})
    assert driver.alerts_of("phone_usage") == []
    driver.run(3.0, probabilities={"phone_usage": 0.9})
    assert [level for _, level in driver.alerts_of("phone_usage")] == [2, 3]
    events = driver.events_of("phone_usage")
    assert len(events) == 1 and events[0].level == 3
    assert events[0].metrics["phone_usage_prob"] == pytest.approx(0.9)
    assert events[0].confidence == pytest.approx(0.9)


def test_hands_off_wheel_and_behavior_without_face():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.5, face_detected=False, probabilities={"hands_off_wheel": 0.8})
    assert [level for _, level in driver.alerts_of("hands_off_wheel")] == [2]
    driver.run(1.5, face_detected=False, probabilities={"hands_off_wheel": 0.1})
    events = driver.events_of("hands_off_wheel")
    assert len(events) == 1 and events[0].level == 2


def test_hands_off_wheel_suppressed_while_phone_smoking_or_drinking_active():
    driver = Driver(calibration_seconds=0.0)
    result = driver.run(3.0, probabilities={"hands_off_wheel": 0.9, "drinking": 0.8})
    assert driver.alerts_of("hands_off_wheel") == []
    assert result.conditions["hands_off_wheel"] is False
    assert [level for _, level in driver.alerts_of("drinking")] == [1]
    driver.run(3.0, probabilities={"hands_off_wheel": 0.9, "drinking": 0.0})
    assert [level for _, level in driver.alerts_of("hands_off_wheel")] == [2]


def test_object_behaviors_ignored_without_driver_face():
    driver = Driver(require_driver_for_objects=True, calibration_seconds=0.0)
    result = driver.run(5.0, face_detected=False, probabilities={"phone_usage": 0.9, "smoking": 0.9, "drinking": 0.9})
    assert driver.alerts_of("phone_usage") == [] and driver.alerts_of("smoking") == [] and driver.alerts_of("drinking") == []
    assert result.conditions["phone_usage"] is False
    default_driver = Driver(calibration_seconds=0.0)
    default_driver.run(5.0, face_detected=False, probabilities={"phone_usage": 0.9})
    assert default_driver.alerts_of("phone_usage") != []


def test_object_behaviors_kept_through_short_face_loss():
    driver = Driver(require_driver_for_objects=True, calibration_seconds=0.0)
    driver.run(0.5, probabilities={"phone_usage": 0.9})
    driver.run(1.5, face_detected=False, probabilities={"phone_usage": 0.9})
    assert [level for _, level in driver.alerts_of("phone_usage")] == [2]


def test_no_face_levels_and_face_signals_inactive():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0)
    result = driver.run(4.0, face_detected=False, probabilities={"eye_closed": 1.0})
    assert result.telemetry["state"] == "no_face"
    assert result.telemetry["ear"] is None and result.telemetry["perclos"] is None
    assert result.conditions["eye_closed"] is False
    driver.run(7.0, face_detected=False)
    assert [level for _, level in driver.alerts_of("no_face")] == [1, 2]
    events = driver.events_of("no_face")
    assert len(events) == 1 and events[0].level == 2
    assert events[0].confidence == pytest.approx(1.0)
    assert driver.results[-1].telemetry["state"] == "level2"


def test_looking_away_probability_triggers_head_turn():
    driver = Driver(calibration_seconds=0.0)
    driver.run(0.1)
    driver.run(2.5, probabilities={"looking_away": 0.9})
    assert [level for _, level in driver.alerts_of("head_turned")] == [1]


def test_state_priority_and_active_alerts():
    driver = Driver(calibration_seconds=0.0)
    result = driver.run(0.5)
    assert result.telemetry["state"] == "normal"
    assert result.telemetry["active_alerts"] == []
    result = driver.run(2.2, probabilities={"smoking": 0.9, "phone_usage": 0.9})
    assert result.telemetry["state"] == "level2"
    assert result.telemetry["active_alerts"] == [{"event_type": "phone_usage", "level": 2}, {"event_type": "smoking", "level": 1}]
    result = driver.run(2.0, face_detected=False, probabilities={"smoking": 0.9, "phone_usage": 0.9})
    assert result.telemetry["state"] == "level3"
    assert {"event_type": "phone_usage", "level": 3} in result.telemetry["active_alerts"]
    result = driver.run(2.0, probabilities={"smoking": 0.0, "phone_usage": 0.0})
    assert result.telemetry["active_alerts"] == []
    assert result.telemetry["state"] == "normal"


def test_flush_emits_open_episode():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.0, face_detected=False)
    driver.run(4.0, face_detected=False)
    assert driver.events_of("no_face") == []
    events = driver.analyzer.flush()
    assert len(events) == 1
    assert events[0].level == 1
    assert events[0].duration_seconds == pytest.approx(5.9)


def test_event_payload_shape():
    driver = Driver(calibration_seconds=0.0)
    driver.run(2.5, probabilities={"smoking": 0.7})
    payload = driver.events_of("smoking")[0].to_payload()
    assert set(payload) == {"client_event_id", "event_type", "level", "confidence", "duration_seconds", "metrics"}
    assert payload["event_type"] == "smoking"
    assert payload["level"] == 1
    assert len(payload["client_event_id"]) == 36


def test_calibration_rejects_turned_head_and_closed_eye_samples():
    driver = Driver(calibration_seconds=3.0)
    driver.run(2.0, features=face(yaw=-24.7, pitch=4.0, ear=0.07))
    driver.run(1.5, features=face(yaw=2.0, pitch=29.0))
    assert driver.analyzer.is_calibrating
    driver.run(3.0, features=face(yaw=3.0, pitch=6.0))
    assert driver.analyzer.calibrated
    assert driver.analyzer.calibration_source == "samples"
    assert driver.analyzer.neutral_yaw == pytest.approx(3.0)
    assert driver.analyzer.neutral_pitch == pytest.approx(6.0)
    driver.run(3.0, features=face(yaw=3.0, pitch=6.0))
    assert driver.alerts_of("head_turned") == []
    assert driver.events_of("head_turned") == []


def test_calibration_waits_for_enough_valid_samples_then_uses_their_median():
    driver = Driver(calibration_seconds=3.0)
    driver.run(2.8, features=face(yaw=28.0))
    driver.run(1.0, features=face(yaw=8.0, pitch=-4.0))
    assert driver.analyzer.is_calibrating
    driver.run(0.6, features=face(yaw=10.0, pitch=-2.0))
    assert driver.analyzer.calibrated
    assert driver.analyzer.neutral_yaw == pytest.approx(8.0)
    assert driver.analyzer.neutral_pitch == pytest.approx(-4.0)


def test_calibration_uses_stable_pose_after_limit_counting_only_face_time():
    driver = Driver(calibration_seconds=3.0, calibration_max_seconds=6.0)
    driver.run(4.0, features=face(yaw=26.0, pitch=3.0))
    driver.run(20.0, face_detected=False)
    assert driver.analyzer.is_calibrating
    driver.run(0.9, features=face(yaw=26.0, pitch=3.0))
    assert driver.analyzer.is_calibrating
    driver.run(0.3, features=face(yaw=26.0, pitch=3.0))
    assert driver.analyzer.calibrated
    assert driver.analyzer.calibration_source == "stable"
    assert (driver.analyzer.neutral_yaw, driver.analyzer.neutral_pitch) == (26.0, 3.0)


def test_offset_camera_pitch_calibrates_to_stable_pose_and_detects_real_eye_closure():
    driver = Driver(calibration_seconds=3.0, calibration_max_seconds=10.0, head_pitch_threshold_deg=15.0)
    driver.run(60.0, features=face(pitch=20.0))
    assert driver.analyzer.calibration_source == "stable"
    assert driver.analyzer.neutral_pitch == pytest.approx(20.0)
    assert driver.alerts_of("head_turned") == []
    driver.run(5.0, features=face(pitch=20.0, ear=0.05))
    assert {2, 3} <= {level for _, level in driver.alerts_of("drowsiness")}


def test_unstable_pose_falls_back_without_pose_eye_ignore_then_reanchors():
    driver = Driver(calibration_seconds=1.0, calibration_max_seconds=2.0)
    for _ in range(11):
        driver.run(0.1, features=face(yaw=40.0))
        driver.run(0.1, features=face(yaw=-40.0))
    assert driver.analyzer.calibration_source == "fallback"
    assert (driver.analyzer.neutral_yaw, driver.analyzer.neutral_pitch) == (0.0, 0.0)
    result = driver.run(3.0, features=face(pitch=30.0, ear=0.05))
    assert result.eye_ignored is None
    assert 2 in {level for _, level in driver.alerts_of("drowsiness")}
    driver.run(3.5, features=face(yaw=5.0, pitch=4.0))
    assert driver.analyzer.calibration_source == "samples"
    assert driver.analyzer.neutral_yaw == pytest.approx(5.0)
    assert driver.analyzer.neutral_pitch == pytest.approx(4.0)


def test_recalibration_drift_is_bounded_around_anchor():
    driver = Driver(calibration_seconds=1.0)
    driver.run(1.2, features=face(yaw=0.0))
    for second in range(150):
        driver.run(1.0, features=face(yaw=min(75.0, 0.5 * second)))
    assert driver.analyzer.neutral_yaw <= 15.0 + 1e-6
    assert [level for _, level in driver.alerts_of("head_turned")][:3] == [1, 2, 3]
    up = Driver(calibration_seconds=1.0)
    up.run(1.2)
    up.run(50.0, features=face(pitch=-8.0))
    up.run(60.0, features=face(pitch=-16.0))
    assert up.analyzer.neutral_pitch >= -12.5 - 1e-6


def test_recalibration_tracks_offset_camera_but_ignores_head_turns():
    driver = Driver(calibration_seconds=1.0, calibration_max_seconds=2.0)
    driver.run(2.2, features=face(yaw=24.0, pitch=2.0))
    assert driver.analyzer.calibration_source == "stable"
    for _ in range(9):
        driver.run(7.0, features=face(yaw=24.0, pitch=2.0))
        driver.run(3.0, features=face(yaw=70.0, pitch=2.0))
    assert driver.analyzer.neutral_yaw == pytest.approx(24.0)
    assert driver.analyzer.neutral_pitch == pytest.approx(2.0)
    turned_alerts = len(driver.alerts_of("head_turned"))
    driver.run(2.5, features=face(yaw=24.0, pitch=2.0))
    assert len(driver.alerts_of("head_turned")) == turned_alerts
    driver.run(2.5, features=face(yaw=-10.0, pitch=2.0))
    assert len(driver.alerts_of("head_turned")) == turned_alerts + 1


def test_recalibration_disabled_keeps_initial_neutral():
    driver = Driver(calibration_seconds=1.0, recalibration_window_seconds=0.0)
    driver.run(1.2, features=face(yaw=0.0))
    driver.run(80.0, features=face(yaw=20.0))
    assert driver.analyzer.neutral_yaw == pytest.approx(0.0)


def test_head_down_eye_closure_not_counted_for_drowsiness_or_perclos(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EYE_POSE_IGNORE_MAX_SECONDS", None)
    driver = Driver(calibration_seconds=1.0, perclos_window_seconds=20.0)
    driver.run(1.2, features=face(pitch=2.0))
    driver.run(12.0, features=face(pitch=2.0))
    perclos_before = driver.results[-1].telemetry["perclos"]
    result = driver.run(8.0, features=face(pitch=30.0, ear=0.05), probabilities={"eye_closed": 0.97})
    assert result.eye_ignored == "head_down"
    assert result.conditions["eye_closed"] is False
    assert driver.alerts_of("drowsiness") == []
    assert driver.events_of("drowsiness") == []
    assert result.telemetry["perclos"] == pytest.approx(perclos_before)
    driver.run(4.0, features=face(pitch=5.0, ear=0.05), probabilities={"eye_closed": 0.97})
    assert {2, 3} <= {level for _, level in driver.alerts_of("drowsiness")}


def test_eye_closure_ignored_when_looking_up_with_eyes_open_before():
    driver = Driver(calibration_seconds=1.0)
    driver.run(1.2)
    driver.run(2.0, probabilities={"eye_closed": 0.05})
    result = driver.run(2.5, features=face(pitch=-20.0), probabilities={"eye_closed": 0.97})
    assert result.eye_ignored == "head_up"
    assert driver.alerts_of("drowsiness") == []


def test_eyes_closed_before_head_drop_counts_as_drowsiness_not_head_turn():
    driver = Driver(calibration_seconds=1.0)
    driver.run(1.2)
    driver.run(1.0, features=face(ear=0.05))
    result = driver.run(3.0, features=face(ear=0.05, pitch=30.0))
    assert result.eye_ignored is None
    assert {2, 3} <= {level for _, level in driver.alerts_of("drowsiness")}
    assert driver.alerts_of("head_turned") == []


def test_simultaneous_nod_counted_after_pose_ignore_limit():
    driver = Driver(calibration_seconds=1.0)
    driver.run(3.0)
    started = driver.now + STEP
    driver.run(6.0, features=face(ear=0.05, pitch=20.0))
    drowsy = driver.alerts_of("drowsiness")
    assert drowsy and drowsy[0][1] == 3
    assert drowsy[0][0] - started == pytest.approx(analyzer_module.EYE_POSE_IGNORE_MAX_SECONDS, abs=0.11)
    assert driver.alerts_of("head_turned") == []
    assert driver.results[-1].eye_ignored is None


def test_phone_far_from_face_does_not_block_eye_closure():
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0)
    result = driver.run(4.5, features=face(ear=0.05), probabilities={"phone_usage": 0.9, "phone_usage_near_face": 0.0})
    assert result.eye_ignored is None
    assert {2, 3} <= {level for _, level in driver.alerts_of("drowsiness")}
    assert [level for _, level in driver.alerts_of("phone_usage")] == [2, 3]
    near = Driver(calibration_seconds=0.0)
    near.run(1.0)
    result = near.run(4.0, features=face(ear=0.05), probabilities={"phone_usage": 0.9, "phone_usage_near_face": 0.9})
    assert result.eye_ignored == "phone_usage"
    assert near.alerts_of("drowsiness") == []


def test_pose_only_face_counts_head_turn_but_not_eyes_yawn_or_no_face():
    driver = Driver(calibration_seconds=1.0)
    driver.run(1.2)
    pose = {"ear": None, "ear_left": None, "ear_right": None, "mar": None, "yaw": 75.0, "pitch": 0.0, "roll": 0.0, "pose_only": True}
    result = driver.run(6.5, features=pose, probabilities={"eye_closed": 0.99, "yawn": 0.99})
    assert [level for _, level in driver.alerts_of("head_turned")] == [1, 2, 3]
    assert driver.alerts_of("drowsiness") == []
    assert driver.alerts_of("no_face") == []
    assert result.conditions["eye_closed"] is False and result.conditions["yawn_open"] is False
    assert result.telemetry["face_detected"] is True and result.telemetry["ear"] is None
    driver.run(3.0, features=pose, probabilities={"yawn": 0.0})
    assert driver.analyzer.yawn_count == 0


def test_behavior_or_large_yaw_blocks_eye_closure(monkeypatch):
    monkeypatch.setattr(analyzer_module, "EYE_POSE_IGNORE_MAX_SECONDS", None)
    driver = Driver(calibration_seconds=0.0)
    driver.run(1.0)
    driver.run(5.0, features=face(ear=0.05), probabilities={"phone_usage": 0.9})
    assert driver.alerts_of("drowsiness") == []
    assert [level for _, level in driver.alerts_of("phone_usage")] == [2, 3]
    assert driver.results[-1].eye_ignored == "phone_usage"
    other = Driver(calibration_seconds=0.0)
    other.run(1.0)
    other.run(5.0, features=face(ear=0.05, yaw=45.0))
    assert other.alerts_of("drowsiness") == []
    assert other.results[-1].eye_ignored == "head_turned"
    disabled = Driver(calibration_seconds=0.0, eye_closed_max_pitch_down_deg=0.0)
    disabled.run(1.0)
    disabled.run(4.0, features=face(ear=0.05, pitch=40.0))
    assert {2, 3} <= {level for _, level in disabled.alerts_of("drowsiness")}


def test_defaults_tuned_on_real_video_val_split():
    values = default_settings_values()
    assert values["smoothing_window_seconds"] == 0.5
    assert values["episode_gap_tolerance_seconds"] == 1.5
    assert values["eye_closed_prob_threshold"] == 0.6
    assert values["eye_closed_seconds_level2"] == 2.0
    assert values["head_yaw_threshold_deg"] == 30.0
    assert values["head_pitch_threshold_deg"] == 15.0
    assert values["phone_prob_threshold"] == 0.4
    assert values["drinking_prob_threshold"] == 0.3
    assert values["drinking_seconds_level1"] == 3.0


def test_geometric_confidence_formula():
    assert geometric_confidence(30.0, 30.0) == pytest.approx(0.5)
    assert geometric_confidence(45.0, 30.0) == pytest.approx(0.75)
    assert geometric_confidence(90.0, 30.0) == pytest.approx(1.0)
