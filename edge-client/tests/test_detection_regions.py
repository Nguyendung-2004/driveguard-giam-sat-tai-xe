import numpy as np
import pytest

from dgcore.detection import box_in_regions, detection_near_face_probabilities, detection_signal_probabilities, signal_region_boxes
from dgcore.face_geometry import FaceObservation, face_box, region_boxes


def observation():
    points = np.zeros((478, 3), dtype=np.float32)
    points[:, 0] = np.linspace(300, 340, 478)
    points[:, 1] = np.linspace(100, 140, 478)
    return FaceObservation(points=points, image_width=640, image_height=480)


SPEC = {
    "classes": ["phone", "cigarette", "drink"],
    "class_to_signal": {"phone": "phone_usage", "cigarette": "smoking", "drink": "drinking"},
    "signal_region": {"phone": "driver_zone", "cigarette": "face_wide", "drink": "any"},
    "signal_region_without_face": {"cigarette": "any"},
}


def detection(class_name, box, confidence=0.7):
    return {"class_name": class_name, "confidence": confidence, "box": list(box)}


def test_existing_regions_unchanged():
    points = observation().points
    assert signal_region_boxes(points, "face_wide") == region_boxes(points, "face_wide")
    assert signal_region_boxes(points, "face") == [face_box(points, 1.25)]


def test_driver_zone_covers_lap_below_face_but_not_far_side():
    points = observation().points
    zone = signal_region_boxes(points, "driver_zone")
    assert len(zone[0]) == 4
    assert box_in_regions([310, 230, 330, 250], zone)
    assert not box_in_regions([310, 230, 330, 250], signal_region_boxes(points, "face_wide"))
    assert not box_in_regions([560, 100, 600, 140], zone)


def test_signal_probabilities_respect_region_and_without_face_rule():
    items = [detection("phone", (310, 230, 330, 250)), detection("phone", (600, 400, 630, 430), 0.9), detection("cigarette", (315, 150, 325, 160), 0.5), detection("drink", (10, 10, 30, 30), 0.6)]
    with_face = detection_signal_probabilities(items, SPEC, observation())
    assert with_face == {"phone_usage": pytest.approx(0.7), "smoking": pytest.approx(0.5), "drinking": pytest.approx(0.6)}
    without_face = detection_signal_probabilities(items, SPEC, None)
    assert without_face == {"smoking": pytest.approx(0.5), "drinking": pytest.approx(0.6)}


def test_near_face_probabilities_only_count_boxes_around_face():
    items = [detection("phone", (310, 230, 330, 250), 0.9), detection("cigarette", (315, 150, 325, 160), 0.5)]
    near = detection_near_face_probabilities(items, SPEC, observation())
    assert near == {"phone_usage_near_face": 0.0, "smoking_near_face": pytest.approx(0.5), "drinking_near_face": 0.0}
    assert detection_near_face_probabilities(items, SPEC, None) == {"phone_usage_near_face": 0.0, "smoking_near_face": 0.0, "drinking_near_face": 0.0}
