import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from evaluate_detector import center_in
from export_onnx import box_iou, match_detections


def test_box_iou_known_values():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(box_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-9


def test_match_detections_requires_same_class_and_counts_high_iou():
    reference = [
        {"class_name": "phone", "box": [0, 0, 100, 100]},
        {"class_name": "drink", "box": [200, 200, 260, 300]},
    ]
    candidate = [
        {"class_name": "phone", "box": [1, 1, 100, 100]},
        {"class_name": "phone", "box": [200, 200, 260, 300]},
    ]
    matched, ious = match_detections(reference, candidate, iou_threshold=0.9)
    assert matched == 1
    assert len(ious) == 1 and ious[0] > 0.97


def test_match_detections_uses_each_candidate_once():
    reference = [{"class_name": "phone", "box": [0, 0, 10, 10]}, {"class_name": "phone", "box": [0, 0, 10, 10]}]
    candidate = [{"class_name": "phone", "box": [0, 0, 10, 10]}]
    matched, _ = match_detections(reference, candidate)
    assert matched == 1


def test_center_in_with_expansion():
    region = [100, 100, 200, 200]
    assert center_in([140, 140, 160, 160], region)
    assert center_in([195, 150, 215, 150], region, expand=1.2)
    assert not center_in([215, 150, 235, 150], region, expand=1.2)
