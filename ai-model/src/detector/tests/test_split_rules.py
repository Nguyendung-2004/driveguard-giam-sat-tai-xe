import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import UnionFind, group_split, hamming, near_duplicate_pairs
from prepare_dataset import pseudo_in_regions, strip_roboflow, video_key


def test_group_split_keeps_groups_intact_and_ratios():
    rng = random.Random(1)
    keys = []
    strata = []
    for group in range(600):
        size = rng.randint(1, 12)
        stratum = "a" if group % 3 else "b"
        keys += [f"g{group}"] * size
        strata += [stratum] * size
    splits = group_split(keys, stratify=strata, seed=7)
    by_group = defaultdict(set)
    for key, split in zip(keys, splits):
        by_group[key].add(split)
    assert all(len(values) == 1 for values in by_group.values())
    for stratum in {"a", "b"}:
        counts = Counter(split for split, s in zip(splits, strata) if s == stratum)
        total = sum(counts.values())
        assert abs(counts["train"] / total - 0.70) < 0.03
        assert abs(counts["val"] / total - 0.15) < 0.03
        assert abs(counts["test"] / total - 0.15) < 0.03


def test_group_split_is_deterministic():
    keys = [f"g{i % 50}" for i in range(400)]
    assert group_split(keys, seed=3) == group_split(keys, seed=3)


def test_strip_roboflow_and_video_key_examples():
    assert strip_roboflow("img_569_jpg.rf.619b11a95bb6eb83ba41097de3b4f42d.jpg") == "img_569"
    assert strip_roboflow("20260415_193433_img_0803.jpg") == "20260415_193433_img_0803"
    assert video_key("img_569") == "img_569"
    assert video_key("image3431_png") == "image3431_png"
    assert video_key("sirasafe_train_texting-tony-002") == "sirasafe_train_texting-tony"
    assert video_key("drmon_train_gB_10_s2_rgb_hands_mp4-121") == "drmon_train_gB_10_s2_rgb_hands"
    assert video_key(strip_roboflow("5_6312304681787852805-1-_mp4-530_jpg.rf.abc.jpg")) == "5_6312304681787852805-1-"
    assert video_key("open_1420") == "open_1420"


def test_pseudo_in_regions_filters_class_threshold_and_position():
    region = [100, 100, 200, 200]
    detections = [
        {"class_name": "phone", "confidence": 0.9, "box": [140, 140, 160, 170]},
        {"class_name": "phone", "confidence": 0.1, "box": [140, 140, 160, 170]},
        {"class_name": "drink", "confidence": 0.9, "box": [140, 140, 160, 170]},
        {"class_name": "phone", "confidence": 0.9, "box": [400, 400, 420, 430]},
        {"class_name": "phone", "confidence": 0.9, "box": [0, 0, 400, 400]},
    ]
    kept = pseudo_in_regions(detections, "phone", [region], 0.25, 1.2)
    assert [d["box"] for d in kept] == [[140, 140, 160, 170]]


def test_near_duplicate_pairs_and_union_find():
    base = 0x0F0F0F0F0F0F0F0F
    hashes = [base, base ^ 0b111, base ^ ((1 << 20) - 1), 0]
    pairs = near_duplicate_pairs(hashes, 6)
    assert (0, 1, 3) in pairs
    assert all(distance == hamming(hashes[a], hashes[b]) for a, b, distance in pairs)
    assert not any({a, b} == {0, 2} for a, b, _ in pairs)
    union = UnionFind(4)
    for a, b, _ in pairs:
        union.union(a, b)
    assert union.find(0) == union.find(1)
    assert union.find(0) != union.find(2)
