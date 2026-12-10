import pytest

from config import DANGER_SCORES, FOCAL_LENGTH, REAL_WIDTHS
from hazard.scorer import aggregate_score, estimate_distance, hazard_score


def test_distance_follows_pinhole_model():
    # distance = real_width * focal_length / pixel_width
    assert estimate_distance("car", 100) == pytest.approx(REAL_WIDTHS["car"] * FOCAL_LENGTH / 100)


def test_closer_object_means_larger_pixel_width_and_smaller_distance():
    assert estimate_distance("person", 200) < estimate_distance("person", 100)


@pytest.mark.parametrize("cls,width", [("tree", 100), ("car", 0)])
def test_unknown_class_or_zero_width_has_no_distance(cls, width):
    assert estimate_distance(cls, width) is None
    assert hazard_score(cls, width) == 0.0


def test_hazard_is_danger_over_distance():
    expected = DANGER_SCORES["car"] / estimate_distance("car", 150)
    assert hazard_score("car", 150) == pytest.approx(expected)


def test_closer_hazard_scores_higher():
    assert hazard_score("car", 300) > hazard_score("car", 100)


def test_aggregate_sums_and_rounds_to_two_places():
    objs = [("car", 120), ("person", 80), ("unknown", 50)]
    expected = round(hazard_score("car", 120) + hazard_score("person", 80), 2)
    assert aggregate_score(objs) == expected
    assert aggregate_score([]) == 0
