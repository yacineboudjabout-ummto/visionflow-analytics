import pytest

from visionflow.analytics.geometry import (
    cross,
    point_in_polygon,
    polygon_area,
    polygon_contour,
    polygon_is_simple,
    segment_crosses,
    segments_intersect,
    signed_distance,
)

A, B = (0.0, 0.0), (10.0, 0.0)  # a line pointing right on screen


def test_orientation_is_positive_on_the_right_hand_side() -> None:
    assert cross(A, B, (5, 3)) > 0  # below the line, y grows downwards
    assert cross(A, B, (5, -3)) < 0
    assert cross(A, B, (20, 0)) == 0


def test_signed_distance_is_perpendicular() -> None:
    assert signed_distance(A, B, (100, 4)) == pytest.approx(4)
    assert signed_distance(A, B, (5, -2.5)) == pytest.approx(-2.5)
    assert signed_distance(A, A, (5, 5)) == 0


def test_step_must_cross_the_segment_not_its_extension() -> None:
    assert segment_crosses((5, -1), (5, 1), A, B)
    assert not segment_crosses((15, -1), (15, 1), A, B)
    assert not segment_crosses((5, 1), (6, 2), A, B)


def test_landing_on_the_line_and_leaving_counts_once() -> None:
    steps = [((5, -2), (5, 0)), ((5, 0), (5, 2))]
    assert sum(segment_crosses(p, q, A, B) for p, q in steps) == 1
    touch_and_return = [((5, -2), (5, 0)), ((5, 0), (5, -2))]
    assert sum(segment_crosses(p, q, A, B) for p, q in touch_and_return) == 0


@pytest.mark.parametrize(
    ("p", "q", "expected"),
    [((5, -5), (5, 5), True), ((10, 0), (12, 3), True), ((3, 0), (20, 0), True), ((11, 0), (20, 0), False)],
)
def test_closed_segment_intersection(p: tuple, q: tuple, expected: bool) -> None:
    assert segments_intersect(p, q, A, B) is expected


def test_polygon_helpers() -> None:
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    bow_tie = [(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)]
    assert polygon_area(square) == pytest.approx(1.0)
    assert polygon_is_simple(square)
    assert not polygon_is_simple(bow_tie)
    assert polygon_is_simple(square[:3])


def test_point_in_concave_polygon() -> None:
    # An L shape: the notch at the top right is outside.
    contour = polygon_contour([(0, 0), (0.5, 0), (0.5, 0.5), (1, 0.5), (1, 1), (0, 1)], 200, 100)
    assert point_in_polygon(contour, (50, 25))
    assert point_in_polygon(contour, (150, 75))
    assert not point_in_polygon(contour, (150, 25))
    assert point_in_polygon(contour, (0, 0))  # the boundary is inside
