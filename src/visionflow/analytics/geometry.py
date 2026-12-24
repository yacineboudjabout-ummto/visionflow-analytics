"""2D geometry primitives. Pure functions; image coordinates (y grows downwards)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

Point = tuple[float, float]


def cross(o: Point, a: Point, b: Point) -> float:
    """Z component of ``(a - o) x (b - o)``.

    Positive when ``b`` lies on the right-hand side of the ray ``o -> a`` as seen on screen.
    """
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def signed_distance(a: Point, b: Point, p: Point) -> float:
    """Perpendicular distance of ``p`` from the infinite line ``a -> b``; positive on the right-hand side."""
    length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    return cross(a, b, p) / length if length > 0 else 0.0


def segment_crosses(p: Point, q: Point, a: Point, b: Point) -> bool:
    """Whether a step ``p -> q`` crosses the segment ``a-b``.

    The test is half-open: a point exactly on the line belongs to the left side. A path that lands on
    the line and then continues is therefore counted exactly once.
    """
    if (cross(a, b, p) > 0) == (cross(a, b, q) > 0):
        return False
    side_a, side_b = cross(p, q, a), cross(p, q, b)
    return side_a == 0 or side_b == 0 or (side_a > 0) != (side_b > 0)


def segments_intersect(p: Point, q: Point, a: Point, b: Point) -> bool:
    """Closed segment intersection, including touching and collinear overlap."""
    d1, d2 = cross(a, b, p), cross(a, b, q)
    d3, d4 = cross(p, q, a), cross(p, q, b)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and 0 not in (d1, d2, d3, d4):
        return True

    def on_segment(s: Point, e: Point, r: Point) -> bool:
        return min(s[0], e[0]) <= r[0] <= max(s[0], e[0]) and min(s[1], e[1]) <= r[1] <= max(s[1], e[1])

    return (
        (d1 == 0 and on_segment(a, b, p))
        or (d2 == 0 and on_segment(a, b, q))
        or (d3 == 0 and on_segment(p, q, a))
        or (d4 == 0 and on_segment(p, q, b))
    )


def polygon_area(polygon: Sequence[Point]) -> float:
    pts = np.asarray(polygon, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def polygon_is_simple(polygon: Sequence[Point]) -> bool:
    """True when no two non-adjacent edges touch."""
    n = len(polygon)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if segments_intersect(polygon[i], polygon[(i + 1) % n], polygon[j], polygon[(j + 1) % n]):
                return False
    return True


def polygon_contour(polygon: Sequence[Point], width: int, height: int) -> NDArray[np.float32]:
    """Scale a normalised polygon to a pixel contour usable by OpenCV."""
    return np.asarray([(x * width, y * height) for x, y in polygon], dtype=np.float32).reshape(-1, 1, 2)


def point_in_polygon(contour: NDArray[np.float32], point: Point) -> bool:
    """Boundary points count as inside."""
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0
