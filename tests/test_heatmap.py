import numpy as np
import pytest

from conftest import at
from visionflow.analytics.heatmap import MotionHeatmap


def test_deposit_lands_where_the_object_is() -> None:
    heatmap = MotionHeatmap(grid_width=160, sigma=3)
    heatmap.update([(640, 180, 1.0)], at(0), 1280, 720, half_life_s=10)
    assert heatmap.grid is not None
    assert heatmap.grid.dtype == np.float32
    assert heatmap.grid.shape == (90, 160)
    assert np.unravel_index(heatmap.grid.argmax(), heatmap.grid.shape) == (22, 80)


def test_decays_by_half_over_one_half_life() -> None:
    heatmap = MotionHeatmap()
    heatmap.update([(640, 360, 1.0)], at(0), 1280, 720, 2.0)
    before = heatmap.grid.max()
    for i in range(1, 21):
        heatmap.update([], at(i * 0.1), 1280, 720, 2.0)
    assert heatmap.grid.max() == pytest.approx(before / 2, rel=1e-3)


def test_accumulation_does_not_depend_on_the_frame_rate() -> None:
    def total(fps: int) -> float:
        heatmap = MotionHeatmap()
        for i in range(fps * 4 + 1):
            heatmap.update([(640, 360, 1.0)], at(i / fps), 1280, 720, 5.0)
        return float(heatmap.grid.max())

    assert total(10) == pytest.approx(total(30), rel=0.02)


def test_a_long_pause_neither_wipes_nor_spikes_the_map() -> None:
    heatmap = MotionHeatmap()
    for i in range(30):
        heatmap.update([(640, 360, 1.0)], at(i / 30), 1280, 720, 5.0)
    before = heatmap.grid.max()
    heatmap.update([(640, 360, 1.0)], at(3600), 1280, 720, 5.0)
    assert 0.8 * before < heatmap.grid.max() < before + 1.1


@pytest.mark.parametrize("point", [(0, 0), (1279, 719), (-500, 100), (5000, 5000)])
def test_edges_and_outside_points_are_safe(point: tuple[float, float]) -> None:
    heatmap = MotionHeatmap()
    heatmap.update([(*point, 1.0)], at(0), 1280, 720, 5.0)
    assert np.isfinite(heatmap.grid).all()


def test_overlay_changes_only_warm_areas() -> None:
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    original = frame.copy()
    heatmap = MotionHeatmap()
    heatmap.overlay(frame, 0.5)
    np.testing.assert_array_equal(frame, original)  # nothing accumulated yet
    heatmap.update([(100, 100, 1.0)], at(0), 640, 360, 5.0)
    heatmap.overlay(frame, 0.0)
    np.testing.assert_array_equal(frame, original)
    for colormap in ("TURBO", "INFERNO"):
        frame = original.copy()
        heatmap.overlay(frame, 0.5, colormap)
        assert np.abs(frame[100, 100].astype(int) - 100).max() > 20
        assert np.abs(frame[300, 600].astype(int) - 100).max() <= 1


def test_reset() -> None:
    heatmap = MotionHeatmap()
    heatmap.update([(1, 1, 1.0)], at(0), 100, 100, 5.0)
    heatmap.reset()
    assert heatmap.grid is None
