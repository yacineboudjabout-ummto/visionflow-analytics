"""Exponentially decaying motion density map."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np
from numpy.typing import NDArray

from visionflow.types import NS_PER_S, Frame

_SCALE_TAU_S = 0.3
_COLORMAPS = {"TURBO": cv2.COLORMAP_TURBO, "INFERNO": cv2.COLORMAP_INFERNO}


class MotionHeatmap:
    """Accumulates Gaussian splats on a low-resolution ``float32`` grid.

    Both the deposit and the decay are scaled by elapsed time, so the picture does not depend on the
    processing frame rate. The grid is upsampled only when it is drawn.
    """

    def __init__(self, grid_width: int = 160, sigma: float = 3.0) -> None:
        self._grid_width = grid_width
        radius = max(1, int(np.ceil(sigma * 3)))
        axis = np.arange(-radius, radius + 1, dtype=np.float32)
        bell = np.exp(-(axis**2) / (2 * sigma**2))
        self._kernel: NDArray[np.float32] = np.outer(bell, bell).astype(np.float32)
        self._radius = radius
        self._grid: NDArray[np.float32] | None = None
        self._last_ns: int | None = None
        self._scale = 0.0

    @property
    def grid(self) -> NDArray[np.float32] | None:
        return self._grid

    def reset(self) -> None:
        self._grid = None
        self._last_ns = None
        self._scale = 0.0

    def update(
        self,
        points: Iterable[tuple[float, float, float]],
        timestamp_ns: int,
        width: int,
        height: int,
        half_life_s: float,
    ) -> None:
        """Decay the map, then deposit ``(x, y, weight)`` points given in frame pixels."""
        shape = (max(1, round(self._grid_width * height / width)), self._grid_width)
        if self._grid is None or self._grid.shape != shape:
            self._grid = np.zeros(shape, dtype=np.float32)
            self._last_ns = None
        # A pause (or a clock restart) must neither erase the map nor deposit a huge spike.
        elapsed = 1 / 30 if self._last_ns is None else (timestamp_ns - self._last_ns) / NS_PER_S
        dt = min(max(elapsed, 0.0), 1.0)
        self._last_ns = timestamp_ns

        self._grid *= np.float32(0.5 ** (dt / half_life_s))
        rows, cols = shape
        r = self._radius
        for x, y, weight in points:
            gx, gy = int(x * cols / width), int(y * rows / height)
            x0, x1 = max(gx - r, 0), min(gx + r + 1, cols)
            y0, y1 = max(gy - r, 0), min(gy + r + 1, rows)
            if x0 >= x1 or y0 >= y1:
                continue
            self._grid[y0:y1, x0:x1] += (weight * dt) * self._kernel[
                y0 - gy + r : y1 - gy + r, x0 - gx + r : x1 - gx + r
            ]
        # Follow the peak smoothly, so one new hotspot does not dim the whole map at once.
        peak = float(self._grid.max())
        eased = self._scale + (peak - self._scale) * dt / (dt + _SCALE_TAU_S)
        self._scale = peak if self._scale == 0 else max(peak * 0.5, eased)

    def level(self) -> NDArray[np.float32] | None:
        """The map scaled to 0..1, or None while it is empty."""
        if self._grid is None or self._scale < 1e-4:
            return None
        # The square root lifts faint paths.
        return np.asarray(np.sqrt(np.clip(self._grid / self._scale, 0.0, 1.0)), dtype=np.float32)

    def overlay(self, frame: Frame, opacity: float, colormap: str = "TURBO") -> None:
        """Blend the map into ``frame`` in place. Empty areas stay untouched."""
        level: NDArray[np.float32] | None = self.level()
        if level is None or opacity <= 0:
            return
        height, width = frame.shape[:2]

        # Work at half resolution: the field is smooth, and this is several times cheaper.
        half = (max(1, width // 2), max(1, height // 2))
        level = np.asarray(cv2.resize(level, half, interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        color = cv2.applyColorMap((level * 255).astype(np.uint8), _COLORMAPS[colormap])
        alpha = np.clip(level * 1.6 - 0.12, 0.0, 1.0).astype(np.float32) * np.float32(opacity)
        color = cv2.resize(color, (width, height), interpolation=cv2.INTER_LINEAR)
        alpha = np.asarray(
            cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR), dtype=np.float32
        )
        cv2.blendLinear(color, frame, alpha, 1.0 - alpha, frame)
