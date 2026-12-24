"""Constant-velocity Kalman filter over bounding boxes, batched with NumPy.

State:       ``[cx, cy, a, h, vcx, vcy, va, vh]`` (centre, aspect ratio w/h, height, and velocities)
Measurement: ``[cx, cy, a, h]``

Time is expressed in units of a nominal 30 Hz frame. ``dt`` may be fractional or greater than one, so
the motion model stays correct when frames are dropped or the frame rate varies.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

NOMINAL_HZ = 30.0
_STD_POSITION = 1.0 / 20.0
_STD_VELOCITY = 1.0 / 160.0


class KalmanFilter:
    _H = np.eye(4, 8)

    def initiate(self, measurement: Array) -> tuple[Array, Array]:
        h = measurement[3]
        mean = np.concatenate([measurement, np.zeros(4)])
        std = np.array(
            [
                2 * _STD_POSITION * h,
                2 * _STD_POSITION * h,
                1e-2,
                2 * _STD_POSITION * h,
                10 * _STD_VELOCITY * h,
                10 * _STD_VELOCITY * h,
                1e-5,
                10 * _STD_VELOCITY * h,
            ]
        )
        return mean, np.diag(std**2)

    def predict(self, means: Array, covariances: Array, dt: float) -> tuple[Array, Array]:
        """Advance ``N`` states (``N x 8`` and ``N x 8 x 8``) by ``dt`` nominal frames."""
        if len(means) == 0:
            return means, covariances
        f = np.eye(8)
        f[np.arange(4), np.arange(4, 8)] = dt
        h = means[:, 3]
        std = np.empty((len(means), 8))
        std[:, [0, 1, 3]] = (_STD_POSITION * h)[:, None]
        std[:, 2] = 1e-2
        std[:, [4, 5, 7]] = (_STD_VELOCITY * h)[:, None]
        std[:, 6] = 1e-5
        q = np.zeros_like(covariances)
        q[:, np.arange(8), np.arange(8)] = std**2 * dt
        return means @ f.T, f @ covariances @ f.T + q

    def update(self, mean: Array, covariance: Array, measurement: Array) -> tuple[Array, Array]:
        h = mean[3]
        r = np.diag(np.array([_STD_POSITION * h, _STD_POSITION * h, 1e-1, _STD_POSITION * h]) ** 2)
        s = self._H @ covariance @ self._H.T + r
        gain = np.linalg.solve(s, self._H @ covariance).T
        mean = mean + gain @ (measurement - self._H @ mean)
        # Joseph form keeps the covariance symmetric positive definite over long tracks.
        i_kh = np.eye(8) - gain @ self._H
        return mean, i_kh @ covariance @ i_kh.T + gain @ r @ gain.T
