"""Tracker interface."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from visionflow.types import Detection, Track


@runtime_checkable
class BaseTracker(Protocol):
    def update(
        self, detections: Sequence[Detection], timestamp_ns: int, high_threshold: float
    ) -> list[Track]:
        """Consume one frame of detections and return the tracks visible in it.

        ``detections`` must include low-confidence boxes; ``high_threshold`` is where they are split.
        """
        ...

    def reset(self) -> None:
        """Forget all tracks. Identifiers are never reused within a tracker's lifetime."""
        ...
