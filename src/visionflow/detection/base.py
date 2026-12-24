"""Detector interface and factory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import psutil

from visionflow.config import DetectorConfig
from visionflow.types import Detection, Frame


class DetectorError(RuntimeError):
    """The detector could not be loaded."""


@runtime_checkable
class BaseDetector(Protocol):
    backend: str
    device: str

    def warmup(self, width: int, height: int) -> None:
        """Run once at the real input size, so the first live frame does not pay lazy-init costs."""
        ...

    def detect(
        self, frame: Frame, confidence: float, iou: float, class_ids: Sequence[int]
    ) -> list[Detection]:
        """Detect objects in a BGR frame. Boxes are in the frame's own pixel coordinates."""
        ...


def resolve_cpu_threads(requested: int) -> int:
    """Convolutions gain nothing from SMT siblings, so default to the physical core count."""
    return requested or psutil.cpu_count(logical=False) or psutil.cpu_count() or 1


def create_detector(config: DetectorConfig) -> BaseDetector:
    """Build the configured detector. Heavy runtimes are imported only when selected."""
    if config.backend == "onnx":
        from visionflow.detection.onnx_detector import OnnxDetector

        return OnnxDetector(config)
    from visionflow.detection.yolo_detector import YoloDetector

    return YoloDetector(config)
