"""Synchronous version of the pipeline, for benchmarks and rendering clips."""

from __future__ import annotations

import time
from dataclasses import dataclass

from visionflow.analytics.engine import AnalyticsEngine
from visionflow.config import AppConfig, GeometryConfig
from visionflow.detection.base import BaseDetector
from visionflow.pipeline.runner import detect_objects, encode_jpeg
from visionflow.rendering.annotator import Annotator
from visionflow.tracking.bytetrack import ByteTracker
from visionflow.types import Frame


@dataclass(slots=True)
class OfflineResult:
    frame: Frame
    jpeg: bytes
    stage_ms: dict[str, float]


class OfflineProcessor:
    """Runs the same stages as :class:`PipelineRunner`, one frame at a time and without dropping any."""

    def __init__(self, config: AppConfig, geometry: GeometryConfig, detector: BaseDetector) -> None:
        self.config = config
        self.geometry = geometry
        self.detector = detector
        self.tracker = ByteTracker(config.tracker)
        self.engine = AnalyticsEngine(config.analytics, geometry)
        self._annotator = Annotator()

    def process(self, frame: Frame, timestamp_ns: int) -> OfflineResult:
        """``frame`` is annotated in place."""
        config, engine = self.config, self.engine
        height, width = frame.shape[:2]
        marks = [time.perf_counter_ns()]
        detections = detect_objects(self.detector, frame, config)
        marks.append(time.perf_counter_ns())
        tracks = self.tracker.update(detections, timestamp_ns, config.detector.confidence)
        marks.append(time.perf_counter_ns())
        engine.update(tracks, timestamp_ns, width, height, config.analytics)
        marks.append(time.perf_counter_ns())
        snapshot = engine.snapshot()
        if config.overlays.heatmap:
            heat = config.analytics.heatmap
            engine.heatmap.overlay(frame, heat.opacity, heat.colormap)
        self._annotator.draw(
            frame, tracks, engine.trails, self.geometry, snapshot.lines, snapshot.zones, config.overlays
        )
        marks.append(time.perf_counter_ns())
        jpeg = encode_jpeg(frame, config.stream.jpeg_quality, config.stream.max_width)
        marks.append(time.perf_counter_ns())
        stages = ("detect", "track", "analytics", "render", "encode")
        stage_ms = {name: (marks[i + 1] - marks[i]) / 1e6 for i, name in enumerate(stages)}
        return OfflineResult(frame, jpeg, stage_ms)
