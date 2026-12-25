"""Synchronous version of the pipeline, for benchmarks and rendering clips."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from visionflow.analytics.engine import AnalyticsEngine
from visionflow.analytics.strip import StripRecorder
from visionflow.config import AppConfig, GeometryConfig
from visionflow.detection.base import BaseDetector
from visionflow.pipeline.live import live_header, pack
from visionflow.pipeline.runner import detect_objects, encode_jpeg
from visionflow.rendering.annotator import Annotator
from visionflow.tracking.bytetrack import ByteTracker
from visionflow.types import Frame, FramePacket, Track


@dataclass(slots=True)
class OfflineResult:
    tracks: list[Track]
    message: bytes  # what /ws/live would have sent
    stage_ms: dict[str, float]


class OfflineProcessor:
    """Runs the same stages as :class:`PipelineRunner`, one frame at a time and without dropping any."""

    def __init__(self, config: AppConfig, geometry: GeometryConfig, detector: BaseDetector) -> None:
        self.config = config
        self.geometry = geometry
        self.detector = detector
        self.tracker = ByteTracker(config.tracker)
        self.engine = AnalyticsEngine(config.analytics, geometry)
        self.strips = StripRecorder()
        self._annotator = Annotator()

    def process(self, frame: Frame, timestamp_ns: int) -> OfflineResult:
        """Everything a frame goes through on its way to the dashboard."""
        config, engine = self.config, self.engine
        height, width = frame.shape[:2]
        marks = [time.perf_counter_ns()]
        detections = detect_objects(self.detector, frame, config)
        marks.append(time.perf_counter_ns())
        tracks = self.tracker.update(detections, timestamp_ns, config.detector.confidence)
        marks.append(time.perf_counter_ns())
        engine.update(tracks, timestamp_ns, width, height, config.analytics)
        marks.append(time.perf_counter_ns())
        self.strips.sync(self.geometry.lines, width, height)
        self.strips.append(frame, tracks, timestamp_ns, epoch=0)
        marks.append(time.perf_counter_ns())
        header = live_header(
            FramePacket(frame, 0, timestamp_ns, 0.0), tracks, engine, config.analytics.alerts, wall=0.0
        )
        message = pack(header, encode_jpeg(frame, config.stream.jpeg_quality, config.stream.max_width))
        marks.append(time.perf_counter_ns())
        stages = ("detect", "track", "analytics", "strip", "encode")
        stage_ms = {name: (marks[i + 1] - marks[i]) / 1e6 for i, name in enumerate(stages)}
        return OfflineResult(tracks, message, stage_ms)

    def annotate(self, frame: Frame, tracks: Sequence[Track]) -> None:
        """Draw the ``/ws/video`` overlays onto ``frame``."""
        config, engine = self.config, self.engine
        snapshot = engine.snapshot()
        if config.overlays.heatmap:
            heat = config.analytics.heatmap
            engine.heatmap.overlay(frame, heat.opacity, heat.colormap)
        self._annotator.draw(
            frame, tracks, engine.trails, self.geometry, snapshot.lines, snapshot.zones, config.overlays
        )
