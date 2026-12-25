"""The background pipeline.

::

    capture thread --(drop-oldest)--> inference thread --(blocking)--> analytics thread --> Broadcaster

Frames are only ever dropped at the first hop. Once a frame has been tracked it always reaches the
analytics stage, so counts cannot be lost to backpressure further down.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import cv2
import numpy as np

from visionflow.analytics.engine import AnalyticsEngine, FrameEvents
from visionflow.analytics.strip import StripRecorder
from visionflow.config import AppConfig, ConfigStore, DetectorConfig, load_geometry, mask_credentials
from visionflow.detection.base import BaseDetector, DetectorError, create_detector
from visionflow.ingestion.capture import (
    SourceError,
    ThreadedCapture,
    classify_source,
    downscale,
    open_source,
    webcam_index,
)
from visionflow.pipeline.broadcast import Broadcaster
from visionflow.pipeline.live import live_header, pack
from visionflow.pipeline.metrics import PipelineMetrics, SystemMonitor
from visionflow.rendering.annotator import Annotator, Hud
from visionflow.storage.database import AnalyticsStore
from visionflow.tracking.base import BaseTracker
from visionflow.tracking.bytetrack import ByteTracker
from visionflow.types import NS_PER_S, Detection, Frame, FramePacket, Telemetry, Track

logger = logging.getLogger(__name__)

PipelineStatus = Literal["starting", "running", "error", "stopped"]
DetectorFactory = Callable[[DetectorConfig], BaseDetector]

_MAX_CONSECUTIVE_FAILURES = 30
_ALERT_HIGHLIGHT_NS = 3 * NS_PER_S
_HEATMAP_INTERVAL_NS = NS_PER_S // 4


def detect_objects(detector: BaseDetector, frame: Frame, config: AppConfig) -> list[Detection]:
    """Run detection down to the tracker's low threshold: ByteTrack needs the weak boxes too."""
    return detector.detect(
        frame, config.tracker.low_threshold, config.detector.iou, config.detector.class_ids
    )


def encode_jpeg(frame: Frame, quality: int, max_width: int) -> bytes:
    ok, data = cv2.imencode(".jpg", downscale(frame, max_width), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


@dataclass(slots=True)
class _TrackedFrame:
    packet: FramePacket
    tracks: list[Track]


class PipelineRunner:
    def __init__(
        self,
        store: ConfigStore,
        detector_factory: DetectorFactory = create_detector,
        tracker: BaseTracker | None = None,
    ) -> None:
        config = store.current
        self.store = store
        self.frames: Broadcaster[bytes] = Broadcaster()  # annotated JPEGs, for /ws/video
        self.live: Broadcaster[bytes] = Broadcaster()  # clean frames with their data, for the dashboard
        self.heatmaps: Broadcaster[bytes] = Broadcaster()
        self.strip_ticks: Broadcaster[int] = Broadcaster()  # "there are new columns"
        self.metrics = PipelineMetrics()
        self.system = SystemMonitor()
        self.engine = AnalyticsEngine(config.analytics, load_geometry(config.analytics))
        self.strips = StripRecorder()
        self.database = AnalyticsStore(config.storage)
        self._detector_factory = detector_factory
        self._detector: BaseDetector | None = None
        self._tracker: BaseTracker = tracker or ByteTracker(config.tracker)
        self._annotator = Annotator()
        self._epochs = itertools.count(1)
        self._source_config = config.source
        self._capture = ThreadedCapture(config.source, self._epochs)
        self._tracked: queue.Queue[_TrackedFrame] = queue.Queue(maxsize=2)
        self._min_epoch = 0
        self._stop = threading.Event()
        self._source_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._recent: deque[dict[str, Any]] = deque(maxlen=50)
        self._event_ids = itertools.count(1)
        self._alerting: dict[str, int] = {}
        self._last_heatmap_ns = 0
        self._started_at = time.monotonic()
        self._last_telemetry_save = time.monotonic()
        self.status: PipelineStatus = "starting"
        self.error: str | None = None

    # -- lifecycle -------------------------------------------------------------------------

    def start(self) -> None:
        self._started_at = time.monotonic()
        self._threads = [
            threading.Thread(target=self._guard, args=(self._inference_loop,), name="inference", daemon=True),
            threading.Thread(target=self._guard, args=(self._analytics_loop,), name="analytics", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._capture.stop()
        for thread in self._threads:
            thread.join(10.0)
        self._store_open_visits()
        self.database.close()
        if self.status != "error":
            self.status = "stopped"

    def _store_open_visits(self) -> None:
        for transition in self.engine.close_visits(time.monotonic_ns()):
            self.database.add_dwell(transition)

    def _guard(self, loop: Callable[[], None]) -> None:
        try:
            loop()
        except Exception as exc:
            self.error = str(exc) if isinstance(exc, DetectorError) else f"{type(exc).__name__}: {exc}"
            self.status = "error"
            if isinstance(exc, DetectorError):
                logger.error("%s", exc)
            else:
                logger.exception("Pipeline thread stopped")

    # -- worker threads --------------------------------------------------------------------

    def _inference_loop(self) -> None:
        detector = self._detector_factory(self.store.current.detector)
        self._detector = detector
        if detector.device == "cuda":
            self.system.enable_gpu()
        # Capture starts after the model is ready; otherwise the first seconds of a file would be skipped.
        warm_size: tuple[int, int] | None = None
        with self._source_lock:
            if not self._stop.is_set():
                self._capture.start()
            self.status = "running"

        epoch: int | None = None
        failures = 0
        while not self._stop.is_set():
            packet = self._capture.get(timeout=0.2)
            if packet is None or packet.epoch < self._min_epoch:
                continue
            size = (packet.frame.shape[1], packet.frame.shape[0])
            if size != warm_size:
                detector.warmup(*size)
                warm_size = size
                continue  # this frame went stale during the warm-up
            if packet.epoch != epoch:
                self._tracker.reset()
                epoch = packet.epoch
            config = self.store.current
            try:
                with self.metrics.measure("detect"):
                    detections = detect_objects(detector, packet.frame, config)
                with self.metrics.measure("track"):
                    tracks = self._tracker.update(detections, packet.timestamp_ns, config.detector.confidence)
                failures = 0
            except Exception:
                failures += 1
                logger.exception("Inference failed on frame %d", packet.frame_id)
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    raise
                continue
            item = _TrackedFrame(packet, tracks)
            while not self._stop.is_set():
                try:
                    self._tracked.put(item, timeout=0.2)
                    break
                except queue.Full:
                    if self.status == "error":  # the analytics thread is gone
                        return

    def _analytics_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._tracked.get(timeout=0.2)
            except queue.Empty:
                continue
            packet = item.packet
            config = self.store.current
            height, width = packet.frame.shape[:2]
            # switch_source() raises _min_epoch before it resets the engine, so checking under the engine's
            # lock guarantees that a frame from the old source is never counted after the reset.
            with self.engine.lock:
                if packet.epoch < self._min_epoch:
                    continue
                wall = time.time() - (time.monotonic_ns() - packet.timestamp_ns) / NS_PER_S
                with self.metrics.measure("analytics"):
                    events = self.engine.update(
                        item.tracks, packet.timestamp_ns, width, height, config.analytics, packet.epoch, wall
                    )
                with self.metrics.measure("strip"):
                    self.strips.sync(self.engine.geometry.lines, width, height)
                    self._publish_events(events, packet.timestamp_ns)
                    self.strips.append(packet.frame, item.tracks, packet.timestamp_ns, packet.epoch)
            self.strip_ticks.publish(packet.frame_id)
            self._publish_views(item, config, wall)
            self.metrics.record("end_to_end", (time.monotonic_ns() - packet.timestamp_ns) / 1e6)
            self.metrics.frame_done()
            self._save_telemetry(config)

    def _publish_views(self, item: _TrackedFrame, config: AppConfig, wall: float) -> None:
        """Everything here is for viewers, so each part is skipped when nobody is subscribed to it."""
        packet = item.packet
        encode_ns = 0
        if self.live.subscriber_count:  # must come before the annotator, which draws on the frame
            started = time.perf_counter_ns()
            header = live_header(packet, item.tracks, self.engine, config.analytics.alerts, wall)
            jpeg = encode_jpeg(packet.frame, config.stream.jpeg_quality, config.stream.max_width)
            self.live.publish(pack(header, jpeg))
            encode_ns += time.perf_counter_ns() - started
        if self.heatmaps.subscriber_count:
            self._publish_heatmap(packet.timestamp_ns)
        if self.frames.subscriber_count:
            self._annotate(item, config)
            started = time.perf_counter_ns()
            jpeg = encode_jpeg(packet.frame, config.stream.jpeg_quality, config.stream.max_width)
            encode_ns += time.perf_counter_ns() - started
            self.frames.publish(jpeg)
        if encode_ns:
            self.metrics.record("encode", encode_ns / 1e6)

    def _publish_heatmap(self, timestamp_ns: int) -> None:
        if timestamp_ns - self._last_heatmap_ns < _HEATMAP_INTERVAL_NS:
            return
        self._last_heatmap_ns = timestamp_ns
        with self.engine.lock:
            level = self.engine.heatmap.level()
        if level is not None:
            rows, cols = level.shape
            header = {"t": round(timestamp_ns / 1e6, 1), "cols": cols, "rows": rows}
            self.heatmaps.publish(pack(header, (level * 255).astype(np.uint8).tobytes()))

    def _annotate(self, item: _TrackedFrame, config: AppConfig) -> None:
        packet = item.packet
        engine = self.engine
        with self.metrics.measure("render"):
            snapshot = engine.snapshot()
            hud = None
            if config.overlays.hud:
                hud = Hud(
                    fps=self.metrics.fps(),
                    latency_ms=(time.monotonic_ns() - packet.timestamp_ns) / 1e6,
                    tracks=len(item.tracks),
                    device=self._device_label(),
                )
            alerting = frozenset(
                zone for zone, ts in self._alerting.items() if packet.timestamp_ns - ts < _ALERT_HIGHLIGHT_NS
            )
            with engine.lock:
                if config.overlays.heatmap:
                    heat = config.analytics.heatmap
                    engine.heatmap.overlay(packet.frame, heat.opacity, heat.colormap)
                self._annotator.draw(
                    packet.frame,
                    item.tracks,
                    engine.trails,
                    engine.geometry,
                    snapshot.lines,
                    snapshot.zones,
                    config.overlays,
                    hud,
                    alerting,
                )

    def _publish_events(self, events: FrameEvents, timestamp_ns: int) -> None:
        for crossing in events.crossings:
            self.database.add_crossing(crossing)
            event_id = next(self._event_ids)
            self.strips.mark(crossing, event_id)
            self._recent.append(
                {
                    "id": event_id,
                    "type": "crossing",
                    "wall_time": crossing.wall_time,
                    "source_name": crossing.line_name,
                    "track_id": crossing.track_id,
                    "class": crossing.class_name,
                    "direction": crossing.direction,
                    "message": f"{crossing.class_name} #{crossing.track_id} crossed {crossing.line_name}",
                }
            )
        for move in events.transitions:
            self.database.add_dwell(move)
            action = "entered" if move.kind == "enter" else "left"
            suffix = f" after {move.dwell_s:.1f} s" if move.dwell_s is not None else ""
            self._recent.append(
                {
                    "id": next(self._event_ids),
                    "type": move.kind,
                    "wall_time": move.wall_time,
                    "source_name": move.zone_name,
                    "track_id": move.track_id,
                    "class": move.class_name,
                    "dwell_s": move.dwell_s,
                    "message": f"{move.class_name} #{move.track_id} {action} {move.zone_name}{suffix}",
                }
            )
        for alert in events.alerts:
            self.database.add_alert(alert)
            self._alerting[alert.zone_id] = timestamp_ns
            data = asdict(alert)
            del data["timestamp_ns"]
            self._recent.append(
                {"id": next(self._event_ids), "type": "alert", "source_name": alert.zone_name, **data}
            )

    def _save_telemetry(self, config: AppConfig) -> None:
        now = time.monotonic()
        if now - self._last_telemetry_save < config.storage.telemetry_interval_s:
            return
        self._last_telemetry_save = now
        sample = self.system.sample()
        latency = self.metrics.latencies().get("end_to_end")
        self.database.add_telemetry(
            fps=round(self.metrics.fps(), 2),
            latency_p95_ms=latency.p95 if latency else 0.0,
            cpu=sample["cpu_percent"],
            ram_mb=sample["ram_mb"],
            tracks=self.engine.snapshot().active_tracks,
            dropped=self._capture.frames_dropped,
        )

    # -- control plane (any thread) --------------------------------------------------------

    def switch_source(self, uri: str, loop: bool | None = None) -> None:
        """Replace the video source. Raises ``SourceError`` and keeps the old one if ``uri`` is unusable."""
        update: dict[str, Any] = {"uri": uri}
        if loop is not None:
            update["loop"] = loop
        with self._source_lock:
            config = self._source_config.model_copy(update=update)
            kind = classify_source(uri)
            # A webcam streams to one reader at a time, so the one in use cannot be probed.
            same_webcam = kind == "webcam" and webcam_index(uri) == webcam_index(self._source_config.uri)
            # Network streams may be down now and come back later: the capture thread retries those.
            if kind in ("file", "webcam") and not same_webcam:
                probe = open_source(config)
                try:
                    if probe.read() is None:
                        raise SourceError(f"no frames could be read from {uri}")
                finally:
                    probe.close()
            self._capture.stop()
            capture = ThreadedCapture(config, self._epochs)
            self._min_epoch = next(self._epochs)
            self._source_config, self._capture = config, capture
            self._store_open_visits()
            self.reset()
            if self.status == "running" and not self._stop.is_set():
                capture.start()  # otherwise the inference thread starts it once the model is loaded
        logger.info("Switched source to %s", mask_credentials(uri))

    def reset(self) -> None:
        """Clear counters, dwell timers, heatmap, trails, strips and latency windows, but not the history."""
        self.engine.reset()
        self.strips.clear()
        self.metrics.clear()
        self._recent.clear()
        self._alerting.clear()

    @property
    def source_uri(self) -> str:
        return mask_credentials(self._source_config.uri)

    @property
    def device(self) -> str:
        return self._detector.device if self._detector else "pending"

    def _device_label(self) -> str:
        config = self.store.current.detector
        half = " FP16" if self.device == "cuda" and config.half and config.backend == "pytorch" else ""
        return f"{self.device.upper()}{half} {config.backend}"

    def health(self) -> dict[str, Any]:
        capture = self._capture
        degraded = capture.state in ("reconnecting", "ended") and self.status == "running"
        return {
            "status": "degraded" if degraded else self.status,
            "error": self.error or capture.last_error,
            "backend": self.store.current.detector.backend,
            "device": self.device,
            "source": self.source_uri,
            "source_state": capture.state,
            "reconnects": capture.reconnects,
            "uptime_s": round(time.monotonic() - self._started_at, 1),
        }

    def telemetry(self) -> Telemetry:
        capture = self._capture
        snapshot = self.engine.snapshot()
        system = self.system.sample()
        return Telemetry(
            wall_time=time.time(),
            status=self.status,
            source=self.source_uri,
            source_state=capture.state,
            device=self.device,
            backend=self.store.current.detector.backend,
            fps=round(self.metrics.fps(), 1),
            source_fps=round(capture.fps, 1),
            frames_processed=self.metrics.frames_processed,
            frames_dropped=capture.frames_dropped,
            latency_ms=self.metrics.latencies(),
            cpu_percent=system["cpu_percent"],
            system_cpu_percent=system["system_cpu_percent"],
            ram_mb=system["ram_mb"],
            gpu=system["gpu"],
            active_tracks=snapshot.active_tracks,
            active_by_class=snapshot.active_by_class,
            unique_by_class=snapshot.unique_by_class,
            lines=[s.to_dict() for s in snapshot.lines],
            zones=[s.to_dict() for s in snapshot.zones],
            recent_events=list(self._recent)[-20:],
            viewers=self.frames.subscriber_count + self.live.subscriber_count,
        )
