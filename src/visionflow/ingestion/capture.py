"""Threaded video capture with a bounded drop-oldest buffer."""

from __future__ import annotations

import itertools
import logging
import os
import queue
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np

from visionflow.config import SourceConfig, mask_credentials
from visionflow.ingestion.synthetic import SyntheticScene
from visionflow.types import NS_PER_S, Frame, FramePacket

logger = logging.getLogger(__name__)

SourceKind = Literal["synthetic", "webcam", "stream", "file"]
SourceState = Literal["connecting", "running", "reconnecting", "ended", "stopped"]
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")
_WEBCAM = re.compile(r"^(?:/dev/video)?(\d{1,2})$")

# RTSP over UDP silently corrupts frames on lossy links. Must be set before FFmpeg opens a stream.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class SourceError(ValueError):
    """The source URI is malformed, unsupported, or cannot be opened."""


def classify_source(uri: str) -> SourceKind:
    if uri == "synthetic":
        return "synthetic"
    if _WEBCAM.match(uri):
        return "webcam"
    if uri.lower().startswith(_STREAM_SCHEMES):
        return "stream"
    if "://" in uri:
        raise SourceError("unsupported URL scheme (expected rtsp, rtsps, http or https)")
    if Path(uri).suffix.lower() not in VIDEO_EXTENSIONS:
        raise SourceError(f"unsupported file type (expected one of {', '.join(sorted(VIDEO_EXTENSIONS))})")
    return "file"


def webcam_index(uri: str) -> int | None:
    """The device number for ``0`` or ``/dev/video0``; None for anything that is not a webcam."""
    match = _WEBCAM.match(uri)
    return int(match.group(1)) if match else None


class VideoSource(Protocol):
    """A blocking frame source, used from the capture thread only."""

    fps: float  # nominal; 0 when unknown

    def read(self) -> Frame | None: ...

    def close(self) -> None: ...


class OpenCVSource:
    def __init__(self, uri: str, kind: SourceKind, config: SourceConfig) -> None:
        if kind == "webcam":
            index = webcam_index(uri)
            assert index is not None
            self._cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif kind == "stream":
            timeouts = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                int(config.open_timeout_s * 1000),
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                int(config.read_timeout_s * 1000),
            ]
            self._cap = cv2.VideoCapture(uri, cv2.CAP_FFMPEG, timeouts)
        else:
            if not Path(uri).is_file():
                raise SourceError(f"file not found: {uri}")
            self._cap = cv2.VideoCapture(uri)
        if not self._cap.isOpened():
            self._cap.release()
            raise SourceError(f"cannot open {kind} source: {mask_credentials(uri)}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if 1.0 <= fps <= 240.0 else 0.0

    def read(self) -> Frame | None:
        ok, frame = self._cap.read()
        return np.asarray(frame, dtype=np.uint8) if ok else None

    def close(self) -> None:
        self._cap.release()


def open_source(config: SourceConfig) -> VideoSource:
    """Open a source, raising :class:`SourceError` on failure."""
    kind = classify_source(config.uri)
    if kind == "synthetic":
        return SyntheticScene(seed=config.synthetic_seed)
    return OpenCVSource(config.uri, kind, config)


def backoff_delays(initial: float, maximum: float, rng: random.Random | None = None) -> Iterator[float]:
    """Exponential backoff with up to 20% jitter, so many clients do not reconnect in lockstep."""
    rng = rng or random.Random()
    delay = initial
    while True:
        yield min(maximum, delay) * rng.uniform(0.8, 1.0)
        delay = min(maximum, delay * 2)


def downscale(frame: Frame, max_width: int) -> Frame:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    size = (max_width, max(2, round(height * max_width / width / 2) * 2))
    return np.asarray(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


class ThreadedCapture:
    """Reads a source on its own thread and keeps only the freshest frames.

    When the consumer is slow the oldest queued frame is discarded, so latency and memory both stay
    bounded and capture never stalls.
    """

    def __init__(
        self,
        config: SourceConfig,
        epochs: Iterator[int] | None = None,
        opener: Callable[[SourceConfig], VideoSource] = open_source,
    ) -> None:
        self.config = config
        self.kind = classify_source(config.uri)
        self._epochs = epochs if epochs is not None else itertools.count()
        self._opener = opener
        self._queue: queue.Queue[FramePacket] = queue.Queue(maxsize=config.buffer_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._arrivals: deque[int] = deque(maxlen=60)
        self._nominal_fps = 0.0
        self.state: SourceState = "connecting"
        self.last_error: str | None = None
        self.frames_captured = 0
        self.frames_dropped = 0
        self.reconnects = 0

    # -- public API ------------------------------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            # A read blocked inside FFmpeg ends at its own timeout; the daemon thread then exits.
            self._thread.join(timeout)

    def get(self, timeout: float = 0.2) -> FramePacket | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def fps(self) -> float:
        """The source's declared FPS, or the measured arrival rate for live or unknown sources."""
        if self._nominal_fps > 0 and self.kind in ("file", "synthetic"):
            return self._nominal_fps
        arrivals = list(self._arrivals)
        if len(arrivals) >= 10 and arrivals[-1] > arrivals[0]:
            return (len(arrivals) - 1) * NS_PER_S / (arrivals[-1] - arrivals[0])
        return self._nominal_fps or 30.0

    # -- capture thread --------------------------------------------------------------------

    def _run(self) -> None:
        live = self.kind in ("webcam", "stream")
        delays = backoff_delays(self.config.reconnect_initial_s, self.config.reconnect_max_s)
        try:
            while not self._stop.is_set():
                got_frames = False
                try:
                    source = self._opener(self.config)
                except SourceError as exc:
                    self.last_error = str(exc)
                    logger.warning("%s", exc)
                else:
                    try:
                        got_frames = self._pump(source)
                    finally:
                        source.close()
                if self._stop.is_set():
                    break
                if not live:
                    if got_frames and self.config.loop:
                        continue
                    self.state = "ended"
                    return
                if got_frames:
                    delays = backoff_delays(self.config.reconnect_initial_s, self.config.reconnect_max_s)
                self.state = "reconnecting"
                self.reconnects += 1
                delay = next(delays)
                logger.info("Reconnecting to %s in %.1f s", mask_credentials(self.config.uri), delay)
                self._stop.wait(delay)
        except Exception as exc:
            logger.exception("Capture thread failed")
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.state = "ended"
        finally:
            if self._stop.is_set():
                self.state = "stopped"

    def _pump(self, source: VideoSource) -> bool:
        """Read until the source runs dry. Returns whether it produced any frames."""
        epoch = next(self._epochs)
        self._nominal_fps = source.fps
        self._arrivals.clear()
        paced = self.config.realtime and self.kind in ("file", "synthetic")
        interval = 1.0 / (source.fps or 30.0)
        due = time.monotonic()
        got_frames = False
        while not self._stop.is_set():
            frame = source.read()
            if frame is None:
                break
            if paced:
                due += interval
                wait = due - time.monotonic()
                if wait > 0:
                    self._stop.wait(wait)
                elif wait < -1.0:  # hopelessly behind (e.g. laptop sleep): resynchronise, do not sprint
                    due = time.monotonic()
            now = time.monotonic_ns()
            self._arrivals.append(now)
            if not got_frames:
                got_frames = True
                self.state = "running"
                self.last_error = None
            self.frames_captured += 1
            self._offer(
                FramePacket(
                    downscale(frame, self.config.max_width), self.frames_captured, now, self.fps, epoch
                )
            )
        return got_frames

    def _offer(self, packet: FramePacket) -> None:
        while True:
            try:
                self._queue.put_nowait(packet)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.frames_dropped += 1
                except queue.Empty:
                    pass  # the consumer took it first; retry the put
