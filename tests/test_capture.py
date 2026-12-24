import itertools
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from visionflow.config import SourceConfig
from visionflow.ingestion.capture import (
    SourceError,
    ThreadedCapture,
    backoff_delays,
    classify_source,
    downscale,
)
from visionflow.ingestion.synthetic import SyntheticScene


@pytest.mark.parametrize(
    ("uri", "kind"),
    [
        ("synthetic", "synthetic"),
        ("0", "webcam"),
        ("/dev/video2", "webcam"),
        ("rtsp://cam/1", "stream"),
        ("clips/a.MKV", "file"),
    ],
)
def test_classify_source(uri: str, kind: str) -> None:
    assert classify_source(uri) == kind


@pytest.mark.parametrize("uri", ["ftp://x/a.mp4", "/etc/passwd", "notes.txt", ""])
def test_unsupported_sources(uri: str) -> None:
    with pytest.raises(SourceError):
        classify_source(uri)


def test_backoff_grows_and_is_capped() -> None:
    delays = list(itertools.islice(backoff_delays(0.5, 8.0, random.Random(1)), 7))
    for delay, nominal in zip(delays, [0.5, 1, 2, 4, 8, 8, 8], strict=True):
        assert 0.8 * nominal <= delay <= nominal


def test_downscale() -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert downscale(frame, 1280).shape == (720, 1280, 3)
    assert downscale(frame, 1920) is frame


def test_slow_consumer_gets_fresh_frames_and_a_bounded_queue(red_car_video: Path) -> None:
    capture = ThreadedCapture(SourceConfig(uri=str(red_car_video), buffer_size=2))
    capture.start()
    try:
        assert capture.get(2.0) is not None
        time.sleep(0.7)  # about 21 frames go by
        before = capture.frames_captured
        packet = capture.get(1.0)
        assert packet is not None
        assert packet.frame_id >= before - 2
        assert capture.frames_dropped >= 10
        assert capture._queue.qsize() <= 2
        assert packet.source_fps == pytest.approx(30, abs=0.5)
    finally:
        capture.stop()
    assert capture.state == "stopped"


def test_file_ends_without_loop_and_changes_epoch_with_it(red_car_video: Path) -> None:
    once = ThreadedCapture(SourceConfig(uri=str(red_car_video), loop=False, realtime=False))
    once.start()
    once._thread.join(5)
    assert (once.state, once.frames_captured) == ("ended", 60)

    looping = ThreadedCapture(SourceConfig(uri=str(red_car_video), loop=True))
    looping.start()
    try:
        epochs = set()
        deadline = time.monotonic() + 6
        while len(epochs) < 2 and time.monotonic() < deadline:
            if (packet := looping.get(0.5)) is not None:
                epochs.add(packet.epoch)
        assert len(epochs) == 2
    finally:
        looping.stop()


class _Camera:
    """A real MJPEG-over-HTTP camera that can be unplugged."""

    def __init__(self, port: int = 0) -> None:
        jpeg = cv2.imencode(".jpg", np.full((120, 160, 3), 90, np.uint8))[1].tobytes()
        self.online = online = threading.Event()
        online.set()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while online.is_set():
                        head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                        self.wfile.write(head.encode() + jpeg + b"\r\n")
                        time.sleep(0.02)
                except OSError:
                    pass

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def unplug(self) -> None:
        self.online.clear()
        self.server.shutdown()
        self.server.server_close()


def test_network_stream_reconnects_after_an_outage() -> None:
    camera = _Camera()
    config = SourceConfig(
        uri=f"http://127.0.0.1:{camera.port}/live.mjpg", reconnect_initial_s=0.1, reconnect_max_s=0.3
    )
    capture = ThreadedCapture(config)
    capture.start()
    try:
        first = capture.get(10)
        assert first is not None
        camera.unplug()
        deadline = time.monotonic() + 10
        while capture.reconnects < 2 and time.monotonic() < deadline:
            capture.get(0.05)
        assert capture.state == "reconnecting"
        assert capture.last_error

        camera = _Camera(camera.port)
        while (packet := capture.get(0.2)) is None or packet.epoch == first.epoch:
            assert time.monotonic() < deadline + 10
        assert capture.state == "running"
        assert capture.last_error is None
    finally:
        capture.stop()
        camera.unplug()


def test_synthetic_scene_is_deterministic_and_moves() -> None:
    a, b = SyntheticScene(seed=3), SyntheticScene(seed=3)
    first = a.read()
    np.testing.assert_array_equal(first, b.read())
    assert first.shape == (720, 1280, 3)
    for _ in range(15):
        later = a.read()
    assert (np.abs(later.astype(int) - first).max(axis=2) > 40).mean() > 0.005
