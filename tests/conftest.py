"""Shared fixtures. Nothing here needs PyTorch, model weights, a camera or a network."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionflow.api.app import create_app
from visionflow.config import AppConfig, ConfigStore, DetectorConfig
from visionflow.types import NS_PER_S, BBox, Detection, Frame, Track

REPO = Path(__file__).resolve().parent.parent


def at(seconds: float) -> int:
    return int(seconds * NS_PER_S)


def make_track(track_id: int, x: float, y: float, name: str = "person", speed: float = 100.0) -> Track:
    """A track whose ground anchor (bottom centre) is exactly ``(x, y)``."""
    return Track(track_id, (x - 10, y - 40, x + 10, y), 0.9, 0, name, (speed, 0.0), 5, 0, 0)


def make_detection(bbox: BBox, confidence: float = 0.9, name: str = "person", class_id: int = 0) -> Detection:
    return Detection(bbox, confidence, class_id, name)


class BlobDetector:
    """A tiny real detector for tests: finds bright red rectangles in the pixels it is given."""

    backend = "pytorch"
    device = "cpu"

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config

    def warmup(self, width: int, height: int) -> None:
        pass

    def detect(
        self, frame: Frame, confidence: float, iou: float, class_ids: Sequence[int]
    ) -> list[Detection]:
        mask = cv2.inRange(frame, np.array([0, 0, 180]), np.array([90, 90, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h > 200 and 2 in class_ids:
                found.append(Detection((float(x), float(y), float(x + w), float(y + h)), 0.9, 2, "car"))
        return found


@pytest.fixture
def red_car_video(tmp_path: Path) -> Path:
    """Two seconds of a red box driving left to right through x = 160."""
    path = tmp_path / "car.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (320, 240))
    assert writer.isOpened()
    for i in range(60):
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 4, 100), (60 + i * 4, 140), (20, 20, 230), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def app_config(tmp_path: Path, red_car_video: Path) -> AppConfig:
    zones = tmp_path / "zones.yaml"
    zones.write_text(
        """
lines:
  - {id: gate, name: Gate, start: [0.5, 1.0], end: [0.5, 0.0]}
zones:
  - id: right
    name: Right half
    polygon: [[0.55, 0.1], [1.0, 0.1], [1.0, 0.9], [0.55, 0.9]]
    max_occupancy: 0
""",
        encoding="utf-8",
    )
    return AppConfig.model_validate(
        {
            "source": {"uri": str(red_car_video), "loop": True},
            "analytics": {"zones_file": str(zones), "state_file": str(tmp_path / "state" / "zones.yaml")},
            "storage": {"path": str(tmp_path / "db" / "analytics.db"), "flush_interval_s": 0.05},
            "stream": {"metrics_hz": 20},
        }
    )


@pytest.fixture
def make_client(app_config: AppConfig) -> Callable[..., TestClient]:
    def factory(detector_factory: Callable[[DetectorConfig], object] = BlobDetector) -> TestClient:
        return TestClient(create_app(ConfigStore(app_config), detector_factory))  # type: ignore[arg-type]

    return factory


@pytest.fixture
def client(make_client: Callable[..., TestClient]) -> Iterator[TestClient]:
    with make_client() as test_client:
        yield test_client
