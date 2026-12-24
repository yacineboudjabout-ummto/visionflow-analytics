"""Data structures passed between pipeline stages.

Pixel coordinates are used throughout the hot path. User-facing geometry (lines, zones, event
positions) is normalised to ``[0, 1]`` so it survives a change of source resolution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]
BBox = tuple[float, float, float, float]
Point = tuple[float, float]
Direction = Literal["IN", "OUT"]

NS_PER_S = 1_000_000_000


@dataclass(slots=True)
class FramePacket:
    """A captured frame.

    ``epoch`` changes whenever temporal continuity breaks (source switch, file loop, reconnect), which
    tells the tracker and the analytics engine not to link objects across the gap.
    """

    frame: Frame
    frame_id: int
    timestamp_ns: int
    source_fps: float
    epoch: int = 0


@dataclass(slots=True, frozen=True)
class Detection:
    bbox: BBox
    confidence: float
    class_id: int
    class_name: str


@dataclass(slots=True)
class Track:
    track_id: int
    bbox: BBox
    confidence: float
    class_id: int
    class_name: str
    velocity: tuple[float, float]  # px/s
    age: int  # number of matched updates
    first_seen_ns: int
    last_seen_ns: int

    @property
    def anchor(self) -> Point:
        """Bottom-centre of the box: the best 2D proxy for where the object touches the ground."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, y2)

    @property
    def speed(self) -> float:
        return float(np.hypot(*self.velocity))


@dataclass(slots=True, frozen=True)
class CrossingEvent:
    line_id: str
    line_name: str
    track_id: int
    class_name: str
    direction: Direction
    position: Point  # normalised
    speed_px_s: float
    timestamp_ns: int
    wall_time: float


@dataclass(slots=True, frozen=True)
class ZoneTransition:
    """An object entering or leaving a zone. ``dwell_s`` is set on exits only."""

    zone_id: str
    zone_name: str
    track_id: int
    class_name: str
    kind: Literal["enter", "exit"]
    timestamp_ns: int
    wall_time: float
    dwell_s: float | None = None


@dataclass(slots=True, frozen=True)
class AlertEvent:
    rule: Literal["zone_occupancy", "zone_dwell"]
    zone_id: str
    zone_name: str
    value: float
    threshold: float
    message: str
    timestamp_ns: int
    wall_time: float
    track_id: int | None = None


@dataclass(slots=True)
class LineStats:
    line_id: str
    name: str
    in_count: int = 0
    out_count: int = 0
    by_class: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.in_count + self.out_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.line_id,
            "name": self.name,
            "in": self.in_count,
            "out": self.out_count,
            "total": self.total,
            "by_class": {k: dict(v) for k, v in self.by_class.items()},
        }


@dataclass(slots=True)
class ZoneStats:
    zone_id: str
    name: str
    occupancy: int = 0
    peak_occupancy: int = 0
    entries: int = 0
    exits: int = 0
    current_dwell_s: float = 0.0  # longest visit still in progress
    avg_dwell_s: float = 0.0
    max_dwell_s: float = 0.0
    p95_dwell_s: float = 0.0
    by_class: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["id"] = data.pop("zone_id")
        return data


@dataclass(slots=True)
class StageLatency:
    p50: float
    p95: float
    p99: float
    mean: float


@dataclass(slots=True)
class Telemetry:
    """One telemetry sample, as pushed over ``/ws/metrics``."""

    wall_time: float
    status: str
    source: str
    source_state: str
    device: str
    backend: str
    fps: float
    source_fps: float
    frames_processed: int
    frames_dropped: int
    latency_ms: dict[str, StageLatency]
    cpu_percent: float
    system_cpu_percent: float
    ram_mb: float
    gpu: dict[str, float] | None
    active_tracks: int
    active_by_class: dict[str, int]
    unique_by_class: dict[str, int]
    lines: list[dict[str, Any]]
    zones: list[dict[str, Any]]
    recent_events: list[dict[str, Any]]
    viewers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
