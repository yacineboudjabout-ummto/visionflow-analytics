"""Combines counting, zones, heatmap, trails and alert rules into one per-frame update."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from visionflow.analytics.heatmap import MotionHeatmap
from visionflow.analytics.line_counter import LineCounter
from visionflow.analytics.zone_monitor import ZoneMonitor
from visionflow.config import AlertConfig, AnalyticsConfig, GeometryConfig, LineConfig, ZoneConfig
from visionflow.types import (
    NS_PER_S,
    AlertEvent,
    CrossingEvent,
    LineStats,
    Point,
    Track,
    ZoneStats,
    ZoneTransition,
)

_SPEED_TAU_S = 0.3


@dataclass(slots=True)
class Trail:
    points: deque[Point]
    speed: float  # smoothed px/s
    last_seen_ns: int


@dataclass(slots=True)
class FrameEvents:
    """Everything that happened in one frame."""

    crossings: list[CrossingEvent] = field(default_factory=list)
    transitions: list[ZoneTransition] = field(default_factory=list)
    alerts: list[AlertEvent] = field(default_factory=list)


@dataclass(slots=True)
class AnalyticsSnapshot:
    lines: list[LineStats]
    zones: list[ZoneStats]
    active_tracks: int
    active_by_class: dict[str, int]
    unique_by_class: dict[str, int]


def _occupancy_limit(zone: ZoneConfig, rules: AlertConfig) -> int:
    return rules.occupancy_threshold if zone.max_occupancy is None else zone.max_occupancy


class AnalyticsEngine:
    """Owned by the analytics thread; CRUD, reset and snapshot calls may come from any thread."""

    def __init__(self, config: AnalyticsConfig, geometry: GeometryConfig | None = None) -> None:
        geometry = geometry or GeometryConfig()
        self._lock = threading.RLock()
        self._geometry = geometry
        self.geometry_revision = 1
        self._lines = LineCounter(geometry.lines, config.stale_track_s)
        self._zones = ZoneMonitor(geometry.zones)
        self.heatmap = MotionHeatmap(config.heatmap.grid_width, config.heatmap.sigma)
        self._trails: dict[int, Trail] = {}
        self._unique: dict[int, str] = {}
        self._unique_retired: Counter[str] = Counter()
        self._active: Counter[str] = Counter()
        self._occupancy_alerted: dict[str, int] = {}  # zone id -> time of the last alert
        self._occupancy_armed: dict[str, bool] = {}
        self._epoch: int | None = None

    # -- per-frame -------------------------------------------------------------------------

    def update(
        self,
        tracks: Sequence[Track],
        timestamp_ns: int,
        width: int,
        height: int,
        config: AnalyticsConfig,
        epoch: int = 0,
        wall_time: float | None = None,
    ) -> FrameEvents:
        wall = time.time() if wall_time is None else wall_time
        events = FrameEvents()
        with self._lock:
            if self._epoch is not None and epoch != self._epoch:
                events.transitions += self._zones.close_all(timestamp_ns, wall)
                self._lines.forget_tracks()
                self._retire_tracks()
            self._epoch = epoch

            self._update_trails(tracks, timestamp_ns, config)
            self._active = Counter(t.class_name for t in tracks)
            events.crossings = self._lines.update(
                tracks, timestamp_ns, wall, width, height, config.line_margin, config.line_cooldown_s
            )
            events.transitions += self._zones.update(
                tracks, timestamp_ns, wall, width, height, config.zone_exit_grace_s, config.stale_track_s
            )
            events.alerts = self._evaluate_alerts(config.alerts, timestamp_ns, wall)
            self._update_heatmap(tracks, timestamp_ns, width, height, config)
        return events

    def _update_trails(self, tracks: Sequence[Track], now_ns: int, config: AnalyticsConfig) -> None:
        for track in tracks:
            self._unique[track.track_id] = track.class_name
            trail = self._trails.get(track.track_id)
            if trail is None:
                self._trails[track.track_id] = Trail(
                    deque([track.anchor], maxlen=config.trail_length), track.speed, now_ns
                )
                continue
            if trail.points.maxlen != config.trail_length:
                trail.points = deque(trail.points, maxlen=config.trail_length)
            trail.points.append(track.anchor)
            dt = max((now_ns - trail.last_seen_ns) / NS_PER_S, 0.0)
            blend = dt / (dt + _SPEED_TAU_S)
            trail.speed += blend * (track.speed - trail.speed)
            trail.last_seen_ns = now_ns
        stale_ns = int(config.stale_track_s * NS_PER_S)
        for track_id in [i for i, t in self._trails.items() if now_ns - t.last_seen_ns > stale_ns]:
            del self._trails[track_id]
            self._unique_retired[self._unique.pop(track_id)] += 1

    def _update_heatmap(
        self, tracks: Sequence[Track], now_ns: int, width: int, height: int, config: AnalyticsConfig
    ) -> None:
        # Objects crossing 15% of the frame height per second count as fully moving.
        reference = 0.15 * height
        floor = config.heatmap.static_weight
        points = [
            (*t.anchor, floor + (1 - floor) * min(1.0, self._trails[t.track_id].speed / reference))
            for t in tracks
        ]
        self.heatmap.update(points, now_ns, width, height, config.heatmap.half_life_s)

    def _evaluate_alerts(self, rules: AlertConfig, now_ns: int, wall: float) -> list[AlertEvent]:
        alerts: list[AlertEvent] = []
        cooldown_ns = int(rules.cooldown_s * NS_PER_S)
        for zone in self._zones.zones:
            limit = _occupancy_limit(zone, rules)
            occupancy = self._zones.occupancy(zone.id)
            if occupancy <= limit:
                self._occupancy_armed[zone.id] = True
            elif self._occupancy_armed.get(zone.id, True):
                last = self._occupancy_alerted.get(zone.id)
                if last is None or now_ns - last >= cooldown_ns:
                    self._occupancy_armed[zone.id] = False
                    self._occupancy_alerted[zone.id] = now_ns
                    alerts.append(
                        AlertEvent(
                            rule="zone_occupancy",
                            zone_id=zone.id,
                            zone_name=zone.name,
                            value=occupancy,
                            threshold=limit,
                            message=f"{zone.name}: {occupancy} objects (limit {limit})",
                            timestamp_ns=now_ns,
                            wall_time=wall,
                        )
                    )
            max_dwell = rules.dwell_threshold_s if zone.max_dwell_s is None else zone.max_dwell_s
            for visit in self._zones.visits(zone.id):
                if visit.dwell_alerted or visit.dwell_s <= max_dwell:
                    continue
                visit.dwell_alerted = True
                alerts.append(
                    AlertEvent(
                        rule="zone_dwell",
                        zone_id=zone.id,
                        zone_name=zone.name,
                        value=round(visit.dwell_s, 1),
                        threshold=max_dwell,
                        message=f"{zone.name}: {visit.class_name} #{visit.track_id} over {max_dwell:g} s",
                        timestamp_ns=now_ns,
                        wall_time=wall,
                        track_id=visit.track_id,
                    )
                )
        return alerts

    def _retire_tracks(self) -> None:
        self._unique_retired.update(self._unique.values())
        self._unique.clear()
        self._trails.clear()

    # -- any thread ------------------------------------------------------------------------

    @property
    def geometry(self) -> GeometryConfig:
        return self._geometry

    @property
    def lock(self) -> threading.RLock:
        """Hold while reading :attr:`trails` or drawing :attr:`heatmap`."""
        return self._lock

    @property
    def trails(self) -> dict[int, Trail]:
        return self._trails

    def line_stats(self) -> list[LineStats]:
        with self._lock:
            return self._lines.stats()

    def dwells(self) -> dict[int, dict[str, float]]:
        """Track id -> zone id -> seconds spent there so far, for every object inside a zone."""
        with self._lock:
            result: dict[int, dict[str, float]] = {}
            for zone in self._zones.zones:
                for visit in self._zones.visits(zone.id):
                    result.setdefault(visit.track_id, {})[zone.id] = visit.dwell_s
            return result

    def zone_loads(self, rules: AlertConfig) -> dict[str, tuple[int, bool]]:
        """Zone id -> (objects inside, whether that is over the zone's limit)."""
        with self._lock:
            loads = {}
            for zone in self._zones.zones:
                occupancy = self._zones.occupancy(zone.id)
                loads[zone.id] = (occupancy, occupancy > _occupancy_limit(zone, rules))
            return loads

    def set_geometry(self, geometry: GeometryConfig) -> None:
        with self._lock:
            self._geometry = geometry
            self.geometry_revision += 1
            self._lines.set_lines(geometry.lines)
            self._zones.set_zones(geometry.zones)
            ids = {z.id for z in geometry.zones}
            self._occupancy_alerted = {k: v for k, v in self._occupancy_alerted.items() if k in ids}
            self._occupancy_armed = {k: v for k, v in self._occupancy_armed.items() if k in ids}

    def add_line(self, line: LineConfig) -> GeometryConfig:
        with self._lock:
            geometry = GeometryConfig(lines=(*self._geometry.lines, line), zones=self._geometry.zones)
            self.set_geometry(geometry)
            return geometry

    def add_zone(self, zone: ZoneConfig) -> GeometryConfig:
        with self._lock:
            geometry = GeometryConfig(lines=self._geometry.lines, zones=(*self._geometry.zones, zone))
            self.set_geometry(geometry)
            return geometry

    def remove_line(self, line_id: str) -> GeometryConfig:
        """Raises ``KeyError`` when the line does not exist."""
        with self._lock:
            lines = tuple(line for line in self._geometry.lines if line.id != line_id)
            if len(lines) == len(self._geometry.lines):
                raise KeyError(line_id)
            geometry = GeometryConfig(lines=lines, zones=self._geometry.zones)
            self.set_geometry(geometry)
            return geometry

    def remove_zone(self, zone_id: str) -> GeometryConfig:
        """Raises ``KeyError`` when the zone does not exist."""
        with self._lock:
            zones = tuple(zone for zone in self._geometry.zones if zone.id != zone_id)
            if len(zones) == len(self._geometry.zones):
                raise KeyError(zone_id)
            geometry = GeometryConfig(lines=self._geometry.lines, zones=zones)
            self.set_geometry(geometry)
            return geometry

    def close_visits(self, timestamp_ns: int) -> list[ZoneTransition]:
        """End open zone visits so their dwell times can be stored on shutdown."""
        with self._lock:
            return self._zones.close_all(timestamp_ns, time.time())

    def reset(self) -> None:
        with self._lock:
            self._lines.reset()
            self._zones.reset()
            self.heatmap.reset()
            self._trails.clear()
            self._unique.clear()
            self._unique_retired.clear()
            self._active.clear()
            self._occupancy_alerted.clear()
            self._occupancy_armed.clear()

    def snapshot(self) -> AnalyticsSnapshot:
        with self._lock:
            return AnalyticsSnapshot(
                lines=self._lines.stats(),
                zones=self._zones.stats(),
                active_tracks=sum(self._active.values()),
                active_by_class=dict(self._active),
                unique_by_class=dict(self._unique_retired + Counter(self._unique.values())),
            )
