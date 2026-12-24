"""Polygon zone occupancy and dwell time."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from visionflow.analytics.geometry import point_in_polygon, polygon_contour
from visionflow.config import ZoneConfig
from visionflow.types import NS_PER_S, Track, ZoneStats, ZoneTransition

_DWELL_HISTORY = 4096  # completed visits kept for the p95


@dataclass(slots=True)
class Visit:
    track_id: int
    class_name: str
    enter_ns: int
    last_inside_ns: int
    dwell_alerted: bool = False

    @property
    def dwell_s(self) -> float:
        return (self.last_inside_ns - self.enter_ns) / NS_PER_S


@dataclass(slots=True)
class _ZoneState:
    visits: dict[int, Visit] = field(default_factory=dict)
    completed: deque[float] = field(default_factory=lambda: deque(maxlen=_DWELL_HISTORY))
    completed_sum: float = 0.0
    completed_max: float = 0.0
    entries: int = 0
    exits: int = 0
    peak: int = 0


class ZoneMonitor:
    """Tracks who is inside each zone and for how long.

    A visit ends when its track has been outside for ``exit_grace_s``, or unseen for ``stale_s``. In both
    cases the dwell time stops at the last moment the object was actually observed inside.
    """

    def __init__(self, zones: Iterable[ZoneConfig] = ()) -> None:
        self._zones: dict[str, ZoneConfig] = {}
        self._states: dict[str, _ZoneState] = {}
        self._contours: dict[str, NDArray[np.float32]] = {}
        self._contour_size = (0, 0)
        self.set_zones(zones)

    @property
    def zones(self) -> list[ZoneConfig]:
        return list(self._zones.values())

    def set_zones(self, zones: Iterable[ZoneConfig]) -> None:
        """Replace the zone set. Statistics survive for zones whose polygon did not change."""
        updated = {zone.id: zone for zone in zones}
        self._states = {
            i: self._states[i]
            if i in self._states and self._zones[i].polygon == zone.polygon
            else _ZoneState()
            for i, zone in updated.items()
        }
        self._zones = updated
        self._contour_size = (0, 0)

    def reset(self) -> None:
        self._states = {i: _ZoneState() for i in self._zones}

    def visits(self, zone_id: str) -> list[Visit]:
        return list(self._states[zone_id].visits.values())

    def occupancy(self, zone_id: str) -> int:
        return len(self._states[zone_id].visits)

    def update(
        self,
        tracks: Sequence[Track],
        timestamp_ns: int,
        wall_time: float,
        width: int,
        height: int,
        exit_grace_s: float,
        stale_s: float,
    ) -> list[ZoneTransition]:
        if self._contour_size != (width, height):
            self._contours = {i: polygon_contour(z.polygon, width, height) for i, z in self._zones.items()}
            self._contour_size = (width, height)

        seen = {t.track_id for t in tracks}
        grace_ns, stale_ns = int(exit_grace_s * NS_PER_S), int(stale_s * NS_PER_S)
        events: list[ZoneTransition] = []
        for zone_id, zone in self._zones.items():
            state, contour = self._states[zone_id], self._contours[zone_id]
            for track in tracks:
                if not point_in_polygon(contour, track.anchor):
                    continue
                visit = state.visits.get(track.track_id)
                if visit is None:
                    state.visits[track.track_id] = Visit(
                        track.track_id, track.class_name, timestamp_ns, timestamp_ns
                    )
                    state.entries += 1
                    events.append(
                        ZoneTransition(
                            zone_id,
                            zone.name,
                            track.track_id,
                            track.class_name,
                            "enter",
                            timestamp_ns,
                            wall_time,
                        )
                    )
                else:
                    visit.last_inside_ns = timestamp_ns
                    visit.class_name = track.class_name
            for visit in list(state.visits.values()):
                away_ns = timestamp_ns - visit.last_inside_ns
                if away_ns > (grace_ns if visit.track_id in seen else stale_ns):
                    events.append(self._close(zone, state, visit, timestamp_ns, wall_time))
            state.peak = max(state.peak, len(state.visits))
        return events

    def close_all(self, timestamp_ns: int, wall_time: float) -> list[ZoneTransition]:
        """End every open visit, e.g. when the video source changes or the pipeline stops."""
        return [
            self._close(self._zones[zone_id], state, visit, timestamp_ns, wall_time)
            for zone_id, state in self._states.items()
            for visit in list(state.visits.values())
        ]

    def stats(self) -> list[ZoneStats]:
        result = []
        for zone_id, state in self._states.items():
            active = [v.dwell_s for v in state.visits.values()]
            dwells = [*state.completed, *active]
            count = state.exits + len(active)
            result.append(
                ZoneStats(
                    zone_id=zone_id,
                    name=self._zones[zone_id].name,
                    occupancy=len(active),
                    peak_occupancy=state.peak,
                    entries=state.entries,
                    exits=state.exits,
                    current_dwell_s=round(max(active, default=0.0), 2),
                    avg_dwell_s=round((state.completed_sum + sum(active)) / count, 2) if count else 0.0,
                    max_dwell_s=round(max(state.completed_max, *active, 0.0), 2),
                    p95_dwell_s=round(float(np.percentile(dwells, 95)), 2) if dwells else 0.0,
                    by_class=dict(Counter(v.class_name for v in state.visits.values())),
                )
            )
        return result

    @staticmethod
    def _close(
        zone: ZoneConfig, state: _ZoneState, visit: Visit, timestamp_ns: int, wall_time: float
    ) -> ZoneTransition:
        del state.visits[visit.track_id]
        dwell = visit.dwell_s
        state.exits += 1
        state.completed.append(dwell)
        state.completed_sum += dwell
        state.completed_max = max(state.completed_max, dwell)
        return ZoneTransition(
            zone.id,
            zone.name,
            visit.track_id,
            visit.class_name,
            "exit",
            timestamp_ns,
            wall_time,
            round(dwell, 3),
        )
