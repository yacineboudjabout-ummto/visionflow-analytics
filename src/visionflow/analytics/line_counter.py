"""Directional tripwire counting that is robust to jitter."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from visionflow.analytics.geometry import segment_crosses, signed_distance
from visionflow.config import LineConfig
from visionflow.types import NS_PER_S, CrossingEvent, Direction, LineStats, Point, Track


@dataclass(slots=True)
class _Passage:
    """Where one track stands relative to one line."""

    last_point: Point
    side: int  # side the track is committed to: -1 left, +1 right
    crossed: bool = False  # odd number of real segment crossings since that commitment
    last_count_ns: int | None = None
    last_seen_ns: int = 0


class LineCounter:
    """Counts tracks whose ground anchor crosses a line.

    Each step is tested against the *finite* segment by cross-product orientation. A crossing is only
    counted once the anchor has cleared a hysteresis band around the line, so an object standing on the
    line and jittering is counted at most once. Within ``cooldown_s`` of a count, the next one is
    deferred rather than discarded, which keeps IN and OUT consistent.
    """

    def __init__(self, lines: Iterable[LineConfig] = (), stale_s: float = 1.5) -> None:
        self._stale_ns = int(stale_s * NS_PER_S)
        self._lines: dict[str, LineConfig] = {}
        self._stats: dict[str, LineStats] = {}
        self._passages: dict[tuple[str, int], _Passage] = {}
        self.set_lines(lines)

    def set_lines(self, lines: Iterable[LineConfig]) -> None:
        """Replace the line set. Counters survive for lines whose geometry did not change."""
        updated = {line.id: line for line in lines}
        kept = {
            i
            for i, line in updated.items()
            if (old := self._lines.get(i)) and (old.start, old.end) == (line.start, line.end)
        }
        self._stats = {
            i: self._stats[i] if i in kept else LineStats(i, line.name) for i, line in updated.items()
        }
        for i, line in updated.items():
            self._stats[i].name = line.name
        self._passages = {key: p for key, p in self._passages.items() if key[0] in kept}
        self._lines = updated

    def reset(self) -> None:
        self._stats = {i: LineStats(i, line.name) for i, line in self._lines.items()}
        self._passages.clear()

    def forget_tracks(self) -> None:
        self._passages.clear()

    def stats(self) -> list[LineStats]:
        return list(self._stats.values())

    def update(
        self,
        tracks: Sequence[Track],
        timestamp_ns: int,
        wall_time: float,
        width: int,
        height: int,
        margin: float,
        cooldown_s: float,
    ) -> list[CrossingEvent]:
        events: list[CrossingEvent] = []
        margin_px = margin * height
        cooldown_ns = int(cooldown_s * NS_PER_S)
        for line in self._lines.values():
            a = (line.start[0] * width, line.start[1] * height)
            b = (line.end[0] * width, line.end[1] * height)
            for track in tracks:
                direction = self._advance(
                    (line.id, track.track_id), track.anchor, a, b, timestamp_ns, margin_px, cooldown_ns
                )
                if direction is not None:
                    self._count(line.id, track.class_name, direction)
                    x, y = track.anchor
                    events.append(
                        CrossingEvent(
                            line_id=line.id,
                            line_name=line.name,
                            track_id=track.track_id,
                            class_name=track.class_name,
                            direction=direction,
                            position=(round(x / width, 4), round(y / height, 4)),
                            speed_px_s=round(track.speed, 1),
                            timestamp_ns=timestamp_ns,
                            wall_time=wall_time,
                        )
                    )
        stale = [k for k, p in self._passages.items() if timestamp_ns - p.last_seen_ns > self._stale_ns]
        for key in stale:
            del self._passages[key]
        return events

    def _advance(
        self,
        key: tuple[str, int],
        point: Point,
        a: Point,
        b: Point,
        now_ns: int,
        margin_px: float,
        cooldown_ns: int,
    ) -> Direction | None:
        distance = signed_distance(a, b, point)
        side = 1 if distance > 0 else -1
        passage = self._passages.get(key)
        if passage is None:
            self._passages[key] = _Passage(point, side, last_seen_ns=now_ns)
            return None

        if segment_crosses(passage.last_point, point, a, b):
            passage.crossed = not passage.crossed
        passage.last_point = point
        passage.last_seen_ns = now_ns

        if abs(distance) < margin_px:
            return None  # inside the hysteresis band: undecided
        if side == passage.side:
            passage.crossed = False  # came back, or went around the end and returned
            return None
        if not passage.crossed:
            passage.side = side  # changed side without touching the segment
            return None
        if passage.last_count_ns is not None and now_ns - passage.last_count_ns < cooldown_ns:
            return None
        passage.side = side
        passage.crossed = False
        passage.last_count_ns = now_ns
        return "IN" if side > 0 else "OUT"

    def _count(self, line_id: str, class_name: str, direction: Direction) -> None:
        stats = self._stats[line_id]
        per_class = stats.by_class.setdefault(class_name, {"in": 0, "out": 0})
        if direction == "IN":
            stats.in_count += 1
            per_class["in"] += 1
        else:
            stats.out_count += 1
            per_class["out"] += 1
