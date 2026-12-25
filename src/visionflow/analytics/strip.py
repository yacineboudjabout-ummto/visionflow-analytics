"""The passage strip: a photo-finish picture of everything that crosses a counting line.

A photo-finish camera looks through a narrow slit and lays what it sees side by side, so the picture's
horizontal axis is time. Here the slit is the counting line. Whatever crosses it leaves a portrait.

* **Columns are moments.** Column ``n`` is the ``n``-th sixtieth of a second on the monotonic clock, for
  every line. Missing frames and breaks in time therefore stay visible: they are columns nobody filled.
  ``spans`` lists the ``[start, end)`` runs of columns that were filled.
* **Rows are places along the line**, with the end nearer the bottom of the frame at the bottom. The slit
  reaches a little past the upper end, because people are counted by their feet and stand above them.
  ``far_end`` tells how far down the strip the real line begins, as a fraction of its height.
* **Moving objects are interpolated.** A frame arrives every few columns. Copying its pixels into all of
  them would make a comb. The tracker knows how fast each object moves, so each column is read from where
  that part of the object is now, given that it was in the slit a few milliseconds ago.

Old columns are kept as small JPEG chunks in a bounded ring in memory. Nothing is written to disk.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from visionflow.config import LineConfig
from visionflow.types import NS_PER_S, CrossingEvent, Frame, Track

COLUMNS_PER_S = 60
ROWS = 176
CHUNK_COLUMNS = 120
KEEP_S = 600
_KEEP_CHUNKS = KEEP_S * COLUMNS_PER_S // CHUNK_COLUMNS
_RAW_CHUNKS = 3  # the newest chunks also stay uncompressed, for viewers following live
_MAX_GAP_S = 0.5
_HEADROOM = 0.13  # of the frame height: about one person
_JPEG_QUALITY = 85


def column_at(timestamp_ns: int) -> int:
    return timestamp_ns * COLUMNS_PER_S // NS_PER_S


class _Slit:
    """Where one line's strip samples the frame."""

    def __init__(self, line: LineConfig, width: int, height: int) -> None:
        ends = [np.array([x * width, y * height]) for x, y in (line.start, line.end)]
        far, near = sorted(ends, key=lambda p: float(p[1]))
        along = far - near
        length = max(float(np.hypot(*along)), 1.0)
        # Only a line that climbs the picture has bodies standing above its end.
        climb = abs(float(along[1])) / length
        extra = min(_HEADROOM * height * climb / length, 1.0)
        top = far + along * extra
        for axis, limit in ((0, width - 1), (1, height - 1)):
            if not 0 <= top[axis] <= limit and top[axis] != far[axis]:
                edge = min(max(float(top[axis]), 0.0), float(limit))
                extra *= max((edge - far[axis]) / (top[axis] - far[axis]), 0.0)
                top = far + along * extra
        self.near, self.top = near, top
        self.far_end = extra / (1 + extra)
        steps = np.linspace(0.0, 1.0, ROWS, dtype=np.float32)
        self.xs = (top[0] + (near[0] - top[0]) * steps).astype(np.float32)
        self.ys = (top[1] + (near[1] - top[1]) * steps).astype(np.float32)

    def row_fraction(self, x: float, y: float) -> float:
        axis = self.near - self.top
        share = float(np.dot(np.array([x, y]) - self.top, axis) / max(float(np.dot(axis, axis)), 1.0))
        return min(max(share, 0.0), 1.0)

    def sample(self, frame: Frame, tracks: Sequence[Track], ages: NDArray[np.float32]) -> Frame:
        """One column per entry of ``ages``, which says how many seconds before ``frame`` it was."""
        vx = np.zeros(ROWS, dtype=np.float32)
        vy = np.zeros(ROWS, dtype=np.float32)
        oldest = float(ages.max(initial=0.0))
        for track in sorted(tracks, key=lambda t: t.bbox[3]):  # nearer objects hide those behind
            x1, y1, x2, y2 = track.bbox
            reach_x, reach_y = abs(track.velocity[0]) * oldest, abs(track.velocity[1]) * oldest
            inside = (
                (self.xs >= x1 - reach_x)
                & (self.xs <= x2 + reach_x)
                & (self.ys >= y1 - reach_y)
                & (self.ys <= y2 + reach_y)
            )
            vx[inside], vy[inside] = track.velocity
        map_x = self.xs[:, None] + vx[:, None] * ages[None, :]
        map_y = self.ys[:, None] + vy[:, None] * ages[None, :]
        sampled = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.asarray(sampled, dtype=np.uint8)


@dataclass(slots=True)
class _Strip:
    line: LineConfig
    slit: _Slit
    revision: int
    epoch: int | None = None
    last_ns: int = 0
    latest: int = -1  # newest filled column
    raw: dict[int, Frame] = field(default_factory=dict)
    packed: dict[int, bytes] = field(default_factory=dict)
    spans: deque[list[int]] = field(default_factory=deque)
    marks: deque[dict[str, Any]] = field(default_factory=deque)


@dataclass(slots=True, frozen=True)
class StripTail:
    first: int
    pixels: Frame  # BGR, ROWS high
    info: dict[str, Any]


class StripRecorder:
    """Written by the analytics thread, read by any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._strips: dict[str, _Strip] = {}
        self._size = (0, 0)
        self._revisions = 0

    # -- analytics thread ------------------------------------------------------------------

    def sync(self, lines: Iterable[LineConfig], width: int, height: int) -> None:
        """Follow the current lines. A strip survives renaming; a moved line starts a new one."""
        with self._lock:
            strips = {}
            for line in lines:
                old = self._strips.get(line.id)
                if (
                    old
                    and self._size == (width, height)
                    and (old.line.start, old.line.end)
                    == (
                        line.start,
                        line.end,
                    )
                ):
                    old.line = line
                    strips[line.id] = old
                else:
                    self._revisions += 1
                    strips[line.id] = _Strip(line, _Slit(line, width, height), self._revisions)
            self._strips, self._size = strips, (width, height)

    def append(self, frame: Frame, tracks: Sequence[Track], timestamp_ns: int, epoch: int) -> None:
        """Record what the slits see. ``frame`` must still be clean: nothing drawn on it."""
        column = column_at(timestamp_ns)
        with self._lock:
            for strip in self._strips.values():
                if column <= strip.latest:
                    continue
                joined = strip.epoch == epoch and (timestamp_ns - strip.last_ns) <= _MAX_GAP_S * NS_PER_S
                first = strip.latest + 1 if joined else column
                strip.epoch, strip.last_ns = epoch, timestamp_ns
                columns = np.arange(first, column + 1)
                ages = ((column - columns) / COLUMNS_PER_S).astype(np.float32)
                self._write(strip, first, strip.slit.sample(frame, tracks, ages))
                if joined:
                    strip.spans[-1][1] = column + 1
                else:
                    strip.spans.append([first, column + 1])
                strip.latest = column

    def mark(self, event: CrossingEvent, event_id: int) -> None:
        """Pin a counted crossing to the strip."""
        with self._lock:
            strip = self._strips.get(event.line_id)
            if strip is None:
                return
            width, height = self._size
            x, y = event.position
            strip.marks.append(
                {
                    "id": event_id,
                    "column": column_at(event.timestamp_ns),
                    "wall": round(event.wall_time, 3),
                    "direction": event.direction,
                    "track": event.track_id,
                    "class": event.class_name,
                    "row": round(strip.slit.row_fraction(x * width, y * height), 3),
                }
            )

    @staticmethod
    def _write(strip: _Strip, first: int, pixels: Frame) -> None:
        position = 0
        while position < pixels.shape[1]:
            chunk, offset = divmod(first + position, CHUNK_COLUMNS)
            if chunk not in strip.raw:
                for finished in strip.raw.keys() - strip.packed.keys():
                    ok, data = cv2.imencode(
                        ".jpg", strip.raw[finished], [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY]
                    )
                    if ok:
                        strip.packed[finished] = data.tobytes()
                strip.raw[chunk] = np.zeros((ROWS, CHUNK_COLUMNS, 3), dtype=np.uint8)
                StripRecorder._expire(strip, chunk)
            count = min(CHUNK_COLUMNS - offset, pixels.shape[1] - position)
            strip.raw[chunk][:, offset : offset + count] = pixels[:, position : position + count]
            position += count

    @staticmethod
    def _expire(strip: _Strip, newest: int) -> None:
        for chunk in [c for c in strip.raw if c <= newest - _RAW_CHUNKS]:
            del strip.raw[chunk]
        for chunk in [c for c in strip.packed if c < newest - _KEEP_CHUNKS]:
            del strip.packed[chunk]
        oldest = (newest - _KEEP_CHUNKS) * CHUNK_COLUMNS
        while strip.spans and strip.spans[0][1] <= oldest:
            strip.spans.popleft()
        while strip.marks and strip.marks[0]["column"] < oldest:
            strip.marks.popleft()

    # -- any thread ------------------------------------------------------------------------

    def clear(self) -> None:
        with self._lock:
            self._strips = {}  # the next frame starts new ones

    def history(self, line_id: str) -> dict[str, Any] | None:
        """What can be fetched for a line, or None when it has no strip yet."""
        with self._lock:
            strip = self._strips.get(line_id)
            if strip is None:
                return None
            chunks = sorted(strip.packed)
            return {
                "line": line_id,
                "rev": strip.revision,
                "rows": ROWS,
                "columns_per_s": COLUMNS_PER_S,
                "chunk_columns": CHUNK_COLUMNS,
                "keep_s": KEEP_S,
                "far_end": round(strip.slit.far_end, 4),
                "chunks": chunks,
                "live_from": min((c for c in strip.raw if c not in strip.packed), default=0) * CHUNK_COLUMNS,
                "spans": [list(span) for span in strip.spans],
                "marks": list(strip.marks),
            }

    def chunk(self, line_id: str, revision: int, chunk: int) -> bytes | None:
        with self._lock:
            strip = self._strips.get(line_id)
            return strip.packed.get(chunk) if strip and strip.revision == revision else None

    def tail(self, line_id: str, after: int) -> StripTail | None:
        """Columns newer than ``after``, or None. A reader far behind skips to what is still raw."""
        with self._lock:
            strip = self._strips.get(line_id)
            if strip is None or strip.latest <= after or not strip.raw:
                return None
            first = max(after + 1, min(strip.raw) * CHUNK_COLUMNS)
            end = strip.latest + 1
            pixels = np.zeros((ROWS, end - first, 3), dtype=np.uint8)
            for chunk, data in strip.raw.items():
                start = chunk * CHUNK_COLUMNS
                a, b = max(first, start), min(end, start + CHUNK_COLUMNS)
                if a < b:
                    pixels[:, a - first : b - first] = data[:, a - start : b - start]
            info = {
                "line": line_id,
                "rev": strip.revision,
                "first": first,
                "count": end - first,
                "rows": ROWS,
                "spans": [[max(a, first), b] for a, b in strip.spans if b > first],
                "marks": [m for m in strip.marks if m["column"] >= first],
            }
            return StripTail(first, pixels, info)
