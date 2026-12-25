"""The binary messages behind the interactive dashboard. This docstring is their specification.

Every message is::

    4 bytes   header length N, unsigned, big-endian
    N bytes   header, UTF-8 JSON
    the rest  body

``/ws/live``: one per processed frame. The body is a clean JPEG, and the header describes that same
frame, so overlays cannot drift from the picture::

    t         capture time in ms, on the server's monotonic clock (shared with the strip)
    wall      the same moment in Unix seconds
    epoch     changes when time is not continuous: source switch, file loop, reconnect
    size      [width, height] of the analysed frame, in pixels
    geometry  revision of the lines and zones; fetch /api/lines and /api/zones when it changes
    tracks    [{id, class, conf, box: [x1, y1, x2, y2], speed, age, zones: {zone id: seconds}}]
              box is a fraction of the frame, speed is in px/s, age is seconds since first seen
    lines     {line id: [in, out]}
    zones     {zone id: [objects inside, over its limit]}

The counts are totals, not events, so a viewer that skips frames still ends up with the right numbers.

``/ws/heatmap``: a few per second. The body is ``rows * cols`` bytes, row by row, 0 to 255; the header is
``{t, cols, rows}``.

``/ws/strip?line=ID&after=COLUMN``: new passage strip columns. The body is raw RGB, ``rows`` high and
``count`` wide, row by row; the header is ``{line, rev, first, count, rows, spans, marks}``. See
:mod:`visionflow.analytics.strip` for what these mean.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from visionflow.analytics.engine import AnalyticsEngine
from visionflow.config import AlertConfig
from visionflow.types import NS_PER_S, FramePacket, Track


def pack(header: dict[str, Any], body: bytes) -> bytes:
    head = json.dumps(header, separators=(",", ":")).encode()
    return len(head).to_bytes(4, "big") + head + body


def unpack(message: bytes) -> tuple[dict[str, Any], bytes]:
    size = int.from_bytes(message[:4], "big")
    return json.loads(message[4 : 4 + size]), message[4 + size :]


def live_header(
    packet: FramePacket, tracks: Sequence[Track], engine: AnalyticsEngine, rules: AlertConfig, wall: float
) -> dict[str, Any]:
    """Describe one frame. Call it with the engine still in the state that frame left it in."""
    height, width = packet.frame.shape[:2]
    with engine.lock:
        dwells = engine.dwells()
        trails = engine.trails
        return {
            "t": round(packet.timestamp_ns / 1e6, 1),
            "wall": round(wall, 3),
            "epoch": packet.epoch,
            "size": [width, height],
            "geometry": engine.geometry_revision,
            "tracks": [
                {
                    "id": t.track_id,
                    "class": t.class_name,
                    "conf": round(t.confidence, 2),
                    "box": [
                        round(t.bbox[0] / width, 4),
                        round(t.bbox[1] / height, 4),
                        round(t.bbox[2] / width, 4),
                        round(t.bbox[3] / height, 4),
                    ],
                    "speed": round(trails[t.track_id].speed if t.track_id in trails else t.speed, 1),
                    "age": round((packet.timestamp_ns - t.first_seen_ns) / NS_PER_S, 1),
                    "zones": {zone: round(s, 1) for zone, s in dwells.get(t.track_id, {}).items()},
                }
                for t in tracks
            ],
            "lines": {s.line_id: [s.in_count, s.out_count] for s in engine.line_stats()},
            "zones": {zone: [n, over] for zone, (n, over) in engine.zone_loads(rules).items()},
        }
