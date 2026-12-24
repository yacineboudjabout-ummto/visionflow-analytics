"""OpenCV overlay renderer. Draws in place on a frame owned by the caller."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from visionflow.analytics.engine import Trail
from visionflow.analytics.geometry import polygon_contour
from visionflow.config import GeometryConfig, OverlayConfig
from visionflow.types import Frame, LineStats, Track, ZoneStats

Color = tuple[int, int, int]  # BGR

#: Matches the dashboard's class colours (static/app.js).
CLASS_COLORS: dict[str, Color] = {
    "person": (0xD6, 0xA8, 0x08),
    "bicycle": (0x3D, 0xA3, 0x65),
    "car": (0x06, 0x86, 0xD9),
    "motorcycle": (0xF6, 0x5C, 0x8B),
    "bus": (0x99, 0x48, 0xEC),
    "truck": (0xF0, 0x7A, 0x4F),
}
_DEFAULT_COLOR: Color = (200, 200, 200)
_LINE_COLOR: Color = (0xEE, 0xD3, 0x22)
_ZONE_COLOR: Color = (0x99, 0xD3, 0x34)
_ALERT_COLOR: Color = (0x24, 0xBF, 0xFB)
_INK: Color = (0xF6, 0xF4, 0xF3)
_PANEL: Color = (0x10, 0x0B, 0x09)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_TRAIL_BANDS = 5


@dataclass(slots=True)
class Hud:
    fps: float
    latency_ms: float
    tracks: int
    device: str


class Annotator:
    def draw(
        self,
        frame: Frame,
        tracks: Sequence[Track],
        trails: Mapping[int, Trail],
        geometry: GeometryConfig,
        line_stats: Sequence[LineStats],
        zone_stats: Sequence[ZoneStats],
        overlays: OverlayConfig,
        hud: Hud | None = None,
        alert_zones: frozenset[str] = frozenset(),
    ) -> Frame:
        height, width = frame.shape[:2]
        scale = max(height / 720.0, 0.5)
        if overlays.zones and geometry.zones:
            self._zones(frame, geometry, zone_stats, alert_zones, width, height, scale)
        if overlays.trails:
            for track in tracks:
                if (trail := trails.get(track.track_id)) is not None:
                    self._trail(frame, trail, CLASS_COLORS.get(track.class_name, _DEFAULT_COLOR), scale)
        if overlays.lines and geometry.lines:
            self._lines(frame, geometry, line_stats, width, height, scale)
        if overlays.boxes or overlays.ids:
            for track in tracks:
                self._track(frame, track, trails.get(track.track_id), overlays, scale)
        if overlays.hud and hud is not None:
            self._hud(frame, hud, scale)
        return frame

    # -- layers ----------------------------------------------------------------------------

    def _zones(
        self,
        frame: Frame,
        geometry: GeometryConfig,
        stats: Sequence[ZoneStats],
        alert_zones: frozenset[str],
        width: int,
        height: int,
        scale: float,
    ) -> None:
        by_id = {s.zone_id: s for s in stats}
        for zone in geometry.zones:
            color = _ALERT_COLOR if zone.id in alert_zones else _ZONE_COLOR
            points = polygon_contour(zone.polygon, width, height).astype(np.int32)
            x, y, w, h = cv2.boundingRect(points)
            roi = frame[max(y, 0) : y + h, max(x, 0) : x + w]
            if roi.size:
                # Blending only the bounding box is far cheaper than copying the whole frame.
                tint = roi.copy()
                cv2.fillPoly(tint, [points - (max(x, 0), max(y, 0))], color)
                cv2.addWeighted(tint, 0.14, roi, 0.86, 0, roi)
            cv2.polylines(frame, [points], True, color, max(1, round(1.5 * scale)), cv2.LINE_AA)
            stat = by_id.get(zone.id)
            text = f"{zone.name}  {stat.occupancy}" if stat else zone.name
            top = points[:, 0][points[:, 0, 1].argmin()]
            self._label(frame, text, int(top[0]), int(top[1]) + round(22 * scale), color, scale)

    def _lines(
        self,
        frame: Frame,
        geometry: GeometryConfig,
        stats: Sequence[LineStats],
        width: int,
        height: int,
        scale: float,
    ) -> None:
        by_id = {s.line_id: s for s in stats}
        for line in geometry.lines:
            a = np.array([line.start[0] * width, line.start[1] * height])
            b = np.array([line.end[0] * width, line.end[1] * height])
            pa, pb = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
            cv2.line(frame, pa, pb, _PANEL, round(5 * scale), cv2.LINE_AA)
            cv2.line(frame, pa, pb, _LINE_COLOR, max(1, round(2 * scale)), cv2.LINE_AA)
            for p in (pa, pb):
                cv2.circle(frame, p, round(5 * scale), _LINE_COLOR, -1, cv2.LINE_AA)
            # The arrow points to the IN side.
            direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
            middle = (a + b) / 2
            tip = middle + np.array([-direction[1], direction[0]]) * 28 * scale
            cv2.arrowedLine(
                frame,
                (int(middle[0]), int(middle[1])),
                (int(tip[0]), int(tip[1])),
                _LINE_COLOR,
                max(1, round(2 * scale)),
                cv2.LINE_AA,
                tipLength=0.4,
            )
            stat = by_id.get(line.id)
            text = f"{line.name}  IN {stat.in_count}  OUT {stat.out_count}" if stat else line.name
            self._label(frame, text, pa[0] + round(10 * scale), pa[1] - round(8 * scale), _LINE_COLOR, scale)

    @staticmethod
    def _trail(frame: Frame, trail: Trail, color: Color, scale: float) -> None:
        if len(trail.points) < 2:
            return
        points = np.rint(np.asarray(trail.points)).astype(np.int32).reshape(-1, 1, 2)
        n = len(points)
        bands = min(_TRAIL_BANDS, n - 1)
        edges = np.linspace(0, n - 1, bands + 1).astype(int)
        for i in range(bands):
            fade = (i + 1) / bands
            shade = (int(color[0] * fade), int(color[1] * fade), int(color[2] * fade))
            thickness = max(1, round((1 + 2 * fade) * scale))
            cv2.polylines(frame, [points[edges[i] : edges[i + 1] + 1]], False, shade, thickness, cv2.LINE_AA)

    def _track(
        self, frame: Frame, track: Track, trail: Trail | None, overlays: OverlayConfig, scale: float
    ) -> None:
        color = CLASS_COLORS.get(track.class_name, _DEFAULT_COLOR)
        x1, y1, x2, y2 = (round(v) for v in track.bbox)
        if overlays.boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, round(2 * scale)), cv2.LINE_AA)
        if overlays.ids:
            speed = trail.speed if trail is not None else track.speed
            text = f"#{track.track_id} {track.class_name} {speed:.0f}px/s"
            self._label(frame, text, x1, y1 - round(5 * scale), color, scale * 0.9)

    @staticmethod
    def _label(frame: Frame, text: str, x: int, y: int, accent: Color, scale: float) -> None:
        """Text on a dark plate with an accent bar; ``(x, y)`` is the bottom-left corner."""
        font_scale = 0.48 * scale
        (w, h), baseline = cv2.getTextSize(text, _FONT, font_scale, 1)
        pad = max(2, round(4 * scale))
        height, width = frame.shape[:2]
        x = min(max(x, 0), max(width - w - 3 * pad, 0))
        y = min(max(y, h + baseline + pad), height - 1)
        cv2.rectangle(frame, (x, y - h - baseline - pad), (x + w + 3 * pad, y), _PANEL, -1)
        cv2.rectangle(frame, (x, y - h - baseline - pad), (x + max(2, pad // 2), y), accent, -1)
        cv2.putText(frame, text, (x + 2 * pad, y - baseline), _FONT, font_scale, _INK, 1, cv2.LINE_AA)

    @staticmethod
    def _hud(frame: Frame, hud: Hud, scale: float) -> None:
        text = f"{hud.fps:5.1f} FPS   {hud.latency_ms:5.1f} ms   {hud.tracks} tracks   {hud.device}"
        font_scale = 0.55 * scale
        (w, h), baseline = cv2.getTextSize(text, _FONT, font_scale, 1)
        pad = round(8 * scale)
        roi = frame[pad : pad * 3 + h + baseline, pad : pad * 3 + w]
        cv2.addWeighted(roi, 0.25, np.full_like(roi, _PANEL), 0.75, 0, roi)
        cv2.putText(frame, text, (2 * pad, 2 * pad + h), _FONT, font_scale, _INK, 1, cv2.LINE_AA)
