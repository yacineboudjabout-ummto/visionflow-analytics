"""Procedural street scene for demos and tests without a camera, a video file or a network.

Only pixels leave this module. No ground truth is exposed, so the detector has to find these objects
exactly as it would in real footage.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from visionflow.types import Frame

Color = tuple[int, int, int]  # BGR

WIDTH, HEIGHT, FPS = 1280, 720, 30.0
_SS = 3  # sprites are drawn at 3x and downsampled, for smooth edges
_WALK_POSES = 12
_BODY_COLORS: tuple[Color, ...] = (
    (42, 38, 168),
    (150, 84, 28),
    (208, 208, 212),
    (46, 44, 42),
    (96, 118, 60),
    (32, 130, 206),
    (128, 124, 120),
)
_SKIN: tuple[Color, ...] = ((150, 184, 226), (98, 134, 184), (58, 84, 128))
_TOPS: tuple[Color, ...] = (
    (60, 60, 190),
    (170, 110, 40),
    (70, 140, 70),
    (40, 40, 44),
    (190, 190, 196),
    (40, 170, 220),
)
_TROUSERS: tuple[Color, ...] = ((96, 62, 40), (48, 46, 46), (110, 118, 128))


@dataclass(slots=True, eq=False)
class Sprite:
    """Premultiplied BGR plus inverse alpha, ready for fast compositing."""

    color: NDArray[np.uint16]
    inverse: NDArray[np.uint16]

    @property
    def size(self) -> tuple[int, int]:
        return self.color.shape[1], self.color.shape[0]


def _shade(color: Color, factor: float) -> Color:
    b, g, r = (int(min(255, max(0, c * factor))) for c in color)
    return (b, g, r)


class _Canvas:
    """Draws anti-aliased shapes in sprite units and records coverage."""

    def __init__(self, width: float, height: float, scale: float) -> None:
        self._k = scale * _SS
        self._out = (max(1, round(width * scale)), max(1, round(height * scale)))
        shape = (self._out[1] * _SS, self._out[0] * _SS)
        self.bgr = np.zeros((*shape, 3), dtype=np.uint8)
        self.mask = np.zeros(shape, dtype=np.uint8)

    def _points(self, points: list[tuple[float, float]]) -> NDArray[np.int32]:
        return np.rint(np.array(points) * self._k).astype(np.int32).reshape(-1, 1, 2)

    def polygon(self, points: list[tuple[float, float]], color: Color) -> None:
        pts = self._points(points)
        cv2.fillPoly(self.bgr, [pts], color)
        cv2.fillPoly(self.mask, [pts], 255)

    def rect(self, x1: float, y1: float, x2: float, y2: float, color: Color) -> None:
        self.polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], color)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, color: Color) -> None:
        center, axes = (round(cx * self._k), round(cy * self._k)), (round(rx * self._k), round(ry * self._k))
        cv2.ellipse(self.bgr, center, axes, 0, 0, 360, color, -1)
        cv2.ellipse(self.mask, center, axes, 0, 0, 360, 255, -1)

    def limb(self, points: list[tuple[float, float]], width: float, color: Color) -> None:
        pts, thickness = self._points(points), max(1, round(width * self._k))
        cv2.polylines(self.bgr, [pts], False, color, thickness, cv2.LINE_8)
        cv2.polylines(self.mask, [pts], False, 255, thickness, cv2.LINE_8)

    def gradient(self, top: float, bottom: float) -> None:
        """Light from above: brighten the top of the sprite and darken its underside."""
        ramp = np.linspace(top, bottom, self.bgr.shape[0], dtype=np.float32)[:, None, None]
        self.bgr = np.clip(self.bgr * ramp, 0, 255).astype(np.uint8)

    def finish(self, mirror: bool = False) -> Sprite:
        alpha = self.mask.astype(np.float32) / 255.0
        color = self.bgr.astype(np.float32) * alpha[..., None]
        color = np.asarray(cv2.resize(color, self._out, interpolation=cv2.INTER_AREA), np.float32)
        alpha = np.asarray(cv2.resize(alpha, self._out, interpolation=cv2.INTER_AREA), np.float32)
        if mirror:
            color, alpha = color[:, ::-1], alpha[:, ::-1]
        inverse = np.rint((1.0 - alpha) * 256).astype(np.uint16)
        return Sprite(np.rint(color).astype(np.uint16), np.repeat(inverse[..., None], 3, axis=2))


def _wheel(c: _Canvas, x: float, y: float, r: float) -> None:
    c.ellipse(x, y, r, r, (24, 24, 26))
    c.ellipse(x, y, r * 0.62, r * 0.62, (158, 160, 164))
    c.ellipse(x, y, r * 0.5, r * 0.5, (104, 106, 110))
    for i in range(5):
        a = i * 2 * math.pi / 5
        c.limb([(x, y), (x + r * 0.55 * math.cos(a), y + r * 0.55 * math.sin(a))], r * 0.14, (176, 178, 182))
    c.ellipse(x, y, r * 0.15, r * 0.15, (60, 60, 62))


def draw_car(color: Color, scale: float, mirror: bool) -> Sprite:
    """A sedan facing right, 4.4 m x 1.45 m in units of centimetres."""
    c = _Canvas(440, 148, scale)
    c.polygon(
        [(4, 78), (10, 62), (70, 54), (120, 14), (150, 6), (250, 6), (286, 16), (336, 54), (410, 66), (432, 80),
         (436, 108), (428, 120), (8, 120), (2, 104)], color)  # fmt: skip
    c.polygon([(4, 100), (436, 100), (428, 122), (8, 122)], _shade(color, 0.62))
    glass, frame = (92, 78, 64), (30, 28, 28)
    c.polygon([(84, 54), (126, 18), (152, 12), (248, 12), (280, 20), (322, 54)], frame)
    c.polygon([(94, 52), (130, 21), (154, 16), (192, 16), (192, 52)], glass)
    c.polygon([(202, 52), (202, 16), (246, 16), (274, 23), (308, 52)], glass)
    c.polygon([(120, 34), (134, 22), (160, 18), (140, 40)], (150, 136, 120))
    c.polygon([(214, 40), (230, 18), (250, 18), (232, 44)], (150, 136, 120))
    c.limb([(12, 74), (430, 82)], 2, _shade(color, 1.35))
    for x in (92, 197, 312):
        c.limb([(x, 58), (x + 2, 112)], 1.6, _shade(color, 0.5))
    c.rect(158, 66, 178, 70, _shade(color, 0.45))
    c.rect(262, 66, 282, 70, _shade(color, 0.45))
    c.polygon([(296, 50), (312, 44), (318, 54), (300, 57)], _shade(color, 0.8))
    c.polygon([(404, 70), (430, 80), (432, 90), (406, 86)], (226, 240, 246))
    c.polygon([(4, 74), (20, 70), (22, 88), (4, 90)], (40, 34, 190))
    c.rect(418, 104, 436, 112, (30, 30, 32))
    c.gradient(1.18, 0.78)
    for x in (84, 350):
        c.ellipse(x, 116, 36, 34, (18, 18, 20))
        _wheel(c, x, 117, 30)
    return c.finish(mirror)


def draw_bus(color: Color, scale: float, mirror: bool) -> Sprite:
    c = _Canvas(1080, 300, scale)
    c.polygon([(6, 22), (22, 6), (1050, 6), (1070, 26), (1076, 150), (1074, 262), (8, 262)], color)
    c.rect(8, 196, 1074, 214, (232, 232, 234))
    c.rect(8, 236, 1074, 262, _shade(color, 0.55))
    c.rect(24, 44, 1010, 142, (28, 26, 26))
    for i in range(8):
        x = 32 + i * 116
        c.rect(x, 50, x + 106, 136, (104, 90, 74))
        c.polygon([(x + 18, 136), (x + 52, 50), (x + 74, 50), (x + 40, 136)], (150, 138, 120))
        if i % 3 != 1:
            c.ellipse(x + 58, 104, 13, 16, (58, 62, 78))
            c.rect(x + 38, 118, x + 78, 136, (66, 58, 62))
    for x in (330, 884):
        c.rect(x, 44, x + 92, 250, (24, 24, 26))
        c.rect(x + 6, 52, x + 43, 242, (112, 98, 82))
        c.rect(x + 49, 52, x + 86, 242, (112, 98, 82))
    c.polygon([(1018, 40), (1064, 40), (1072, 156), (1018, 156)], (108, 94, 78))
    c.rect(700, 14, 980, 36, (20, 20, 20))
    c.rect(716, 19, 960, 31, (40, 170, 240))
    c.rect(1056, 206, 1076, 228, (224, 238, 244))
    c.rect(6, 206, 16, 234, (40, 34, 190))
    c.gradient(1.12, 0.82)
    for x in (206, 800):
        c.ellipse(x, 254, 52, 50, (16, 16, 18))
        _wheel(c, x, 254, 44)
    return c.finish(mirror)


def draw_truck(color: Color, scale: float, mirror: bool) -> Sprite:
    c = _Canvas(760, 310, scale)
    c.rect(20, 226, 740, 254, (40, 40, 44))
    c.rect(4, 6, 540, 232, (214, 216, 218))
    c.rect(4, 6, 540, 16, (160, 162, 166))
    c.rect(4, 218, 540, 232, (120, 122, 126))
    for x in range(40, 540, 46):
        c.limb([(x, 18), (x, 216)], 1.6, (184, 186, 190))
    c.polygon(
        [(556, 60), (572, 46), (668, 46), (700, 60), (734, 150), (752, 164), (754, 244), (556, 244)], color
    )
    c.polygon([(606, 70), (664, 70), (684, 82), (708, 148), (606, 148)], (34, 32, 32))
    c.polygon([(612, 76), (662, 76), (678, 86), (698, 142), (612, 142)], (112, 98, 80))
    c.limb([(600, 66), (600, 238)], 2.4, _shade(color, 0.5))
    c.rect(612, 160, 636, 166, _shade(color, 0.4))
    c.rect(706, 84, 716, 130, (26, 26, 28))
    c.rect(734, 178, 754, 200, (226, 240, 246))
    c.rect(700, 226, 758, 250, (46, 46, 50))
    c.gradient(1.1, 0.8)
    for x in (110, 210, 650):
        c.ellipse(x, 258, 50, 48, (16, 16, 18))
        _wheel(c, x, 260, 45)
    return c.finish(mirror)


def draw_person(
    skin: Color, top: Color, trousers: Color, phase: float | None, scale: float, mirror: bool
) -> Sprite:
    """A pedestrian 1.76 m tall. ``phase`` is the point in the walk cycle; None stands still."""
    c = _Canvas(96, 180, scale)
    swing = 0.0 if phase is None else math.sin(phase)
    lift = 0.0 if phase is None else math.cos(phase)
    hip, shoulder = (48.0, 92.0), (48.0, 40.0)
    shoe = (34, 32, 36)

    def leg(direction: float, raise_: float, color: Color) -> None:
        knee = (hip[0] + direction * 13 + 3, 128.0 - max(raise_, 0) * 4)
        foot = (hip[0] + direction * 25 - max(raise_, 0) * 6, 168.0 - max(raise_, 0) * 9)
        c.limb([hip, knee, foot], 13, color)
        c.limb([(foot[0] - 2, foot[1] + 5), (foot[0] + 11, foot[1] + 6)], 8, shoe)

    def arm(direction: float, color: Color) -> None:
        elbow = (shoulder[0] + direction * 14, 66.0)
        hand = (shoulder[0] + direction * 20 + 6, 88.0)
        c.limb([(shoulder[0], shoulder[1] + 4), elbow, hand], 9, color)
        c.ellipse(hand[0], hand[1] + 2, 5, 6, skin)

    spread = 0.22 if phase is None else 0.0
    arm(-swing - spread, _shade(top, 0.62))
    leg(-swing - spread, -lift, _shade(trousers, 0.72))
    leg(swing + spread, lift, trousers)
    c.polygon([(34, 36), (44, 31), (54, 31), (63, 37), (64, 70), (62, 97), (35, 97), (34, 70)], top)
    c.polygon([(34, 36), (42, 33), (42, 97), (35, 97), (34, 70)], _shade(top, 0.78))
    arm(swing + spread, _shade(top, 0.88))
    c.rect(44, 24, 53, 35, _shade(skin, 0.85))
    c.ellipse(49, 16, 10, 13, skin)
    c.ellipse(46, 11, 11, 9.5, (32, 34, 42))
    c.ellipse(41, 16, 6, 9, (32, 34, 42))
    c.gradient(1.1, 0.85)
    return c.finish(mirror)


@dataclass(slots=True, eq=False)
class _Actor:
    sprites: list[Sprite]
    x: float  # centre, px
    foot_y: float
    speed: float  # px/s, signed
    stride_px: float = 0.0  # distance per walk cycle; 0 for vehicles
    pause_at: float | None = None
    pause_left: float = 0.0
    standing: Sprite | None = None
    shadow: Sprite = field(init=False)

    def __post_init__(self) -> None:
        width = self.sprites[0].size[0]
        w, h = round(width * 1.06), max(4, round(width * (0.07 if self.stride_px == 0 else 0.2)))
        blob = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(blob, (w // 2, h // 2), (w // 2 - 2, max(1, h // 2 - 1)), 0, 0, 360, 0.5, -1)
        blob = np.asarray(cv2.GaussianBlur(blob, (0, 0), max(1.0, h / 6)), np.float32)
        inverse = np.rint((1 - blob) * 256).astype(np.uint16)
        self.shadow = Sprite(np.zeros((h, w, 3), np.uint16), np.repeat(inverse[..., None], 3, axis=2))

    def step(self, dt: float) -> None:
        if self.pause_at is not None and (self.x - self.pause_at) * self.speed >= 0:
            if self.pause_left > 0:
                self.pause_left -= dt
                return
            self.pause_at = None
        self.x += self.speed * dt

    @property
    def paused(self) -> bool:
        return self.pause_at is not None and (self.x - self.pause_at) * self.speed >= 0

    @property
    def sprite(self) -> Sprite:
        if self.stride_px == 0:
            return self.sprites[0]
        if self.paused and self.standing is not None:
            return self.standing
        return self.sprites[int(abs(self.x) / self.stride_px * _WALK_POSES) % _WALK_POSES]

    @property
    def gone(self) -> bool:
        half = self.sprites[0].size[0] / 2 + 10
        return self.x < -half if self.speed < 0 else self.x > WIDTH + half


def _composite(frame: Frame, sprite: Sprite, left: int, top: int) -> None:
    w, h = sprite.size
    x0, x1 = max(left, 0), min(left + w, frame.shape[1])
    y0, y1 = max(top, 0), min(top + h, frame.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    window = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
    roi = frame[y0:y1, x0:x1]
    roi[:] = ((roi * sprite.inverse[window]) >> 8) + sprite.color[window]


def _background(rng: np.random.Generator) -> Frame:
    """Buildings, pavement and a two-way road."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    img[:210] = (176, 170, 164)
    x = 0
    facades = [(122, 138, 158), (104, 112, 126), (142, 150, 158), (96, 116, 146), (128, 128, 134)]
    i = 0
    while x < WIDTH:
        w = int(rng.integers(170, 280))
        img[0:210, x : x + w] = facades[i % len(facades)]
        for wy in range(14, 130, 58):
            for wx in range(x + 18, min(x + w - 40, WIDTH), 52):
                img[wy : wy + 40, wx : wx + 30] = (86, 78, 70)
                img[wy : wy + 18, wx + 2 : wx + 28] = (118, 108, 98)
        img[150:210, x + 12 : x + w - 12] = (70, 64, 60)
        img[136:150, x + 6 : x + w - 6] = facades[(i + 2) % len(facades)][::-1]
        x, i = x + w, i + 1
    img[210:392] = (164, 168, 172)  # pavement
    for y in range(210, 392, 30):
        img[y : y + 1] = (138, 142, 146)
    for px in range(0, WIDTH, 64):
        img[210:392, px : px + 1] = (146, 150, 154)
    img[384:394] = (120, 122, 126)  # kerb
    img[394:] = (78, 76, 76)  # asphalt
    img[402:406] = (190, 194, 196)
    for px in range(-20, WIDTH, 120):
        img[545:551, max(px, 0) : px + 62] = (196, 200, 202)
    img[708:712] = (190, 194, 196)
    noise = rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32)
    img += (noise * 5 + cv2.GaussianBlur(noise, (0, 0), 14) * 70)[..., None]
    return np.clip(cv2.GaussianBlur(img, (0, 0), 0.7), 0, 255).astype(np.uint8)


#: Lanes, back to front: ground line, direction, scale in px per cm, seconds between spawns.
_ROAD = ((500.0, -1, 0.60, (3.4, 5.6)), (672.0, 1, 0.74, (3.6, 6.2)))
_WALKWAYS = ((288.0, 1, 0.70, (3.2, 5.6)), (318.0, -1, 0.76, (3.4, 6.2)), (362.0, 1, 0.84, (3.6, 6.6)))


class SyntheticScene:
    """Deterministic for a given seed; runs forever."""

    fps = FPS

    def __init__(self, seed: int = 7) -> None:
        self._rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        self._background = _background(np_rng)
        self._noise = [np_rng.integers(0, 5, (HEIGHT, WIDTH, 3), dtype=np.uint8) for _ in range(4)]
        self._actors: list[_Actor] = []
        self._frame_index = 0
        self._cache: dict[tuple[object, ...], Sprite] = {}
        self._lanes = [("road", *lane) for lane in _ROAD] + [("walk", *lane) for lane in _WALKWAYS]
        self._next_spawn = [self._rng.uniform(0.0, 1.5) for _ in self._lanes]
        self._lane_actors: list[_Actor | None] = [None] * len(self._lanes)
        for _ in range(int(FPS * 6)):  # start with a populated street
            self._advance(1 / FPS)

    def read(self) -> Frame:
        self._advance(1 / FPS)
        frame = self._background.copy()
        for actor in sorted(self._actors, key=lambda a: a.foot_y):
            sprite = actor.sprite
            w, h = sprite.size
            sw, sh = actor.shadow.size
            left, foot = round(actor.x), round(actor.foot_y)
            _composite(frame, actor.shadow, left - sw // 2, foot - sh // 2 - 2)
            _composite(frame, sprite, left - w // 2, foot - h)
        self._frame_index += 1
        return np.asarray(cv2.add(frame, self._noise[self._frame_index % 4]), dtype=np.uint8)

    def close(self) -> None:
        pass

    # -- simulation ------------------------------------------------------------------------

    def _advance(self, dt: float) -> None:
        for actor in self._actors:
            actor.step(dt)
        self._actors = [a for a in self._actors if not a.gone]
        for i, (kind, foot_y, direction, scale, gap) in enumerate(self._lanes):
            self._next_spawn[i] -= dt
            if self._next_spawn[i] > 0:
                continue
            ahead = self._lane_actors[i]
            if kind == "road" and ahead is not None and ahead in self._actors:
                travelled = ahead.x if direction > 0 else WIDTH - ahead.x
                if travelled < ahead.sprites[0].size[0] / 2 + 60:
                    continue  # the previous vehicle has not cleared the entrance yet
            actor = self._spawn(kind, foot_y, direction, scale, ahead)
            self._lane_actors[i] = actor
            self._actors.append(actor)
            self._next_spawn[i] = self._rng.uniform(*gap)

    def _sprite(self, *key: object) -> Sprite:
        if key not in self._cache:
            draw, *args = key
            self._cache[key] = draw(*args)  # type: ignore[operator]
        return self._cache[key]

    def _spawn(self, kind: str, foot_y: float, direction: int, scale: float, ahead: _Actor | None) -> _Actor:
        rng = self._rng
        mirror = direction < 0
        if kind == "road":
            draw = rng.choices([draw_car, draw_bus, draw_truck], weights=[7, 1.4, 1.6])[0]
            size = scale if draw is draw_car else scale * 0.8  # keeps the far lane visible behind lorries
            sprite = self._sprite(draw, rng.choice(_BODY_COLORS), size, mirror)
            speed = rng.uniform(190, 260) * scale / 0.65 * (1.0 if draw is draw_car else 0.8)
            if ahead is not None and ahead in self._actors:
                speed = min(speed, abs(ahead.speed))  # no overtaking: vehicles never pass through each other
            half = sprite.size[0] / 2
            return _Actor([sprite], -half if direction > 0 else WIDTH + half, foot_y, speed * direction)
        look = (rng.choice(_SKIN), rng.choice(_TOPS), rng.choice(_TROUSERS))
        poses = [
            self._sprite(draw_person, *look, 2 * math.pi * i / _WALK_POSES, scale, mirror)
            for i in range(_WALK_POSES)
        ]
        half = poses[0].size[0] / 2
        actor = _Actor(
            poses,
            -half if direction > 0 else WIDTH + half,
            foot_y + rng.uniform(-8, 8),
            rng.uniform(75, 115) * scale / 0.76 * direction,
            stride_px=118 * scale,
            standing=self._sprite(draw_person, *look, None, scale, mirror),
        )
        if rng.random() < 0.45:  # some people stop at the plaza, which exercises dwell time
            actor.pause_at = rng.uniform(560, 820)
            actor.pause_left = rng.uniform(4, 18)
        return actor
