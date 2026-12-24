"""Typed configuration: Pydantic v2 schema, YAML loading, and hot updates.

``AppConfig`` is immutable. ``ConfigStore`` swaps whole snapshots atomically, so pipeline threads read
``store.current`` once per frame and always see a consistent set of values without taking a lock.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from visionflow.analytics.geometry import polygon_area, polygon_is_simple

logger = logging.getLogger(__name__)

ClassName = Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"]
Colormap = Literal["TURBO", "INFERNO"]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]
NormPoint = tuple[Unit, Unit]

#: Supported target classes and their COCO indices.
COCO_CLASS_IDS: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}
CLASS_NAMES: dict[int, str] = {v: k for k, v in COCO_CLASS_IDS.items()}


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class SourceConfig(_Section):
    uri: str = "synthetic"
    loop: bool = True
    realtime: bool = True
    buffer_size: int = Field(2, ge=1, le=4)
    max_width: int = Field(1280, ge=160, le=7680)
    reconnect_initial_s: float = Field(0.5, gt=0)
    reconnect_max_s: float = Field(30.0, gt=0)
    open_timeout_s: float = Field(8.0, gt=0)
    read_timeout_s: float = Field(5.0, gt=0)
    synthetic_seed: int = 7

    @field_validator("uri", mode="before")
    @classmethod
    def _coerce_uri(cls, value: Any) -> Any:
        return str(value) if isinstance(value, int) else value


class DetectorConfig(_Section):
    backend: Literal["pytorch", "onnx"] = "pytorch"
    model: str = "models/yolo11n.pt"
    onnx_model: str = "models/yolo11n.onnx"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    half: bool = True
    imgsz: int = Field(640, ge=160, le=1920, multiple_of=32)
    confidence: float = Field(0.35, ge=0.05, le=0.95)
    iou: float = Field(0.6, ge=0.1, le=0.95)
    agnostic_nms: bool = True
    max_detections: int = Field(200, ge=1, le=1000)
    cpu_threads: int = Field(0, ge=0, le=256, description="0 selects the physical core count")
    classes: tuple[ClassName, ...] = Field(
        ("person", "bicycle", "car", "motorcycle", "bus", "truck"), min_length=1
    )

    @field_validator("classes")
    @classmethod
    def _unique_classes(cls, value: tuple[ClassName, ...]) -> tuple[ClassName, ...]:
        return tuple(dict.fromkeys(value))

    @property
    def class_ids(self) -> list[int]:
        return [COCO_CLASS_IDS[name] for name in self.classes]


class TrackerConfig(_Section):
    low_threshold: float = Field(0.1, ge=0.01, le=0.9)
    new_track_margin: float = Field(0.1, ge=0.0, le=0.5)
    match_threshold: float = Field(0.8, gt=0.0, le=1.0)
    second_match_threshold: float = Field(0.5, gt=0.0, le=1.0)
    unconfirmed_match_threshold: float = Field(0.7, gt=0.0, le=1.0)
    lost_buffer_s: float = Field(1.0, gt=0.0, le=30.0)
    size_smoothing: float = Field(0.5, gt=0.0, le=1.0, description="1.0 disables size smoothing")


class HeatmapConfig(_Section):
    grid_width: int = Field(160, ge=32, le=640)
    half_life_s: float = Field(20.0, gt=0.0)
    sigma: float = Field(3.0, gt=0.2, le=20.0, description="Gaussian radius in grid cells")
    static_weight: Unit = 0.25
    colormap: Colormap = "TURBO"
    opacity: Unit = 0.45


class AlertConfig(_Section):
    occupancy_threshold: int = Field(5, ge=0)
    dwell_threshold_s: float = Field(15.0, gt=0.0)
    cooldown_s: float = Field(10.0, ge=0.0)


class AnalyticsConfig(_Section):
    zones_file: str = "configs/zones_sample.yaml"
    state_file: str = "data/zones.yaml"
    line_margin: float = Field(0.008, ge=0.0, le=0.2, description="Hysteresis band / frame height")
    line_cooldown_s: float = Field(0.4, ge=0.0)
    zone_exit_grace_s: float = Field(0.4, ge=0.0)
    stale_track_s: float = Field(1.5, gt=0.0)
    trail_length: int = Field(30, ge=2, le=120)
    heatmap: HeatmapConfig = HeatmapConfig()
    alerts: AlertConfig = AlertConfig()


class OverlayConfig(_Section):
    boxes: bool = True
    ids: bool = True
    trails: bool = True
    heatmap: bool = True
    lines: bool = True
    zones: bool = True
    hud: bool = True


class StreamConfig(_Section):
    jpeg_quality: int = Field(80, ge=20, le=100)
    max_width: int = Field(1280, ge=160, le=3840)
    metrics_hz: float = Field(5.0, gt=0.0, le=30.0)


class StorageConfig(_Section):
    path: str = "data/analytics.db"
    batch_size: int = Field(100, ge=1)
    flush_interval_s: float = Field(0.5, gt=0.0)
    telemetry_interval_s: float = Field(5.0, gt=0.0)
    retention_days: float = Field(30.0, gt=0.0)


class ServerConfig(_Section):
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    allowed_origins: tuple[str, ...] = ()
    log_level: Literal["debug", "info", "warning", "error"] = "info"


class AppConfig(_Section):
    source: SourceConfig = SourceConfig()
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    analytics: AnalyticsConfig = AnalyticsConfig()
    overlays: OverlayConfig = OverlayConfig()
    stream: StreamConfig = StreamConfig()
    storage: StorageConfig = StorageConfig()
    server: ServerConfig = ServerConfig()

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> AppConfig:
        if self.tracker.low_threshold >= self.detector.confidence:
            raise ValueError(
                f"detector.confidence ({self.detector.confidence}) must be greater than "
                f"tracker.low_threshold ({self.tracker.low_threshold}) for two-stage association"
            )
        return self


# --------------------------------------------------------------------------- geometry definitions


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


class _Named(_Section):
    id: str = Field(default_factory=_new_id, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    name: str = Field(min_length=1, max_length=64)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("name must not be blank")
        return value


class LineConfig(_Named):
    """A directed tripwire. ``IN`` is a crossing towards the right-hand side of start -> end."""

    start: NormPoint
    end: NormPoint

    @model_validator(mode="after")
    def _not_degenerate(self) -> LineConfig:
        if abs(self.start[0] - self.end[0]) + abs(self.start[1] - self.end[1]) < 0.01:
            raise ValueError("line is too short: start and end are almost the same point")
        return self


class ZoneConfig(_Named):
    """A polygon ROI, with optional per-zone overrides of the global alert thresholds."""

    polygon: tuple[NormPoint, ...] = Field(min_length=3, max_length=64)
    max_occupancy: int | None = Field(None, ge=0)
    max_dwell_s: float | None = Field(None, gt=0.0)

    @model_validator(mode="after")
    def _valid_polygon(self) -> ZoneConfig:
        if polygon_area(self.polygon) < 1e-4:
            raise ValueError("zone polygon has almost no area")
        if not polygon_is_simple(self.polygon):
            raise ValueError("zone polygon edges must not cross each other")
        return self


class GeometryConfig(_Section):
    lines: tuple[LineConfig, ...] = ()
    zones: tuple[ZoneConfig, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> GeometryConfig:
        for items in (self.lines, self.zones):
            ids = [item.id for item in items]
            if len(ids) != len(set(ids)):
                raise ValueError("line and zone ids must be unique")
        return self


# --------------------------------------------------------------------------- runtime patch


class OverlayPatch(_Section):
    boxes: bool | None = None
    ids: bool | None = None
    trails: bool | None = None
    heatmap: bool | None = None
    lines: bool | None = None
    zones: bool | None = None
    hud: bool | None = None


class RuntimePatch(_Section):
    """The settings that may change while the pipeline is running."""

    confidence: float | None = None
    iou: float | None = None
    classes: tuple[ClassName, ...] | None = None
    heatmap_opacity: float | None = None
    heatmap_colormap: Colormap | None = None
    heatmap_half_life_s: float | None = None
    trail_length: int | None = None
    jpeg_quality: int | None = None
    stream_max_width: int | None = None
    alert_occupancy: int | None = None
    alert_dwell_s: float | None = None
    overlays: OverlayPatch | None = None


#: Patch field -> path inside AppConfig. The single source of truth for what is hot-updatable.
_HOT_FIELDS: dict[str, tuple[str, ...]] = {
    "confidence": ("detector", "confidence"),
    "iou": ("detector", "iou"),
    "classes": ("detector", "classes"),
    "heatmap_opacity": ("analytics", "heatmap", "opacity"),
    "heatmap_colormap": ("analytics", "heatmap", "colormap"),
    "heatmap_half_life_s": ("analytics", "heatmap", "half_life_s"),
    "trail_length": ("analytics", "trail_length"),
    "jpeg_quality": ("stream", "jpeg_quality"),
    "stream_max_width": ("stream", "max_width"),
    "alert_occupancy": ("analytics", "alerts", "occupancy_threshold"),
    "alert_dwell_s": ("analytics", "alerts", "dwell_threshold_s"),
    "overlays": ("overlays",),
}


def _get_path(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    for key in path:
        data = data[key]
    return data


def _set_path(data: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    for key in path[:-1]:
        data = data[key]
    if isinstance(data[path[-1]], dict) and isinstance(value, dict):
        data[path[-1]].update(value)
    else:
        data[path[-1]] = value


class ConfigStore:
    """Thread-safe holder of the live configuration."""

    def __init__(self, config: AppConfig | None = None, path: Path | None = None) -> None:
        self._config = config or AppConfig()
        self._path = path
        self._mtime = self._file_mtime()
        self._lock = threading.Lock()

    @classmethod
    def from_file(cls, path: str | Path) -> ConfigStore:
        path = Path(path)
        return cls(load_config(path), path)

    @property
    def current(self) -> AppConfig:
        return self._config

    def runtime(self) -> dict[str, Any]:
        """The hot-updatable settings, in the shape accepted by :meth:`patch`."""
        data = self._config.model_dump(mode="json")
        return {name: _get_path(data, path) for name, path in _HOT_FIELDS.items()}

    def patch(self, patch: RuntimePatch) -> AppConfig:
        """Validate and apply a partial update. Raises ``ValidationError`` and changes nothing if invalid."""
        updates = patch.model_dump(exclude_none=True)
        with self._lock:
            data = self._config.model_dump()
            for name, value in updates.items():
                _set_path(data, _HOT_FIELDS[name], value)
            self._config = AppConfig.model_validate(data)
            return self._config

    def reload_if_changed(self) -> bool:
        """Apply the hot-updatable fields from the YAML file if it was edited since the last check."""
        mtime = self._file_mtime()
        if self._path is None or mtime is None or mtime == self._mtime:
            return False
        self._mtime = mtime
        try:
            fresh = load_config(self._path)
        except (ValueError, OSError, yaml.YAMLError) as exc:
            logger.error("Ignoring invalid edit of %s: %s", self._path, exc)
            return False
        with self._lock:
            old, new = self._config.model_dump(), fresh.model_dump()
            merged = self._config.model_dump()
            for path in _HOT_FIELDS.values():
                _set_path(merged, path, _get_path(new, path))
            try:
                self._config = AppConfig.model_validate(merged)
            except ValidationError as exc:
                logger.error("Ignoring invalid edit of %s: %s", self._path, exc)
                return False
            if merged != new and old != new:
                logger.warning("%s: some changed settings only take effect after a restart", self._path)
        logger.info("Reloaded runtime settings from %s", self._path)
        return True

    def _file_mtime(self) -> int | None:
        try:
            return self._path.stat().st_mtime_ns if self._path else None
        except OSError:
            return None


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def load_config(path: str | Path) -> AppConfig:
    return AppConfig.model_validate(_read_yaml(Path(path)))


def load_geometry(config: AnalyticsConfig) -> GeometryConfig:
    """Load lines and zones: edits saved from the dashboard win over the shipped defaults."""
    for candidate in (Path(config.state_file), Path(config.zones_file)):
        if candidate.is_file():
            return GeometryConfig.model_validate(_read_yaml(candidate))
    logger.warning("No zones file found; starting without lines or zones")
    return GeometryConfig()


def save_geometry(geometry: GeometryConfig, path: str | Path) -> None:
    """Write atomically, so a crash cannot leave a truncated file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(geometry.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


_CREDENTIALS = re.compile(r"(?<=://)[^/@\s]+@")


def mask_credentials(text: str) -> str:
    """Hide ``user:password@`` in URLs before they reach logs, telemetry or API responses."""
    return _CREDENTIALS.sub("***@", text)
