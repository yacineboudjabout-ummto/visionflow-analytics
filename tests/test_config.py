import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from conftest import REPO
from visionflow.config import (
    AnalyticsConfig,
    AppConfig,
    ConfigStore,
    GeometryConfig,
    LineConfig,
    RuntimePatch,
    ZoneConfig,
    load_config,
    load_geometry,
    mask_credentials,
    save_geometry,
)


def test_shipped_files_are_valid_and_match_the_built_in_defaults() -> None:
    assert load_config(REPO / "configs/default.yaml") == AppConfig()
    config = AnalyticsConfig(zones_file=str(REPO / "configs/zones_sample.yaml"), state_file="missing.yaml")
    geometry = load_geometry(config)
    assert geometry.lines
    assert geometry.zones


@pytest.mark.parametrize(
    "data",
    [
        {"detector": {"confidnce": 0.5}},
        {"detector": {"confidence": 1.5}},
        {"detector": {"classes": []}},
        {"detector": {"classes": ["dragon"]}},
        {"detector": {"imgsz": 641}},
        {"detector": {"confidence": 0.1}, "tracker": {"low_threshold": 0.2}},
        {"source": {"buffer_size": 50}},
    ],
)
def test_invalid_settings_are_rejected(data: dict) -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_webcam_index_may_be_written_as_a_number() -> None:
    assert AppConfig.model_validate({"source": {"uri": 0}}).source.uri == "0"


def test_patch_updates_nested_values_and_nothing_else() -> None:
    store = ConfigStore()
    before = store.current
    store.patch(
        RuntimePatch.model_validate(
            {"confidence": 0.5, "heatmap_opacity": 0.2, "classes": ["car"], "overlays": {"hud": False}}
        )
    )
    after = store.current
    assert (after.detector.confidence, after.analytics.heatmap.opacity) == (0.5, 0.2)
    assert after.detector.class_ids == [2]
    assert after.overlays.model_dump() == {**before.overlays.model_dump(), "hud": False}
    assert (after.detector.iou, after.server) == (before.detector.iou, before.server)
    assert before.detector.confidence == 0.35  # snapshots held by other threads never change


def test_invalid_patch_changes_nothing() -> None:
    store = ConfigStore()
    before = store.current
    for bad in ({"confidence": 0.5, "jpeg_quality": 500}, {"confidence": 0.05}):
        with pytest.raises(ValidationError):
            store.patch(RuntimePatch.model_validate(bad))
    assert store.current is before
    with pytest.raises(ValidationError):
        RuntimePatch.model_validate({"model": "other.pt"})


def test_runtime_view_round_trips_through_patch() -> None:
    store = ConfigStore()
    before = store.current
    store.patch(RuntimePatch.model_validate(store.runtime()))
    assert store.current == before


def test_editing_the_file_applies_hot_settings_only(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("detector: {confidence: 0.4}\n")
    store = ConfigStore.from_file(path)
    assert not store.reload_if_changed()

    path.write_text(
        "detector: {confidence: 0.6, model: other.pt}\nanalytics: {heatmap: {colormap: INFERNO}}\n"
    )
    os.utime(path, ns=(1, 1))
    assert store.reload_if_changed()
    assert store.current.detector.confidence == 0.6
    assert store.current.analytics.heatmap.colormap == "INFERNO"
    assert store.current.detector.model == AppConfig().detector.model

    path.write_text("detector: {confidence: oops\n")
    os.utime(path, ns=(2, 2))
    assert not store.reload_if_changed()
    assert store.current.detector.confidence == 0.6


def test_geometry_validation() -> None:
    with pytest.raises(ValidationError, match="too short"):
        LineConfig(name="x", start=(0.5, 0.5), end=(0.5, 0.5))
    with pytest.raises(ValidationError):
        LineConfig(name="x", start=(0.5, 0.5), end=(1.5, 0.5))
    with pytest.raises(ValidationError, match="cross each other"):
        ZoneConfig(name="bow tie", polygon=((0, 0), (1, 1), (1, 0), (0, 0.8)))
    with pytest.raises(ValidationError, match="no area"):
        ZoneConfig(name="flat", polygon=((0, 0), (0.5, 0.5), (1, 1)))
    with pytest.raises(ValidationError, match="blank"):
        ZoneConfig(name="   ", polygon=((0, 0), (1, 0), (1, 1)))
    line = LineConfig(id="a", name="x", start=(0, 0), end=(1, 1))
    with pytest.raises(ValidationError, match="unique"):
        GeometryConfig(lines=(line, line))


def test_saved_geometry_takes_precedence_over_the_defaults(tmp_path: Path) -> None:
    default, state = tmp_path / "default.yaml", tmp_path / "nested" / "state.yaml"
    config = AnalyticsConfig(zones_file=str(default), state_file=str(state))
    line = LineConfig(id="a", name="A", start=(0, 0), end=(1, 1))
    save_geometry(GeometryConfig(lines=(line,)), default)
    assert load_geometry(config).lines == (line,)
    save_geometry(GeometryConfig(), state)
    assert load_geometry(config).lines == ()


def test_mask_credentials() -> None:
    assert mask_credentials("rtsp://admin:s3cret@10.0.0.2:554/a") == "rtsp://***@10.0.0.2:554/a"
    assert mask_credentials("videos/me@home.mp4") == "videos/me@home.mp4"
