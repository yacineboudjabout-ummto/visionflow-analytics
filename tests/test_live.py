"""The dashboard's binary streams, from the video file to the WebSocket."""

import time
from collections.abc import Callable

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from conftest import at, make_track
from test_api import wait_for
from visionflow.analytics.engine import AnalyticsEngine
from visionflow.config import AlertConfig, AnalyticsConfig, GeometryConfig, LineConfig, ZoneConfig
from visionflow.pipeline.live import live_header, pack, unpack
from visionflow.rendering.annotator import Annotator
from visionflow.types import FramePacket


def test_messages_survive_a_round_trip() -> None:
    header = {"t": 1.5, "name": "Café"}
    assert unpack(pack(header, b"\x00\xff")) == (header, b"\x00\xff")
    assert unpack(pack({}, b"")) == ({}, b"")


def test_the_header_describes_the_frame() -> None:
    config = AnalyticsConfig()
    geometry = GeometryConfig(
        lines=(LineConfig(id="l", name="L", start=(0.5, 1), end=(0.5, 0)),),
        zones=(
            ZoneConfig(id="z", name="Z", polygon=((0, 0), (1, 0), (1, 1), (0, 1)), max_occupancy=0),
            ZoneConfig(id="far", name="Far", polygon=((0, 0), (0.1, 0), (0.1, 0.1))),
        ),
    )
    engine = AnalyticsEngine(config, geometry)
    for i, x in enumerate((80, 100, 120)):
        track = make_track(4, x, 100)
        engine.update([track], at(i), 200, 200, config, epoch=3)
    frame = np.zeros((200, 200, 3), np.uint8)
    header = live_header(FramePacket(frame, 9, at(2), 30.0, 3), [track], engine, AlertConfig(), 1700.0)
    assert (header["t"], header["wall"], header["epoch"], header["size"]) == (2000.0, 1700.0, 3, [200, 200])
    assert header["lines"] == {"l": [1, 0]}
    assert header["zones"] == {"z": [1, True], "far": [0, False]}
    (item,) = header["tracks"]
    assert item["box"] == [0.55, 0.3, 0.65, 0.5]
    assert (item["id"], item["class"], item["conf"], item["age"]) == (4, "person", 0.9, 2.0)
    assert item["zones"] == {"z": 2.0}
    assert item["speed"] == 100.0


def test_the_revision_follows_geometry_edits() -> None:
    engine = AnalyticsEngine(AnalyticsConfig())
    before = engine.geometry_revision
    engine.add_line(LineConfig(id="l", name="L", start=(0.5, 1), end=(0.5, 0)))
    engine.remove_line("l")
    assert engine.geometry_revision == before + 2


def test_live_frames_match_their_header(client: TestClient) -> None:
    """The box in the header must lie on the red car in the very same JPEG, frame after frame."""
    checked = 0
    with client.websocket_connect("/ws/live") as ws:
        for _ in range(80):
            header, jpeg = unpack(ws.receive_bytes())
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            assert header["size"] == [image.shape[1], image.shape[0]]
            red = cv2.inRange(image, np.array([0, 0, 180]), np.array([90, 90, 255]))
            for track in header["tracks"]:
                x, _, w, _ = cv2.boundingRect(red)
                if w < 38:  # partly outside the frame
                    continue
                x1, _, x2, _ = (v * image.shape[1] for v in track["box"])
                assert (x1 + x2) / 2 == pytest.approx(x + w / 2, abs=5)
                checked += 1
    assert checked > 10


def test_the_live_picture_is_clean_even_with_an_annotated_viewer(client: TestClient) -> None:
    with client.websocket_connect("/ws/video") as video, client.websocket_connect("/ws/live") as live:
        for _ in range(5):
            video.receive_bytes()
            _, jpeg = unpack(live.receive_bytes())
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            corner = image[5:30, 5:100].astype(int)  # where /ws/video shows its status text
            assert np.abs(corner - 60).max() < 12


def test_the_annotator_only_runs_for_annotated_viewers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    original = Annotator.draw

    def counted(self: Annotator, *args: object, **kwargs: object) -> object:
        calls.append(1)
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Annotator, "draw", counted)
    with client.websocket_connect("/ws/live") as ws:
        for _ in range(10):
            ws.receive_bytes()
    assert not calls
    with client.websocket_connect("/ws/video") as ws:
        ws.receive_bytes()
    assert calls


def test_heatmap_stream_is_a_small_grid(client: TestClient) -> None:
    with client.websocket_connect("/ws/heatmap") as ws:
        header, body = unpack(ws.receive_bytes())
        later, _ = unpack(ws.receive_bytes())
    assert len(body) == header["rows"] * header["cols"] == 160 * 120
    assert max(body) > 200
    assert later["t"] - header["t"] >= 240


def test_strip_history_and_live_feed_join_without_a_seam(client: TestClient) -> None:
    info = wait_for(
        lambda: (
            (r := client.get("/api/lines/gate/strip")).status_code == 200
            and (b := r.json())["chunks"]
            and b["marks"]
            and b
        ),
        timeout=12,
    )
    chunk = client.get(f"/api/lines/gate/strip/{info['chunks'][-1]}", params={"rev": info["rev"]})
    assert chunk.headers["content-type"] == "image/jpeg"
    assert chunk.headers["cache-control"] == "no-store"
    assert {"id", "column", "direction", "track", "class", "row", "wall"} == info["marks"][0].keys()

    expected = info["live_from"]
    with client.websocket_connect(f"/ws/strip?line=gate&after={expected - 1}") as ws:
        for _ in range(4):
            header, body = unpack(ws.receive_bytes())
            assert header["first"] == expected
            assert len(body) == header["rows"] * header["count"] * 3
            expected += header["count"]


def test_strip_errors(client: TestClient) -> None:
    assert client.get("/api/lines/nope/strip").status_code == 404
    wait_for(lambda: client.get("/api/lines/gate/strip").status_code == 200)
    assert client.get("/api/lines/gate/strip/0", params={"rev": 999}).status_code == 404


def test_reset_starts_the_strip_afresh(client: TestClient) -> None:
    first = wait_for(lambda: (r := client.get("/api/lines/gate/strip")).status_code == 200 and r.json())
    client.post("/api/reset")
    second = wait_for(lambda: (r := client.get("/api/lines/gate/strip")).status_code == 200 and r.json())
    assert second["rev"] > first["rev"]


@pytest.mark.parametrize("path", ["/ws/live", "/ws/heatmap", "/ws/strip?line=gate"])
def test_other_websites_cannot_open_the_new_streams(client: TestClient, path: str) -> None:
    evil = {"origin": "https://evil.example"}
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(path, headers=evil):
        pass


def test_live_viewers_are_counted_and_released(client: TestClient) -> None:
    runner = client.app.state.runner  # type: ignore[attr-defined]
    with client.websocket_connect("/ws/live") as ws, client.websocket_connect("/ws/strip?line=gate"):
        ws.receive_bytes()
        assert runner.telemetry().viewers == 1
    wait_for(lambda: runner.live.subscriber_count == runner.strip_ticks.subscriber_count == 0)


def test_classes_are_defined_once(client: TestClient) -> None:
    classes = client.get("/api/classes").json()
    assert [c["name"] for c in classes][:2] == ["person", "car"]
    red, green, blue = (int(classes[0]["color"][i : i + 2], 16) for i in (1, 3, 5))
    from visionflow.rendering.annotator import CLASS_COLORS

    assert CLASS_COLORS["person"] == (blue, green, red)


def test_recording_continues_without_viewers(make_client: Callable[..., TestClient]) -> None:
    with make_client() as client:
        wait_for(lambda: client.get("/api/lines/gate/strip").status_code == 200)
        time.sleep(0.5)
        spans = client.get("/api/lines/gate/strip").json()["spans"]
        assert spans[-1][1] - spans[0][0] > 20
