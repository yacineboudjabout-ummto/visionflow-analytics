import csv
import io
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from conftest import REPO, BlobDetector
from visionflow.api import app as app_module
from visionflow.api.app import create_app
from visionflow.config import AppConfig, ConfigStore
from visionflow.detection.base import DetectorError

LINE = {"name": "New", "start": [0.1, 0.1], "end": [0.9, 0.1]}
ZONE = {"name": "Area", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}


def wait_for(check: Callable[[], object], timeout: float = 8.0) -> object:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.05)
    raise AssertionError("condition was not met in time")


def test_health(client: TestClient) -> None:
    wait_for(lambda: client.get("/api/health").json()["source_state"] == "running")
    health = client.get("/api/health").json()
    assert health["status"] == "running"
    assert (health["device"], health["backend"], health["error"]) == ("cpu", "pytorch", None)
    assert health["uptime_s"] > 0


def test_pipeline_counts_a_real_crossing_end_to_end(client: TestClient) -> None:
    """Video file -> capture -> detection -> tracking -> line, zone and alert -> SQLite -> REST."""
    counts = wait_for(lambda: (c := client.get("/api/lines").json()[0]["counts"])["in"] and c)
    assert counts["out"] == 0
    assert counts["by_class"]["car"]["in"] == counts["in"]
    wait_for(lambda: client.get("/api/events", params={"type": "dwell"}).json())
    events = client.get("/api/events").json()
    assert {"crossing", "dwell", "alert"} <= {e["type"] for e in events}
    assert events == sorted(events, key=lambda e: e["ts"], reverse=True)
    crossing = next(e for e in events if e["type"] == "crossing")
    assert (crossing["source_name"], crossing["direction"], crossing["class"]) == ("Gate", "IN", "car")


def test_looping_file_never_counts_the_jump_back(client: TestClient) -> None:
    wait_for(lambda: client.get("/api/lines").json()[0]["counts"]["in"] >= 2, timeout=12)
    assert client.get("/api/lines").json()[0]["counts"]["out"] == 0


def test_config_can_be_read_and_patched(client: TestClient) -> None:
    response = client.patch("/api/config", json={"confidence": 0.5, "overlays": {"hud": False}})
    assert response.status_code == 200
    runtime = client.get("/api/config").json()["runtime"]
    assert runtime["confidence"] == 0.5
    assert runtime["overlays"]["hud"] is False
    assert runtime["overlays"]["boxes"] is True


@pytest.mark.parametrize(
    "patch", [{"confidence": 2}, {"model": "x.pt"}, {"classes": ["cat"]}, {"classes": []}]
)
def test_bad_config_patch_is_refused_with_a_readable_message(client: TestClient, patch: dict) -> None:
    before = client.get("/api/config").json()["runtime"]
    response = client.patch("/api/config", json=patch)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert client.get("/api/config").json()["runtime"] == before


@pytest.mark.parametrize(("kind", "body"), [("lines", LINE), ("zones", ZONE)])
def test_geometry_crud(client: TestClient, app_config: AppConfig, kind: str, body: dict) -> None:
    created = client.post(f"/api/{kind}", json=body)
    assert created.status_code == 201
    item = created.json()
    assert item["id"] in {i["id"] for i in client.get(f"/api/{kind}").json()}
    assert item["id"] in Path(app_config.analytics.state_file).read_text()
    assert client.post(f"/api/{kind}", json={**body, "id": item["id"]}).status_code == 409
    assert client.delete(f"/api/{kind}/{item['id']}").status_code == 204
    assert client.delete(f"/api/{kind}/{item['id']}").status_code == 404
    assert item["id"] not in Path(app_config.analytics.state_file).read_text()


def test_invalid_geometry_is_refused(client: TestClient) -> None:
    assert client.post("/api/lines", json={**LINE, "end": LINE["start"]}).status_code == 422
    assert client.post("/api/zones", json={**ZONE, "polygon": [[0, 0], [2, 2], [0, 1]]}).status_code == 422


def test_video_socket_streams_jpeg_frames(client: TestClient) -> None:
    with client.websocket_connect("/ws/video") as ws:
        frames = [
            cv2.imdecode(np.frombuffer(ws.receive_bytes(), np.uint8), cv2.IMREAD_COLOR) for _ in range(3)
        ]
    assert all(f is not None and f.shape == (240, 320, 3) for f in frames)


def test_metrics_socket_reports_live_measurements(client: TestClient) -> None:
    with client.websocket_connect("/ws/metrics") as ws:
        sample = wait_for(lambda: (s := json.loads(ws.receive_text()))["fps"] > 5 and s)
    assert {"detect", "track", "analytics", "end_to_end"} <= sample["latency_ms"].keys()
    latency = sample["latency_ms"]["end_to_end"]
    assert 0 < latency["p50"] <= latency["p95"] <= latency["p99"]
    assert sample["ram_mb"] > 10
    assert sample["lines"][0]["name"] == "Gate"


def test_source_switch(client: TestClient, red_car_video: Path, tmp_path: Path) -> None:
    wait_for(lambda: client.get("/api/health").json()["source_state"] == "running")
    assert client.post("/api/source", json={"uri": "synthetic"}).status_code == 200
    with client.websocket_connect("/ws/video") as ws:
        image = wait_for(
            lambda: (
                (i := cv2.imdecode(np.frombuffer(ws.receive_bytes(), np.uint8), 1)).shape[1] == 1280
                and i.shape
            )
        )
    assert image == (720, 1280, 3)

    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    for uri in ("missing.mp4", str(broken), "/etc/passwd", "ftp://host/x.mp4"):
        response = client.post("/api/source", json={"uri": uri})
        assert response.status_code == 400, uri
    assert client.get("/api/health").json()["source"] == "synthetic"  # the working source was kept


def test_source_switch_stores_open_visits_and_starts_from_zero(client: TestClient) -> None:
    def visits() -> int:
        return len(client.get("/api/events", params={"type": "dwell"}).json())

    wait_for(lambda: client.get("/api/zones").json()[0]["stats"]["occupancy"] == 1)
    before = visits()
    assert client.post("/api/source", json={"uri": "synthetic"}).status_code == 200  # has no red cars
    assert visits() == before + 1
    time.sleep(0.5)
    assert client.get("/api/zones").json()[0]["stats"]["entries"] == 0
    assert client.get("/api/lines").json()[0]["counts"]["total"] == 0


def test_viewers_can_come_and_go(client: TestClient) -> None:
    for _ in range(40):
        with client.websocket_connect("/ws/video") as ws:
            assert ws.receive_bytes()[:2] == b"\xff\xd8"
    with client.websocket_connect("/ws/metrics") as ws:
        wait_for(lambda: json.loads(ws.receive_text())["viewers"] == 0)


def test_unreachable_stream_is_accepted_and_hides_its_password(client: TestClient) -> None:
    uri = "rtsp://admin:hunter2@127.0.0.1:9/live"
    assert client.post("/api/source", json={"uri": uri}).status_code == 200
    health = wait_for(lambda: (h := client.get("/api/health").json())["source_state"] == "reconnecting" and h)
    assert health["status"] == "degraded"
    assert health["reconnects"] >= 1
    everything = json.dumps(health) + client.get("/api/config").text + client.get("/api/export/json").text
    assert "hunter2" not in everything


def test_reset_clears_counters_but_keeps_history(client: TestClient) -> None:
    wait_for(lambda: client.get("/api/lines").json()[0]["counts"]["in"])
    client.post("/api/source", json={"uri": "synthetic"})  # no red cars there, so counts stay at zero
    assert client.post("/api/reset").json() == {"status": "reset"}
    assert client.get("/api/lines").json()[0]["counts"]["total"] == 0
    assert client.get("/api/events").json()


def test_exports(client: TestClient) -> None:
    client.post("/api/zones", json={**ZONE, "name": "=1+1", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    wait_for(
        lambda: any(
            e["source_name"] == "=1+1" for e in client.get("/api/events", params={"type": "dwell"}).json()
        )
    )
    response = client.get("/api/export/csv")
    assert "attachment" in response.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert {"crossing", "dwell"} <= {r["type"] for r in rows}
    assert "'=1+1" in {r["source_name"] for r in rows}  # not a formula any more

    report = client.get("/api/export/json").json()
    assert report["summary"]["lines"][0]["name"] == "Gate"
    assert report["crossings"][0]["direction"] == "IN"
    assert report["zone_dwells"]


def test_event_limit(client: TestClient) -> None:
    wait_for(lambda: len(client.get("/api/events").json()) >= 2)
    assert len(client.get("/api/events", params={"limit": 1}).json()) == 1
    assert client.get("/api/events", params={"limit": 0}).status_code == 422


def test_other_websites_cannot_watch_or_control(client: TestClient) -> None:
    evil = {"origin": "https://evil.example"}
    assert client.post("/api/reset", headers=evil).status_code == 403
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/video", headers=evil):
        pass
    assert client.post("/api/reset", headers={"origin": "http://testserver"}).status_code == 200


def test_dashboard_is_served_without_external_assets(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "VisionFlow" in page.text
    for path in ("/static/app.js", "/static/styles.css"):
        asset = client.get(path)
        assert asset.status_code == 200
        assert "https://" not in asset.text


STATIC = Path(app_module.__file__).parent / "static"
ASSETS = sorted(p.relative_to(STATIC).as_posix() for p in STATIC.rglob("*") if p.is_file())
EXTERNAL = re.compile(
    r"""(?:src|href)=["'](?:https?:)?//|url\(["']?(?:https?:)?//|["'`](?:https?|wss?)://[^$]"""
)


@pytest.mark.parametrize("name", ASSETS)
def test_every_asset_is_served_and_stays_local(client: TestClient, name: str) -> None:
    asset = client.get(f"/static/{name}")
    assert asset.status_code == 200
    if name.endswith((".js", ".css", ".html")):
        # An XML namespace looks like an address, but nothing is fetched from it.
        assert not EXTERNAL.search(asset.text.replace("xmlns='http://www.w3.org/2000/svg'", ""))
        base = (STATIC / name).parent
        linked = re.findall(r"""(?:from |import\()['"]([^'"]+)['"]|url\("([^"]+)"\)""", asset.text)
        for target in (a or b for a, b in linked):
            assert (base / target).is_file(), f"{name} refers to {target}"
    if name.endswith(".js"):
        assert "javascript" in asset.headers["content-type"]  # browsers refuse modules otherwise


def test_every_asset_is_packaged() -> None:
    """The Docker image installs the package, so a missing pattern would ship a broken page."""
    patterns = re.search(r'"visionflow.api" = (\[.*\])', (REPO / "pyproject.toml").read_text())
    assert patterns
    packaged = {
        p for pattern in json.loads(patterns[1]) for p in (STATIC.parent).glob(pattern) if p.is_file()
    }
    assert packaged == {STATIC / name for name in ASSETS}
    assert any(name.startswith("fonts/") for name in ASSETS)
    assert any(name.startswith("js/") for name in ASSETS)


def test_model_failure_is_reported_instead_of_crashing(make_client: Callable[..., TestClient]) -> None:
    def broken(_: object) -> None:
        raise DetectorError("weights are missing")

    with make_client(broken) as client:
        health = wait_for(lambda: (h := client.get("/api/health").json())["status"] == "error" and h)
        assert health["error"] == "weights are missing"


def test_a_bad_frame_does_not_stop_the_pipeline(make_client: Callable[..., TestClient]) -> None:
    class Flaky(BlobDetector):
        calls = 0

        def detect(self, *args: object) -> list:
            Flaky.calls += 1
            if Flaky.calls % 5 == 0:
                raise RuntimeError("transient failure")
            return super().detect(*args)  # type: ignore[arg-type]

    with make_client(Flaky) as client:
        wait_for(lambda: Flaky.calls > 20)
        assert client.get("/api/health").json()["status"] == "running"


def test_missing_webcam_does_not_replace_the_current_one(app_config: AppConfig) -> None:
    source = app_config.source.model_copy(update={"uri": "98"})
    store = ConfigStore(app_config.model_copy(update={"source": source}))
    with TestClient(create_app(store, BlobDetector)) as client:
        wait_for(lambda: client.get("/api/health").json()["source_state"] == "reconnecting")
        assert client.post("/api/source", json={"uri": "99"}).status_code == 400
        assert client.get("/api/health").json()["source"] == "98"
        # The camera already in use cannot be probed, so asking for it again just restarts it.
        assert client.post("/api/source", json={"uri": "/dev/video98"}).status_code == 200
