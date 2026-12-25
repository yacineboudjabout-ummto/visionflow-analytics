"""FastAPI control plane, WebSocket streams and dashboard hosting."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from visionflow import __version__
from visionflow.config import (
    ConfigStore,
    LineConfig,
    RuntimePatch,
    ZoneConfig,
    mask_credentials,
    save_geometry,
)
from visionflow.detection.base import create_detector
from visionflow.ingestion.capture import SourceError
from visionflow.palette import CLASS_STYLES
from visionflow.pipeline.broadcast import Broadcaster
from visionflow.pipeline.live import pack
from visionflow.pipeline.runner import DetectorFactory, PipelineRunner

logger = logging.getLogger(__name__)

_STATIC = Path(__file__).parent / "static"
_CONFIG_POLL_S = 1.0
_STRIP_INTERVAL_S = 0.08
T = TypeVar("T", str, bytes)


class SourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uri: Annotated[str, Field(min_length=1, max_length=2048)]
    loop: bool | None = None


def _origin_allowed(origin: str | None, host: str | None, allowed: tuple[str, ...]) -> bool:
    """Browsers let any website open a WebSocket to localhost; only our own pages may watch the camera."""
    if origin is None:  # not a browser
        return True
    return urlsplit(origin).netloc == host or origin.rstrip("/") in allowed


async def _telemetry_loop(runner: PipelineRunner, channel: Broadcaster[str]) -> None:
    next_poll = 0.0
    while True:
        started = time.monotonic()
        try:
            if started >= next_poll:
                next_poll = started + _CONFIG_POLL_S
                await asyncio.to_thread(runner.store.reload_if_changed)
            if channel.subscriber_count:
                sample = await asyncio.to_thread(runner.telemetry)
                channel.publish(json.dumps(sample.to_dict(), separators=(",", ":")))
        except Exception:
            logger.exception("Telemetry update failed")
        interval = 1.0 / runner.store.current.stream.metrics_hz
        await asyncio.sleep(max(interval - (time.monotonic() - started), 0.01))


def create_app(store: ConfigStore, detector_factory: DetectorFactory = create_detector) -> FastAPI:
    telemetry: Broadcaster[str] = Broadcaster()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runner = await asyncio.to_thread(PipelineRunner, store, detector_factory)
        app.state.runner = runner
        loop = asyncio.get_running_loop()
        for channel in (runner.frames, runner.live, runner.heatmaps):
            channel.bind(loop)
        runner.strip_ticks.bind(loop)
        telemetry.bind(loop)
        runner.start()
        task = asyncio.create_task(_telemetry_loop(runner, telemetry))
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(runner.stop)

    app = FastAPI(title="VisionFlow Analytics", version=__version__, lifespan=lifespan)

    def pipeline() -> PipelineRunner:
        runner: PipelineRunner = app.state.runner
        return runner

    @app.middleware("http")
    async def _guard_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in ("GET", "HEAD", "OPTIONS") and not _origin_allowed(
            request.headers.get("origin"), request.headers.get("host"), store.current.server.allowed_origins
        ):
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"  # revalidate, so upgrades show immediately
        return response

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": _describe(exc.errors())}, status_code=422)

    # -- status and configuration ----------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {**pipeline().health(), "version": __version__}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        config = store.current.model_dump(mode="json")
        config["source"]["uri"] = pipeline().source_uri
        return {"runtime": store.runtime(), "config": config}

    @app.patch("/api/config")
    def patch_config(patch: RuntimePatch) -> dict[str, Any]:
        try:
            store.patch(patch)
        except ValidationError as exc:
            raise HTTPException(422, _describe(exc.errors())) from exc
        return {"runtime": store.runtime()}

    @app.get("/api/classes")
    def classes() -> list[dict[str, str]]:
        """The object classes, in display order, with their names and colours."""
        return [asdict(style) for style in CLASS_STYLES]

    # -- geometry --------------------------------------------------------------------------

    def persist(runner: PipelineRunner) -> None:
        with runner.engine.lock:  # serialises concurrent edits
            save_geometry(runner.engine.geometry, store.current.analytics.state_file)

    @app.get("/api/lines")
    def list_lines() -> list[dict[str, Any]]:
        engine = pipeline().engine
        with engine.lock:
            counts = {s.line_id: s.to_dict() for s in engine.snapshot().lines}
            return [
                {**line.model_dump(mode="json"), "counts": counts[line.id]} for line in engine.geometry.lines
            ]

    @app.post("/api/lines", status_code=201)
    def add_line(line: LineConfig) -> LineConfig:
        runner = pipeline()
        try:
            runner.engine.add_line(line)
        except ValidationError as exc:
            raise HTTPException(409, f"a line with id '{line.id}' already exists") from exc
        persist(runner)
        return line

    @app.delete("/api/lines/{line_id}", status_code=204)
    def delete_line(line_id: str) -> None:
        runner = pipeline()
        try:
            runner.engine.remove_line(line_id)
        except KeyError as exc:
            raise HTTPException(404, f"no line with id '{line_id}'") from exc
        persist(runner)

    @app.get("/api/lines/{line_id}/strip")
    def line_strip(line_id: str) -> dict[str, Any]:
        """The passage strip recorded so far: which chunks exist, and the crossings marked on it."""
        runner = pipeline()
        history = runner.strips.history(line_id)
        if history is None:
            if all(line.id != line_id for line in runner.engine.geometry.lines):
                raise HTTPException(404, f"no line with id '{line_id}'")
            raise HTTPException(409, "this line has no passage strip yet: no frame has been processed")
        return history

    @app.get("/api/lines/{line_id}/strip/{chunk}", response_class=Response)
    def line_strip_chunk(line_id: str, chunk: int, rev: int) -> Response:
        data = pipeline().strips.chunk(line_id, rev, chunk)
        if data is None:
            raise HTTPException(404, "this part of the strip is no longer kept")
        # The strip lives in memory only, so it must not end up in the browser's disk cache either.
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/zones")
    def list_zones() -> list[dict[str, Any]]:
        engine = pipeline().engine
        with engine.lock:
            stats = {s.zone_id: s.to_dict() for s in engine.snapshot().zones}
            return [
                {**zone.model_dump(mode="json"), "stats": stats[zone.id]} for zone in engine.geometry.zones
            ]

    @app.post("/api/zones", status_code=201)
    def add_zone(zone: ZoneConfig) -> ZoneConfig:
        runner = pipeline()
        try:
            runner.engine.add_zone(zone)
        except ValidationError as exc:
            raise HTTPException(409, f"a zone with id '{zone.id}' already exists") from exc
        persist(runner)
        return zone

    @app.delete("/api/zones/{zone_id}", status_code=204)
    def delete_zone(zone_id: str) -> None:
        runner = pipeline()
        try:
            runner.engine.remove_zone(zone_id)
        except KeyError as exc:
            raise HTTPException(404, f"no zone with id '{zone_id}'") from exc
        persist(runner)

    # -- control ---------------------------------------------------------------------------

    @app.post("/api/source")
    def set_source(body: SourceRequest) -> dict[str, Any]:
        runner = pipeline()
        try:
            runner.switch_source(body.uri.strip(), body.loop)
        except SourceError as exc:
            raise HTTPException(400, mask_credentials(str(exc))) from exc
        return runner.health()

    @app.post("/api/reset")
    def reset() -> dict[str, str]:
        pipeline().reset()
        return {"status": "reset"}

    # -- history ---------------------------------------------------------------------------

    @app.get("/api/events")
    def events(
        limit: Annotated[int, Query(ge=1, le=5000)] = 100,
        type: Literal["crossing", "dwell", "alert"] | None = None,
    ) -> list[dict[str, Any]]:
        database = pipeline().database
        database.flush()
        return database.events(limit, type)

    def download(content: Any, media_type: str, extension: str) -> StreamingResponse:
        name = f"visionflow-{time.strftime('%Y%m%d-%H%M%S')}.{extension}"
        return StreamingResponse(
            content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{name}"'}
        )

    @app.get("/api/export/csv")
    def export_csv() -> StreamingResponse:
        database = pipeline().database
        database.flush()
        return download(database.export_csv(), "text/csv; charset=utf-8", "csv")

    @app.get("/api/export/json")
    def export_json() -> StreamingResponse:
        runner = pipeline()
        runner.database.flush()
        sample = runner.telemetry()
        summary = {
            "source": sample.source,
            "lines": sample.lines,
            "zones": sample.zones,
            "unique_by_class": sample.unique_by_class,
        }
        return download(runner.database.export_json(summary), "application/json", "json")

    # -- streams ---------------------------------------------------------------------------

    async def serve(ws: WebSocket, pump: Callable[[], Awaitable[None]]) -> None:
        """Accept one of our own pages and run ``pump`` until either side goes away."""
        if not _origin_allowed(
            ws.headers.get("origin"), ws.headers.get("host"), store.current.server.allowed_origins
        ):
            await ws.close(code=1008)
            return
        await ws.accept()

        async def watch() -> None:
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass

        # Whichever side finishes first, a failed send or a disconnect, ends the other one too.
        async with anyio.create_task_group() as group:

            async def until_done(job: Callable[[], Awaitable[None]]) -> None:
                try:
                    await job()
                except (WebSocketDisconnect, RuntimeError) as exc:  # RuntimeError: send after close
                    logger.debug("WebSocket closed: %r", exc)
                finally:
                    group.cancel_scope.cancel()

            group.start_soon(until_done, pump)
            group.start_soon(until_done, watch)

    async def stream(ws: WebSocket, channel: Broadcaster[T], send: Callable[[T], Awaitable[None]]) -> None:
        async def pump() -> None:
            with channel.subscribe() as subscription:
                while True:
                    # send() waits while the client's socket buffer is full; newer frames then replace
                    # the one in the mailbox instead of queueing behind it.
                    await send(await subscription.get())

        await serve(ws, pump)

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket) -> None:
        await stream(ws, pipeline().live, ws.send_bytes)

    @app.websocket("/ws/heatmap")
    async def ws_heatmap(ws: WebSocket) -> None:
        await stream(ws, pipeline().heatmaps, ws.send_bytes)

    @app.websocket("/ws/strip")
    async def ws_strip(ws: WebSocket, line: str, after: int = -1) -> None:
        runner = pipeline()

        async def pump() -> None:
            # Columns must not be lost the way whole frames may be. The mailbox only says that there is
            # something new; what to send is worked out from the last column this viewer received.
            last = after
            with runner.strip_ticks.subscribe() as ticks:
                while True:
                    await ticks.get()
                    tail = runner.strips.tail(line, last)
                    if tail is None:
                        continue
                    await ws.send_bytes(pack(tail.info, tail.pixels[:, :, ::-1].tobytes()))
                    last = tail.first + tail.info["count"] - 1
                    await asyncio.sleep(_STRIP_INTERVAL_S)

        await serve(ws, pump)

    @app.websocket("/ws/video")
    async def ws_video(ws: WebSocket) -> None:
        await stream(ws, pipeline().frames, ws.send_bytes)

    @app.websocket("/ws/metrics")
    async def ws_metrics(ws: WebSocket) -> None:
        await stream(ws, telemetry, ws.send_text)

    # -- dashboard -------------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=_STATIC), name="static")
    return app


def _describe(errors: Any) -> str:
    """Flatten Pydantic errors into one readable sentence for the UI."""
    parts = []
    for error in errors:
        location = ".".join(str(p) for p in error.get("loc", ()) if p != "body")
        message = str(error.get("msg", "invalid")).removeprefix("Value error, ")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts)
