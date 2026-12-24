# VisionFlow Analytics

Real-time video analytics that runs on an ordinary CPU or an NVIDIA GPU: YOLO detection, ByteTrack tracking,
directional line counting, zone occupancy and dwell time, motion heatmaps, alerts, and a live dashboard.

![Annotated demo of the synthetic street](docs/assets/demo.gif)

The clip shows the built-in synthetic street. It is drawn in code, but the detections are real: YOLO sees only the
pixels, exactly as it would with a camera.

## Quickstart (Ubuntu 22.04 or newer)

```bash
make install   # checks system packages, creates .venv, picks the CPU or CUDA build of PyTorch
make run       # then open http://localhost:8000
```

It starts on the synthetic street, so no camera or video is needed. The YOLO11n weights (5 MB) are downloaded on the
first run. Other sources can be selected in the dashboard or on the command line:

```bash
make sample                                              # fetch a real pedestrian clip
make run ARGS="--source samples/pedestrians.avi"
make run ARGS="--source 0"                               # webcam /dev/video0
make run ARGS="--source rtsp://user:pass@192.168.1.20/stream --port 8080"
```

With Docker (CPU, ONNX Runtime, no PyTorch in the final image): `make docker`, or `docker compose up --build` if you
have the Compose plugin.

## How it works

```mermaid
flowchart LR
    S[File · webcam · RTSP · synthetic] --> C
    subgraph T1[Capture thread]
        C[Read, pace, reconnect]
    end
    C -->|"drop-oldest queue (2)"| D
    subgraph T2[Inference thread]
        D[YOLO<br/>PyTorch or ONNX] --> B[ByteTrack]
    end
    B -->|"blocking queue (2)"| A
    subgraph T3[Analytics thread]
        A[Lines · zones · heatmap · alerts] --> R[Overlay + JPEG]
    end
    A --> Q[(SQLite<br/>writer thread)]
    R --> F[Broadcaster<br/>one-slot mailbox per viewer]
    subgraph L[asyncio event loop]
        F --> V[WS /ws/video]
        M[WS /ws/metrics · REST]
    end
    V --> UI[Dashboard]
    M --> UI
```

- **Frames are dropped in one place only**, before inference. Once a frame has been tracked it always reaches the
  counters, so load never loses a crossing further down.
- **Slow viewers cannot slow the pipeline.** Each has a single slot that newer frames overwrite. With no viewer
  connected, rendering and JPEG encoding are skipped.
- **Time, not frame count, drives everything**: Kalman prediction, lost-track expiry, dwell, heatmap decay and speed all
  use capture timestamps, so results hold when the frame rate drops.
- **Counting resists jitter.** A crossing needs a real intersection with the drawn segment and must clear a small band
  around it. Standing on the line counts at most once.

## Benchmarks

`make bench` measures your machine, then rewrites this section and [docs/benchmarks.json](docs/benchmarks.json).

<!-- benchmarks:start -->
Measured on 2026-12-24: AMD Ryzen 5 5625U with Radeon Graphics (6 cores), no GPU, `yolo11n` at imgsz 640, source `synthetic`. Other programs used at most 10 % of the CPU meanwhile.

| Backend | Device | Throughput | Detect p50 | All stages p50 / p95 / p99 | Live FPS (source) | Live latency p50 / p95 / p99 | CPU (live) | RAM peak |
|---|---|---|---|---|---|---|---|---|
| pytorch | cpu | **23.4 FPS** | 27.0 ms | 39.8 / 43.8 / 45.3 ms | 24.5 (30) | 108 / 128 / 208 ms | 66 % | 566 MB |
| onnx | cpu | **30.4 FPS** | 20.3 ms | 32.2 / 39.4 / 43.8 ms | 29.9 (30) | 33 / 58 / 114 ms | 68 % | 308 MB |

| Stage (p50 ms) | pytorch | onnx |
|---|---|---|
| detect | 27.03 | 20.31 |
| track | 1.12 | 1.17 |
| analytics | 0.28 | 0.30 |
| render | 8.80 | 6.94 |
| encode | 2.38 | 3.45 |
<!-- benchmarks:end -->

*Throughput* pushes every frame through all stages one after another. *Live* runs the threaded pipeline with one viewer
against a real-time source; its latency covers capture to encoded JPEG, including time spent queued. Runs disturbed by
other programs are discarded and repeated.

## Dashboard

Served by FastAPI from three static files, with no build step and no external requests. Click **Draw line** or
**Draw zone** and draw directly on the video. The arrow marks a line's IN side, which **Flip IN side** reverses. Edits
are saved to `data/zones.yaml`; delete that file to return to [configs/zones_sample.yaml](configs/zones_sample.yaml).

## API

Interactive documentation is at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Status, backend, device, source state, uptime |
| `GET` / `PATCH /api/config` | Read the configuration; change runtime settings without a restart |
| `GET` / `POST /api/lines`, `DELETE /api/lines/{id}` | Counting lines, with live counts |
| `GET` / `POST /api/zones`, `DELETE /api/zones/{id}` | Polygon zones, with occupancy and dwell statistics |
| `POST /api/source` | Switch source: `{"uri": "synthetic"}`, a file path, a webcam index or a stream URL |
| `POST /api/reset` | Clear counters, dwell timers, heatmap and trails; stored history is kept |
| `GET /api/events?limit=100&type=alert` | Recent events from SQLite (`crossing`, `dwell`, `alert`) |
| `GET /api/export/csv`, `GET /api/export/json` | Download all events, or a full report |
| `WS /ws/video` | Binary JPEG frames |
| `WS /ws/metrics` | JSON telemetry, 5 times per second |

```bash
curl -X PATCH localhost:8000/api/config -H 'Content-Type: application/json' \
  -d '{"confidence": 0.5, "classes": ["person"], "overlays": {"heatmap": false}}'

curl -X POST localhost:8000/api/zones -H 'Content-Type: application/json' \
  -d '{"name": "Entrance", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]], "max_dwell_s": 20}'
```

## Configuration

[configs/default.yaml](configs/default.yaml) documents every setting. Those marked `[hot]` also apply when you edit the
file while the server is running.

- **Faster on CPU:** run `make onnx`, then `make run ARGS="--backend onnx"`, or lower `detector.imgsz` to 480.
- **More accurate:** set `detector.model` to `models/yolo11s.pt` or `yolo11m.pt` (or `yolov8n/s/m.pt`).
- **Machine shared with other heavy programs:** start with `OMP_WAIT_POLICY=PASSIVE`. PyTorch's threads otherwise
  busy-wait for each other, which collapses under contention. On an idle machine the default is faster.
- **Lowest latency:** set `source.buffer_size: 1`.
- **NVIDIA GPU:** picked automatically, with FP16. The `gpu` extra adds utilisation and VRAM figures.

## Development

```bash
make test    # no camera, network, PyTorch or weights required
make lint    # Ruff and mypy
make gif     # re-render the demo above
```

## Good to know

- **There is no login.** The server listens on `127.0.0.1` and refuses requests from other websites, but anyone who can
  reach the port can watch the video and open files the server can read. Put it behind an authenticating reverse proxy
  before exposing it.
- **Speed is in pixels per second**, not km/h: that would need camera calibration.
- **Identities can change after long, full occlusions**, because ByteTrack uses motion and overlap, not appearance. Line
  counts are affected far less than unique-object totals.
- **Licensing:** Ultralytics YOLO and its weights are AGPL-3.0, which has consequences if you distribute this or offer it
  as a service. Ultralytics also sells commercial licences.
