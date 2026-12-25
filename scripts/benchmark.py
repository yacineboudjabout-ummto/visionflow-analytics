"""Measure the pipeline on this machine and write docs/benchmarks.json plus a Markdown table.

Two modes per backend, each in a fresh process so memory and thread pools do not leak between them:

* throughput: every frame goes through all stages one after another, as fast as possible;
* live: the real threaded pipeline follows a 30 FPS source, giving capture-to-JPEG latency and drops.

Both follow the dashboard's path: a clean JPEG plus its data. The annotated /ws/video stream is not included.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from visionflow.config import AppConfig, ConfigStore, load_config, load_geometry
from visionflow.detection.base import create_detector, resolve_cpu_threads
from visionflow.ingestion.capture import downscale, open_source
from visionflow.pipeline.metrics import SystemMonitor, summarize
from visionflow.pipeline.offline import OfflineProcessor
from visionflow.pipeline.runner import PipelineRunner
from visionflow.types import NS_PER_S

START, END = "<!-- benchmarks:start -->", "<!-- benchmarks:end -->"
MAX_OTHER_CPU = 12.0  # percent of the whole machine; above this a measurement is not trustworthy
STAGES = ("detect", "track", "analytics", "strip", "encode")


class ResourceSampler:
    """Samples CPU, RAM and GPU usage on a thread for the duration of a ``with`` block."""

    def __init__(self, gpu: bool) -> None:
        self._monitor = SystemMonitor(min_interval_s=0.0)
        if gpu:
            self._monitor.enable_gpu()
        self._stop = threading.Event()
        self._samples: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            self._samples.append(self._monitor.sample())

    def __enter__(self) -> ResourceSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "cpu_percent_mean": round(float(np.mean([s["cpu_percent"] for s in self._samples])), 1),
            "other_cpu_percent_mean": round(
                float(np.mean([max(s["system_cpu_percent"] - s["cpu_percent"], 0) for s in self._samples])), 1
            ),
            "ram_mb_peak": max(s["ram_mb"] for s in self._samples),
        }
        gpu = [s["gpu"] for s in self._samples if s["gpu"]]
        if gpu:
            result["vram_mb_peak"] = max(s["vram_mb"] for s in gpu)
            if "util_percent" in gpu[0]:
                result["gpu_percent_mean"] = round(float(np.mean([s["util_percent"] for s in gpu])), 1)
        return result


def run_throughput(config: AppConfig, frames: int) -> dict[str, Any]:
    detector = create_detector(config.detector)
    source = open_source(config.source)
    fps = source.fps or 30.0
    processor = OfflineProcessor(config, load_geometry(config.analytics), detector)
    warmup = 20
    samples: dict[str, list[float]] = {stage: [] for stage in (*STAGES, "total")}
    objects = 0
    with ResourceSampler(detector.device == "cuda") as resources:
        for i in range(warmup + frames):
            frame = source.read()
            if frame is None:  # a short clip: start over
                source.close()
                source = open_source(config.source)
                frame = source.read()
                assert frame is not None
            frame = downscale(frame, config.source.max_width).copy()
            result = processor.process(frame, int(i / fps * NS_PER_S))
            if i < warmup:
                continue
            for stage, ms in result.stage_ms.items():
                samples[stage].append(ms)
            samples["total"].append(sum(result.stage_ms.values()))
            objects += processor.engine.snapshot().active_tracks
    source.close()
    height, width = frame.shape[:2]
    return {
        "device": detector.device,
        "resolution": f"{width}x{height}",
        "frames": frames,
        "fps": round(1000 * frames / sum(samples["total"]), 1),
        "mean_objects_per_frame": round(objects / frames, 1),
        "latency_ms": {k: vars_of(summarize(v)) for k, v in samples.items()},
        **resources.summary(),
    }


def run_live(config: AppConfig, seconds: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        config = config.model_copy(
            update={"storage": config.storage.model_copy(update={"path": f"{tmp}/benchmark.db"})}
        )
        runner = PipelineRunner(ConfigStore(config))
        with runner.live.subscribe(), runner.strip_ticks.subscribe():  # one dashboard viewer
            runner.start()
            deadline = time.monotonic() + 120
            while runner.metrics.frames_processed < 30:
                if runner.status == "error" or time.monotonic() > deadline:
                    raise RuntimeError(runner.error or "the pipeline did not start")
                time.sleep(0.05)
            time.sleep(2)
            runner.metrics.clear()
            first, dropped = runner.metrics.frames_processed, runner.telemetry().frames_dropped
            started = time.monotonic()
            with ResourceSampler(runner.device == "cuda") as resources:
                time.sleep(seconds)
            elapsed = time.monotonic() - started
            sample = runner.telemetry()
        runner.stop()
    return {
        "source_fps": sample.source_fps,
        "fps": round((sample.frames_processed - first) / elapsed, 1),
        "frames_dropped": sample.frames_dropped - dropped,
        "seconds": round(elapsed, 1),
        "end_to_end_ms": vars_of(sample.latency_ms["end_to_end"]),
        **resources.summary(),
    }


def vars_of(latency: Any) -> dict[str, float]:
    return {name: getattr(latency, name) for name in ("p50", "p95", "p99", "mean")}


def host_info() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    info: dict[str, Any] = {
        "cpu": cpu,
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(terse=True),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "inference_threads": resolve_cpu_threads(0),
        "gpu": None,
    }
    for module in ("torch", "ultralytics", "onnxruntime"):
        try:
            info[module] = __import__(module).__version__
        except ImportError:
            info[module] = None
    if info["torch"]:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    return info


def markdown(report: dict[str, Any]) -> str:
    host = report["host"]
    device = host["gpu"] or "no GPU"
    other = max(r["other_cpu_percent_mean"] for modes in report["runs"].values() for r in modes.values())
    lines = [
        f"Measured on {report['generated_at'][:10]}: {host['cpu']} "
        f"({host['physical_cores']} cores), {device}, `{report['model']}` at imgsz {report['imgsz']}, "
        f"source `{report['source']}`. "
        f"Other programs used at most {other:.0f} % of the CPU meanwhile.",
        "",
        "| Backend | Device | Throughput | Detect p50 | All stages p50 / p95 / p99 | Live FPS (source) "
        "| Live latency p50 / p95 / p99 | CPU (live) | RAM peak |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, run in report["runs"].items():
        t, live = run["throughput"], run["live"]
        total, e2e = t["latency_ms"]["total"], live["end_to_end_ms"]
        lines.append(
            f"| {name} | {t['device']} | **{t['fps']} FPS** | {t['latency_ms']['detect']['p50']:.1f} ms "
            f"| {total['p50']:.1f} / {total['p95']:.1f} / {total['p99']:.1f} ms "
            f"| {live['fps']} ({live['source_fps']:.0f}) "
            f"| {e2e['p50']:.0f} / {e2e['p95']:.0f} / {e2e['p99']:.0f} ms "
            f"| {live['cpu_percent_mean']:.0f} % | {live['ram_mb_peak']:.0f} MB |"
        )
    lines += [
        "",
        "| Stage (p50 ms) | " + " | ".join(report["runs"]) + " |",
        "|---|" + "---|" * len(report["runs"]),
    ]
    for stage in STAGES:
        cells = [f"{run['throughput']['latency_ms'][stage]['p50']:.2f}" for run in report["runs"].values()]
        lines.append(f"| {stage} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(path: Path, table: str) -> bool:
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    path.write_text(f"{head}{START}\n{table}\n{END}{rest.split(END, 1)[1]}", encoding="utf-8")
    return True


def wait_until_quiet(seconds: int = 10) -> None:
    """Block until the machine has been idle for a while; other programs often work in bursts."""
    quiet, announced = 0, False
    while quiet < seconds:
        quiet = quiet + 1 if psutil.cpu_percent(interval=1.0) <= MAX_OTHER_CPU else 0
        if quiet == 0 and not announced:
            print("Waiting for other programs to stop using the CPU (skip: --allow-busy)", file=sys.stderr)
            announced = True


def run_worker(command: list[str], label: str, attempts: int, allow_busy: bool) -> dict[str, Any] | None:
    """Run one measurement, repeating it when other programs were competing for the CPU."""
    for attempt in range(1, attempts + 1):
        if not allow_busy:
            wait_until_quiet()
        print(f"{label} (attempt {attempt})...", file=sys.stderr, flush=True)
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        payload = [line[7:] for line in done.stdout.splitlines() if line.startswith("RESULT ")]
        if done.returncode or not payload:
            print(done.stderr[-3000:], file=sys.stderr)
            return None
        result: dict[str, Any] = json.loads(payload[0])
        if allow_busy or result["other_cpu_percent_mean"] <= MAX_OTHER_CPU:
            return result
        print(f"Discarded: other programs used {result['other_cpu_percent_mean']} % CPU", file=sys.stderr)
    print("The machine never stayed quiet long enough. Try again, or pass --allow-busy.", file=sys.stderr)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--backends", nargs="+", choices=["pytorch", "onnx"], default=["pytorch", "onnx"])
    parser.add_argument("--source", help="defaults to the configured source")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--seconds", type=float, default=15.0, help="duration of each live run")
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks.json"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--allow-busy", action="store_true", help="run even if other programs use the CPU")
    parser.add_argument("--attempts", type=int, default=5, help="tries per run on a busy machine")
    parser.add_argument("--worker", choices=["throughput", "live"], help=argparse.SUPPRESS)
    args = parser.parse_args()

    data = load_config(args.config).model_dump()
    data["analytics"]["state_file"] = ""  # always use the shipped lines and zones
    if args.source:
        data["source"]["uri"] = args.source

    if args.worker:
        data["detector"]["backend"] = args.backends[0]
        config = AppConfig.model_validate(data)
        result = (
            run_live(config, args.seconds) if args.worker == "live" else run_throughput(config, args.frames)
        )
        print("RESULT " + json.dumps(result))
        return 0

    runs: dict[str, Any] = {}
    for backend in args.backends:
        if backend == "onnx" and not Path(data["detector"]["onnx_model"]).is_file():
            print("Skipping onnx: run scripts/export_onnx.py first", file=sys.stderr)
            continue
        runs[backend] = {}
        for mode in ("throughput", "live"):
            command = [sys.executable, __file__, "--worker", mode, "--backends", backend]
            command += [
                "--config",
                str(args.config),
                "--frames",
                str(args.frames),
                "--seconds",
                str(args.seconds),
            ]
            command += ["--source", args.source] if args.source else []
            result = run_worker(command, f"{backend}: {mode}", args.attempts, args.allow_busy)
            if result is None:
                return 1
            runs[backend][mode] = result

    detector = data["detector"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": host_info(),
        "model": Path(detector["model"]).stem,
        "imgsz": detector["imgsz"],
        "source": data["source"]["uri"],
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table = markdown(report)
    print(table)
    if update_readme(args.readme, table):
        print(f"\nUpdated {args.output} and {args.readme}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
