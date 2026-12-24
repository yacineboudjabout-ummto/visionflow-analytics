"""Pipeline instrumentation: rolling FPS, stage latency percentiles, and host telemetry."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import psutil

from visionflow.types import NS_PER_S, StageLatency

logger = logging.getLogger(__name__)


def summarize(samples_ms: list[float]) -> StageLatency:
    p50, p95, p99 = np.percentile(samples_ms, [50, 95, 99])
    return StageLatency(
        p50=round(float(p50), 2),
        p95=round(float(p95), 2),
        p99=round(float(p99), 2),
        mean=round(float(np.mean(samples_ms)), 2),
    )


class PipelineMetrics:
    """Thread-safe rolling windows. Every number reported comes from a real measurement."""

    def __init__(self, window: int = 300, fps_window_s: float = 2.0) -> None:
        self._window = window
        self._fps_window_ns = int(fps_window_s * NS_PER_S)
        self._lock = threading.Lock()
        self._stages: dict[str, deque[float]] = {}
        self._completions: deque[int] = deque()
        self.frames_processed = 0

    def record(self, stage: str, milliseconds: float) -> None:
        with self._lock:
            self._stages.setdefault(stage, deque(maxlen=self._window)).append(milliseconds)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter_ns() - start) / 1e6)

    def frame_done(self) -> None:
        now = time.monotonic_ns()
        with self._lock:
            self.frames_processed += 1
            self._completions.append(now)
            self._trim(now)

    def fps(self) -> float:
        now = time.monotonic_ns()
        with self._lock:
            self._trim(now)
            times = self._completions
            if len(times) < 2:
                return 0.0
            # Measuring up to "now" lets the figure fall towards zero when the pipeline stalls.
            span = max(times[-1] - times[0], now - times[0] - (times[-1] - times[0]) // (len(times) - 1))
            return (len(times) - 1) * NS_PER_S / span

    def latencies(self) -> dict[str, StageLatency]:
        with self._lock:
            samples = {stage: list(values) for stage, values in self._stages.items() if values}
        return {stage: summarize(values) for stage, values in samples.items()}

    def clear(self) -> None:
        with self._lock:
            self._stages.clear()
            self._completions.clear()

    def _trim(self, now: int) -> None:
        while self._completions and now - self._completions[0] > self._fps_window_ns:
            self._completions.popleft()


class SystemMonitor:
    """CPU, RAM and (on CUDA) GPU usage, sampled at most every ``min_interval_s``."""

    def __init__(self, min_interval_s: float = 0.5) -> None:
        self._interval = min_interval_s
        self._process = psutil.Process()
        self._cores = psutil.cpu_count() or 1
        self._lock = threading.Lock()
        self._last = 0.0
        self._process.cpu_percent()
        psutil.cpu_percent()
        self._sample: dict[str, Any] = {
            "cpu_percent": 0.0,
            "system_cpu_percent": 0.0,
            "ram_mb": round(self._process.memory_info().rss / 2**20, 1),
            "gpu": None,
        }
        self._nvml: Any = None

    def enable_gpu(self) -> None:
        """Call once CUDA is in use. Without the ``gpu`` extra, only PyTorch's own memory is reported."""
        try:
            import pynvml
            import torch

            pynvml.nvmlInit()
            uuid = str(torch.cuda.get_device_properties(0).uuid)
            handle = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
            self._nvml = (pynvml, handle)
        except Exception as exc:
            logger.info("GPU utilisation unavailable (%s); install the 'gpu' extra to enable it", exc)
            self._nvml = False

    def sample(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if now - self._last >= self._interval:
                self._last = now
                self._sample = {
                    # Share of the whole machine, so 100% means every core is busy.
                    "cpu_percent": round(self._process.cpu_percent() / self._cores, 1),
                    "system_cpu_percent": round(psutil.cpu_percent(), 1),
                    "ram_mb": round(self._process.memory_info().rss / 2**20, 1),
                    "gpu": self._gpu(),
                }
            return dict(self._sample)

    def _gpu(self) -> dict[str, float] | None:
        if self._nvml is None:
            return None
        if self._nvml:
            pynvml, handle = self._nvml
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "util_percent": float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu),
                "vram_mb": round(memory.used / 2**20, 1),
                "vram_total_mb": round(memory.total / 2**20, 1),
            }
        try:
            import torch
        except ImportError:
            return None
        return {"vram_mb": round(torch.cuda.memory_reserved() / 2**20, 1)}
