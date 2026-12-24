"""Ultralytics YOLO on PyTorch: CUDA with FP16 when available, otherwise CPU with tuned threading."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visionflow.config import CLASS_NAMES, DetectorConfig
from visionflow.detection.base import DetectorError, resolve_cpu_threads
from visionflow.types import Detection, Frame

# A server must not pip-install packages on its own when an optional dependency is missing.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

logger = logging.getLogger(__name__)


class YoloDetector:
    backend = "pytorch"

    def __init__(self, config: DetectorConfig) -> None:
        try:
            import torch
            from ultralytics import YOLO
            from ultralytics.utils import DEFAULT_CFG_DICT
        except ImportError as exc:
            raise DetectorError(
                "The PyTorch backend needs extra packages: pip install -e '.[torch]' "
                "(or set detector.backend to 'onnx')"
            ) from exc

        cuda = torch.cuda.is_available()
        if config.device == "cuda" and not cuda:
            raise DetectorError("detector.device is 'cuda' but no CUDA device is available")
        self.device = "cuda" if cuda and config.device != "cpu" else "cpu"
        half = config.half and self.device == "cuda"
        # Ultralytics 8.4 renamed `half=True` to `quantize=16`.
        self._precision: dict[str, Any] = {}
        if half:
            self._precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        self._config = config
        if self.device == "cpu":
            torch.set_num_threads(resolve_cpu_threads(config.cpu_threads))
        else:
            torch.backends.cudnn.benchmark = True

        path = Path(config.model)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Official weights are downloaded to this path on first use.
            self._model = YOLO(str(path), task="detect")
            self._model.fuse()
        except Exception as exc:
            raise DetectorError(f"Cannot load model '{path}': {exc}") from exc
        logger.info("Loaded %s on %s%s", path, self.device, " (FP16)" if half else "")

    def warmup(self, width: int, height: int) -> None:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(3):
            self.detect(blank, 0.5, 0.5, [0])

    def detect(
        self, frame: Frame, confidence: float, iou: float, class_ids: Sequence[int]
    ) -> list[Detection]:
        result: Any = self._model.predict(  # type: ignore[index]
            frame,
            imgsz=self._config.imgsz,
            conf=confidence,
            iou=iou,
            classes=list(class_ids),
            agnostic_nms=self._config.agnostic_nms,
            max_det=self._config.max_detections,
            device=self.device,
            verbose=False,
            **self._precision,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        rows = result.boxes.data.cpu().numpy()  # x1 y1 x2 y2 confidence class
        return [
            Detection((float(r[0]), float(r[1]), float(r[2]), float(r[3])), float(r[4]), c, CLASS_NAMES[c])
            for r in rows
            if (c := int(r[5])) in CLASS_NAMES
        ]
