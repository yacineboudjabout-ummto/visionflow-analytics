"""YOLO on ONNX Runtime, with its own letterboxing and NMS (no PyTorch needed at runtime)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from visionflow.config import CLASS_NAMES, DetectorConfig
from visionflow.detection.base import DetectorError, resolve_cpu_threads
from visionflow.types import Detection, Frame

logger = logging.getLogger(__name__)

_PAD_VALUE = 114
_STRIDE = 32


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    scale: float
    pad_x: int
    pad_y: int


def letterbox(frame: Frame, height: int, width: int) -> tuple[Frame, LetterboxTransform]:
    """Resize preserving aspect ratio and pad to ``height x width``."""
    src_h, src_w = frame.shape[:2]
    scale = min(height / src_h, width / src_w)
    new_w, new_h = round(src_w * scale), round(src_h * scale)
    if (new_w, new_h) != (src_w, src_h):
        interpolation = cv2.INTER_LINEAR if scale > 0.5 else cv2.INTER_AREA
        frame = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)  # type: ignore[assignment]
    left, top = (width - new_w) // 2, (height - new_h) // 2
    padded = cv2.copyMakeBorder(
        frame,
        top,
        height - new_h - top,
        left,
        width - new_w - left,
        cv2.BORDER_CONSTANT,
        value=(_PAD_VALUE,) * 3,
    )
    return np.asarray(padded, dtype=np.uint8), LetterboxTransform(scale, left, top)


def decode_predictions(
    output: NDArray[np.float32],
    transform: LetterboxTransform,
    frame_size: tuple[int, int],
    confidence: float,
    iou: float,
    class_ids: Sequence[int],
    agnostic: bool = True,
    max_detections: int = 200,
) -> list[Detection]:
    """Turn a raw YOLOv8/11 head output ``(4 + classes, anchors)`` into detections in frame pixels."""
    ids = np.asarray(class_ids, dtype=np.int64)
    scores = output[4 + ids]
    best = scores.argmax(axis=0)
    conf = scores[best, np.arange(scores.shape[1])]
    keep = conf > confidence
    if not keep.any():
        return []
    conf, classes = conf[keep], ids[best[keep]]
    cx, cy, w, h = output[:4, keep]

    boxes = np.stack([cx - w / 2 - transform.pad_x, cy - h / 2 - transform.pad_y, w, h], axis=1)
    boxes = boxes.astype(np.float64) / transform.scale
    if agnostic:
        picked = cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), confidence, iou)
    else:
        picked = cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), classes.tolist(), confidence, iou)

    width, height = frame_size
    detections = []
    for i in np.asarray(picked, dtype=np.int64).reshape(-1)[:max_detections]:
        x, y, bw, bh = boxes[i]
        bbox = (max(x, 0.0), max(y, 0.0), min(x + bw, float(width)), min(y + bh, float(height)))
        class_id = int(classes[i])
        detections.append(
            Detection(
                (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                float(conf[i]),
                class_id,
                CLASS_NAMES[class_id],
            )
        )
    return detections


class OnnxDetector:
    backend = "onnx"

    def __init__(self, config: DetectorConfig) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise DetectorError("The ONNX backend needs: pip install -e '.[onnx]'") from exc

        path = Path(config.onnx_model)
        if not path.is_file():
            raise DetectorError(
                f"ONNX model '{path}' not found. Create it with: python scripts/export_onnx.py"
            )

        available = ort.get_available_providers()
        if config.device == "cuda" and "CUDAExecutionProvider" not in available:
            raise DetectorError("detector.device is 'cuda' but onnxruntime-gpu is not installed")
        providers = ["CPUExecutionProvider"]
        if config.device != "cpu" and "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = resolve_cpu_threads(config.cpu_threads)
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        try:
            self._session = ort.InferenceSession(str(path), options, providers=providers)
        except Exception as exc:
            raise DetectorError(f"Cannot load ONNX model '{path}': {exc}") from exc

        self.device = "cuda" if "CUDAExecutionProvider" in self._session.get_providers() else "cpu"
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        self._dtype = np.float16 if "float16" in model_input.type else np.float32
        height, width = model_input.shape[2:4]
        self._static = (height, width) if isinstance(height, int) and isinstance(width, int) else None
        self._config = config
        logger.info("Loaded %s with %s", path, self._session.get_providers()[0])

    def _input_size(self, frame: Frame) -> tuple[int, int]:
        """Static models dictate the size. Dynamic ones get the tightest stride-aligned box, as in PyTorch."""
        if self._static:
            return self._static
        h, w = frame.shape[:2]
        scale = self._config.imgsz / max(h, w)
        return (
            int(np.ceil(round(h * scale) / _STRIDE) * _STRIDE),
            int(np.ceil(round(w * scale) / _STRIDE) * _STRIDE),
        )

    def warmup(self, width: int, height: int) -> None:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(3):
            self.detect(blank, 0.5, 0.5, [0])

    def detect(
        self, frame: Frame, confidence: float, iou: float, class_ids: Sequence[int]
    ) -> list[Detection]:
        image, transform = letterbox(frame, *self._input_size(frame))
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, swapRB=True)
        output = self._session.run(None, {self._input_name: blob.astype(self._dtype, copy=False)})[0]
        return decode_predictions(
            np.asarray(output)[0].astype(np.float32, copy=False),
            transform,
            (frame.shape[1], frame.shape[0]),
            confidence,
            iou,
            class_ids,
            self._config.agnostic_nms,
            self._config.max_detections,
        )
