from pathlib import Path

import numpy as np
import pytest

from conftest import REPO
from visionflow.config import COCO_CLASS_IDS, DetectorConfig
from visionflow.detection.base import BaseDetector, DetectorError, create_detector
from visionflow.detection.onnx_detector import LetterboxTransform, decode_predictions, letterbox
from visionflow.ingestion.synthetic import SyntheticScene
from visionflow.tracking.bytetrack import iou_matrix

ALL = list(COCO_CLASS_IDS.values())


def test_letterbox_keeps_the_aspect_ratio() -> None:
    frame = np.full((720, 1280, 3), 255, np.uint8)
    image, transform = letterbox(frame, 640, 640)
    assert image.shape == (640, 640, 3)
    assert (transform.scale, transform.pad_x, transform.pad_y) == (0.5, 0, 140)
    assert (image[139] == 114).all()
    assert (image[140:500] == 255).all()


def raw_output(*rows: tuple[float, float, float, float, int, float]) -> np.ndarray:
    output = np.zeros((84, max(len(rows), 1)), np.float32)
    for i, (cx, cy, w, h, class_id, score) in enumerate(rows):
        output[:4, i] = (cx, cy, w, h)
        output[4 + class_id, i] = score
    return output


def test_decoding_undoes_the_letterbox_and_clips() -> None:
    output = raw_output((320, 320, 100, 50, 2, 0.9), (0, 320, 100, 50, 0, 0.8), (100, 200, 10, 10, 16, 0.99))
    found = decode_predictions(output, LetterboxTransform(0.5, 0, 140), (1280, 720), 0.25, 0.5, ALL)
    assert [(d.class_name, d.bbox) for d in found] == [  # class 16 (dog) is not a target
        ("car", (540.0, 310.0, 740.0, 410.0)),
        ("person", (0.0, 310.0, 100.0, 410.0)),
    ]


def test_nms_can_be_class_agnostic() -> None:
    output = raw_output((100, 100, 80, 80, 2, 0.9), (102, 100, 80, 80, 7, 0.6), (103, 100, 80, 80, 2, 0.5))
    transform = LetterboxTransform(1.0, 0, 0)

    def run(agnostic: bool) -> list[str]:
        found = decode_predictions(output, transform, (640, 640), 0.25, 0.5, ALL, agnostic)
        return [d.class_name for d in found]

    assert run(True) == ["car"]
    assert sorted(run(False)) == ["car", "truck"]
    assert decode_predictions(output, transform, (640, 640), 0.95, 0.5, ALL) == []


def test_missing_onnx_model_explains_how_to_create_it(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    with pytest.raises(DetectorError, match=r"export_onnx\.py"):
        create_detector(DetectorConfig(backend="onnx", onnx_model=str(tmp_path / "none.onnx")))


@pytest.mark.model
def test_both_backends_find_the_same_objects() -> None:
    """Real weights on a real frame: PyTorch and our ONNX pre/post-processing must agree."""
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnxruntime")
    weights, onnx = REPO / "models/yolo11n.pt", REPO / "models/yolo11n.onnx"
    if not weights.is_file() or not onnx.is_file():
        pytest.skip("run scripts/export_onnx.py first")
    config = DetectorConfig(model=str(weights), onnx_model=str(onnx), device="cpu")
    scene = SyntheticScene()
    frame = [scene.read() for _ in range(60)][-1]

    def boxes(detector: BaseDetector) -> tuple[np.ndarray, list[str]]:
        found = sorted(detector.detect(frame, 0.5, 0.6, ALL), key=lambda d: d.bbox)
        return np.array([d.bbox for d in found]), [d.class_name for d in found]

    torch_boxes, torch_names = boxes(create_detector(config))
    onnx_boxes, onnx_names = boxes(create_detector(config.model_copy(update={"backend": "onnx"})))
    assert len(torch_boxes) >= 5
    assert sorted(torch_names) == sorted(onnx_names)
    assert iou_matrix(torch_boxes, onnx_boxes).max(axis=1).min() > 0.9
