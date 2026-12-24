"""Export YOLO weights to ONNX for the ONNX Runtime backend."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", default="models/yolo11n.pt", help="downloaded if it is an official model"
    )
    parser.add_argument("--output", help="defaults to the weights path with an .onnx suffix")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--static",
        action="store_true",
        help="fix the input to imgsz x imgsz; the default accepts any size and is faster on wide video",
    )
    args = parser.parse_args()

    try:
        import onnx  # noqa: F401
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"Missing dependency ({exc.name}). Run: pip install -e '.[torch,onnx,export]'", file=sys.stderr)
        return 1

    weights = Path(args.weights)
    weights.parent.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else weights.with_suffix(".onnx")
    exported = Path(
        YOLO(str(weights)).export(
            format="onnx",
            imgsz=args.imgsz,
            dynamic=not args.static,
            simplify=True,
            opset=args.opset,
            device="cpu",
        )
    )
    if exported.resolve() != output.resolve():
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(exported, output)

    import onnxruntime as ort

    model_input = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"]).get_inputs()[0]
    print(f"Wrote {output} ({output.stat().st_size / 2**20:.1f} MB), input {model_input.shape}")
    print("Use it with: python -m visionflow --backend onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
