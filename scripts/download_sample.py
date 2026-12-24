"""Fetch a real pedestrian clip, or render the synthetic street to a video file when offline."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

import cv2

from visionflow.ingestion.synthetic import FPS, HEIGHT, WIDTH, SyntheticScene

# Pedestrians on a campus path (768 x 576), part of the OpenCV samples.
URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
SHA256 = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"


def download(target: Path) -> None:
    partial = target.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(URL, timeout=20) as response, partial.open("wb") as handle:
            while chunk := response.read(1 << 16):
                digest.update(chunk)
                handle.write(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("checksum mismatch")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def render_synthetic(target: Path, seconds: float) -> None:
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write MP4 files on this system")
    scene = SyntheticScene()
    for _ in range(int(seconds * FPS)):
        writer.write(scene.read())
    writer.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("samples"))
    parser.add_argument("--synthetic", action="store_true", help="skip the download")
    parser.add_argument("--seconds", type=float, default=30.0, help="length of the synthetic clip")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target = args.output_dir / "pedestrians.avi"
    if not args.synthetic:
        try:
            if not target.is_file():
                download(target)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"Download failed ({exc}); rendering the synthetic street instead.", file=sys.stderr)
            args.synthetic = True
    if args.synthetic:
        target = args.output_dir / "synthetic.mp4"
        render_synthetic(target, args.seconds)
    print(f"Ready: python -m visionflow --source {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
