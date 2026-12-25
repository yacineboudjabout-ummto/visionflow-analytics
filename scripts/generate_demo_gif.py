"""Render a 10-second annotated clip to an optimised GIF, shrinking it until it fits the size limit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from visionflow.config import AppConfig, load_config, load_geometry
from visionflow.detection.base import create_detector
from visionflow.ingestion.capture import downscale, open_source
from visionflow.pipeline.offline import OfflineProcessor
from visionflow.types import NS_PER_S, Frame


def render(config: AppConfig, seconds: float, lead_in: float, gif_fps: float) -> list[Frame]:
    """Run the real pipeline over the source. The lead-in only fills the heatmap and trails."""
    processor = OfflineProcessor(config, load_geometry(config.analytics), create_detector(config.detector))
    source = open_source(config.source)
    fps = source.fps or 30.0
    frames: list[Frame] = []
    due = lead_in
    for i in range(int((lead_in + seconds) * fps)):
        frame = source.read()
        if frame is None:
            break
        frame = downscale(frame, config.source.max_width).copy()
        t = i / fps
        processor.annotate(frame, processor.process(frame, int(t * NS_PER_S)).tracks)
        if t + 1e-6 >= due:
            frames.append(frame)
            due += 1 / gif_fps
    source.close()
    return frames


def write_gif(frames: list[Frame], path: Path, width: int, colors: int, gif_fps: float) -> float:
    """Quantise every frame to one shared palette and return the file size in MB."""
    height = round(frames[0].shape[0] * width / frames[0].shape[1])
    small = [
        Image.fromarray(
            cv2.cvtColor(cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        )
        for f in frames
    ]
    strip = np.concatenate([np.asarray(image) for image in small[:: max(1, len(small) // 8)]])
    palette = Image.fromarray(strip).quantize(colors, method=Image.Quantize.MEDIANCUT)
    # No dithering: it adds noise that GIF's LZW cannot compress.
    indexed = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in small]
    path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(
        path, save_all=True, append_images=indexed[1:], duration=round(1000 / gif_fps), loop=0, optimize=True
    )
    return path.stat().st_size / 2**20


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--source", help="defaults to the configured source")
    parser.add_argument("--output", type=Path, default=Path("docs/assets/demo.gif"))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--lead-in", type=float, default=5.0, help="seconds processed before recording starts"
    )
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--max-mb", type=float, default=8.0)
    args = parser.parse_args()

    data = load_config(args.config).model_dump()
    data["analytics"]["state_file"] = ""
    data["overlays"]["hud"] = False  # offline rendering has no meaningful live FPS to show
    if args.source:
        data["source"]["uri"] = args.source
    frames = render(AppConfig.model_validate(data), args.seconds, args.lead_in, args.fps)
    if not frames:
        print("The source is shorter than the lead-in; lower --lead-in.", file=sys.stderr)
        return 1

    for width, colors in ((args.width, 128), (720, 96), (640, 96), (560, 64), (480, 64), (400, 48)):
        if width > args.width:
            continue
        size = write_gif(frames, args.output, width, colors, args.fps)
        print(f"{args.output}: {size:.1f} MB, {width} px, {colors} colours, {len(frames)} frames")
        if size <= args.max_mb:
            return 0
    print(f"Could not get below {args.max_mb} MB; try a lower --fps", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
