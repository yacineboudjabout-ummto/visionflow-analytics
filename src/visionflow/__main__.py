"""Command line entry point: ``python -m visionflow``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn
import yaml

from visionflow.api.app import create_app
from visionflow.config import AppConfig, ConfigStore, load_config


def main() -> int:
    parser = argparse.ArgumentParser(prog="visionflow", description="Real-time video analytics server")
    parser.add_argument("--config", default=os.environ.get("VISIONFLOW_CONFIG", "configs/default.yaml"))
    parser.add_argument("--source", help="'synthetic', a file path, a webcam index, or an RTSP/HTTP URL")
    parser.add_argument("--backend", choices=["pytorch", "onnx"])
    parser.add_argument("--host", default=os.environ.get("VISIONFLOW_HOST"))
    parser.add_argument("--port", type=int, default=os.environ.get("VISIONFLOW_PORT"))
    args = parser.parse_args()

    path = Path(args.config)
    try:
        data = load_config(path).model_dump()
        for section, key, value in (
            ("source", "uri", args.source),
            ("detector", "backend", args.backend),
            ("server", "host", args.host),
            ("server", "port", args.port),
        ):
            if value is not None:
                data[section][key] = value
        config = AppConfig.model_validate(data)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"visionflow: cannot load configuration '{path}': {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=config.server.log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    app = create_app(ConfigStore(config, path))
    uvicorn.run(
        app,
        host=config.server.host,
        port=config.server.port,
        log_level=config.server.log_level,
        access_log=False,
        timeout_graceful_shutdown=5,
        ws_per_message_deflate=False,  # JPEG does not compress; deflate would only burn CPU
        ws_max_queue=4,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
