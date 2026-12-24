# syntax=docker/dockerfile:1
# PyTorch is only needed to export the model, so it stays in the first stage.
# The final image runs on ONNX Runtime, which keeps it small.

FROM ubuntu:24.04 AS model
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 YOLO_CONFIG_DIR=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/export
RUN /opt/export/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN /opt/export/bin/pip install ultralytics onnx onnxslim onnxruntime
WORKDIR /build
COPY scripts/export_onnx.py .
RUN /opt/export/bin/python export_onnx.py --weights yolo11n.pt --output models/yolo11n.onnx

FROM ubuntu:24.04 AS app
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src src
RUN /opt/venv/bin/pip install ".[onnx]"

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 visionflow \
    && install -d -o visionflow /app /app/data
WORKDIR /app
COPY --from=app /opt/venv /opt/venv
COPY --from=model /build/models models
COPY configs configs
USER visionflow
# Inside the container it must listen on all interfaces; docker-compose.yml publishes it on localhost only.
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 VISIONFLOW_HOST=0.0.0.0 VISIONFLOW_PORT=8000
EXPOSE 8000
VOLUME /app/data
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD ["python3", "-c", "import json, urllib.request as r; assert json.load(r.urlopen('http://127.0.0.1:8000/api/health', timeout=4))['status'] != 'error'"]
ENTRYPOINT ["visionflow", "--backend", "onnx"]
