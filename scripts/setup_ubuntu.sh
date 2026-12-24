#!/usr/bin/env bash
# Check system requirements and create the virtual environment.
#   scripts/setup_ubuntu.sh         ask before installing missing system packages
#   scripts/setup_ubuntu.sh --yes   install them without asking
set -euo pipefail
cd "$(dirname "$0")/.."

assume_yes=false
[[ "${1:-}" == "--yes" ]] && assume_yes=true

info() { printf '\033[36m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }
has_library() { ldconfig -p | grep -F "$1" >/dev/null; }

command -v apt-get >/dev/null || fail "This script supports Ubuntu and Debian only."

missing=()
if command -v python3 >/dev/null; then
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || fail "Python 3.10 or newer is required, found $(python3 --version)."
  python3 -c 'import ensurepip, venv' 2>/dev/null || missing+=(python3-venv)
else
  missing+=(python3 python3-venv)
fi
has_library libGL.so.1 || missing+=(libgl1)
has_library libglib-2.0.so.0 || missing+=(libglib2.0-0)
# OpenCV bundles its own FFmpeg libraries; the command line tool is only handy for inspecting streams.
command -v ffmpeg >/dev/null || missing+=(ffmpeg)

if ((${#missing[@]})); then
  info "Missing system packages: ${missing[*]}"
  if ! $assume_yes; then
    read -r -p "Install them with sudo apt-get? [y/N] " answer
    [[ "$answer" =~ ^[Yy]$ ]] || missing=()
  fi
  if ((${#missing[@]})); then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends "${missing[@]}"
  fi
fi

info "Creating .venv"
[[ -x .venv/bin/python ]] || python3 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip

extras="torch,onnx,export,dev"
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  info "NVIDIA GPU found: installing PyTorch with CUDA"
  extras+=",gpu"
else
  info "No NVIDIA GPU: installing the much smaller CPU build of PyTorch"
  .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -e ".[$extras]"

.venv/bin/python - <<'PY'
import cv2, torch
print(f"OpenCV {cv2.__version__}, PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
PY
info "Done. Start the dashboard with: make run"
