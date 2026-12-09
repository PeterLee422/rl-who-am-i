#!/usr/bin/env bash
# Stage 1 virtual environment on the remote GPU instance.

set -euo pipefail

cd "$(dirname "$0")/../../.."
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-grpo"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

nvidia-smi
df -h .

export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# Keep the separately installed GPU packages when running setup again.
uv sync --locked --inexact --python 3.12 --extra rag --extra environment-test
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --torch-backend cu128 \
  -r stage-1-defender-only/grpo/requirements.txt

cd stage-1-defender-only
uv run --no-sync python tests/test_grpo.py -v
if [[ ${WANDB_MODE:-online} == online ]]; then
  uv run --no-sync wandb login
fi
