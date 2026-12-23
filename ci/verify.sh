#!/usr/bin/env bash
# Usage: bash ci/verify.sh from the repository root on a supported platform.
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT TERM
if [[ -n ${CI:-} ]]; then
  python3 -m venv "$scratch/bootstrap"
  printf '%s\n' 'uv==0.13.7 --hash=sha256:2c9bdc4a872b60a93c5f26c0791089ea11585a4f9d3b3c017d78eb8487505e25' > "$scratch/requirements.txt"
  "$scratch/bootstrap/bin/pip" install --only-binary=:all: --require-hashes -r "$scratch/requirements.txt"
  export PATH="$scratch/bootstrap/bin:$PATH"
  export UV_CACHE_DIR="$scratch/cache" UV_PYTHON_INSTALL_DIR="$scratch/python"
fi
export UV_PROJECT_ENVIRONMENT="$scratch/venv" UV_PYTHON=3.12.16
export PYTHONDONTWRITEBYTECODE=1 BENTOML_DO_NOT_TRACK=True
export BENTOML_HOME="$scratch/bento" MYPY_CACHE_DIR="$scratch/mypy"
export BACKFILL_MODELS="$scratch/models"
uv sync --locked
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
black --check backfill tests ci
flake8 backfill tests ci
mypy backfill tests ci
python -m backfill fetch --models "$BACKFILL_MODELS"
python -m unittest discover -v
python ci/mutations.py
python -m backfill demo --device cpu --deadline-ms 500 --mode cross --models "$BACKFILL_MODELS"
