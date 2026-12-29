#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_CACHE_PATH="$PWD/.cache/driver"
mkdir -p "$CUDA_CACHE_PATH"
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python3
    if [[ -x "$HOME/.venvs/numbergrid-cuda13/bin/python" ]]; then
        PYTHON="$HOME/.venvs/numbergrid-cuda13/bin/python"
    fi
fi
if [[ "${1:-}" == "--compile-cuda" ]]; then
    exec "$PYTHON" cuda_driver.py
fi
exec "$PYTHON" train.py "$@"
