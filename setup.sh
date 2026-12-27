#!/usr/bin/env bash
set -euo pipefail

# Include the default uv installation directory.
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv &> /dev/null; then
    echo "ERROR: uv is not installed or not on PATH."
    echo "Install uv with:"
    echo "curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "Using $(uv --version)"

# Configure virtual environment location
export UV_PROJECT_ENVIRONMENT="$(pwd)/tiny"

echo "Synchronizing dependencies..."
uv sync

echo "Preparing CIFAR-10 dataset..."
uv run python src/utils/download_cifar.py

echo "Activate the environment with:"
echo "source tiny/bin/activate"

# export PATH="$HOME/.local/bin:$PATH"