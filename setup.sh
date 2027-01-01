#!/usr/bin/env bash

set -euo pipefail

# Always execute from the project root.
cd "$(dirname "${BASH_SOURCE[0]}")"

# Include the default uv installation directory.
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv &> /dev/null; then
    echo "ERROR: uv is not installed or not on PATH."
    echo
    echo "Install uv with:"
    echo "curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "TinyImagesUltra setup"
echo
echo "Project directory: $(pwd)"
echo "Using $(uv --version)"

# Configure virtual environment location.
export UV_PROJECT_ENVIRONMENT="$(pwd)/tiny"

echo "Synchronizing dependencies"

uv sync --locked

echo
echo "Preparing CIFAR-10 dataset"

uv run --no-sync python -m src.utils.download_cifar

echo
echo "Setup completed successfully"

echo
echo "Activate the environment with:"
echo "source tiny/bin/activate"

echo
echo "Run a single-GPU debug experiment with:"
echo "torchrun --standalone --nproc_per_node=1 \\"
echo "    -m src.titan.train --recipe debug"