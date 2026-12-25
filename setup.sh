#!/usr/bin/env bash
set -euo pipefail

# Switch to project root
cd "$(dirname "${BASH_SOURCE[0]}")"


# Check whether uv is installed
if ! command -v uv &> /dev/null; then
    echo "ERROR: uv is not installed or not on PATH."
    echo "Install uv with:"
    echo "curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# Configure virtual environment location
export UV_PROJECT_ENVIRONMENT="$(pwd)/tiny"

echo "Synchronizing dependencies..."
uv sync

echo "Activate the environment with:"
echo "source tiny/bin/activate"