#!/bin/bash

# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "Error: uv is not installed. Please run setup_environment.sh first."
    exit 1
fi

# Activate virtual environment check
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Starting Jupyter Lab using uv run..."
else
    echo "Virtual environment already activated."
fi

echo "Starting Jupyter Lab..."
echo "Access it at: http://localhost:8888/lab"
echo "Stop server with Ctrl+C"

# Run Jupyter Lab with settings:
# --ip=0.0.0.0: Allow access from outside (needed for IDE preview)
# --port=8888: Default port
# --no-browser: Don't try to open a local browser window (headless)
# --allow-root: Allow running as root (if needed)
# --NotebookApp.token='': Disable authentication token for easy access
uv run jupyter lab \
    --ip=0.0.0.0 \
    --port=8888 \
    --no-browser \
    --allow-root \
    --NotebookApp.token='' \
    --notebook-dir="$PROJECT_ROOT"
