#!/bin/bash
# Download Hugging Face models for offline use.
# Reads model names from configurations.json.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG_FILE="configurations.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Config file not found: $CONFIG_FILE"
    exit 1
fi

CONFIG_VALUES=$(python3 -c "
import json, sys
with open('$CONFIG_FILE') as f:
    config = json.load(f)
cache_dir = config.get('hpc', {}).get('cache_directory', '')
venv_dir = config.get('hpc', {}).get('venv_directory', '')
if not cache_dir or not venv_dir:
    sys.exit('cache_directory and venv_directory required in configurations.json')
print(f'{cache_dir}|||{venv_dir}')
")

CACHE_DIR=$(echo "$CONFIG_VALUES" | cut -d'|' -f1)
VENV_DIR=$(echo "$CONFIG_VALUES" | cut -d'|' -f4)

export XDG_CACHE_HOME="$CACHE_DIR"
export HF_HOME="$CACHE_DIR"
mkdir -p "$XDG_CACHE_HOME"

if command -v module >/dev/null 2>&1; then
  module load python3/3.10.0 2>/dev/null || true
  module load cuda/12.5.1 2>/dev/null || true
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Virtual environment not found at $VENV_DIR"
    echo "Run: bash scripts/setup_environment.sh"
    exit 1
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

DOWNLOAD_MODE="all"
MODEL_NAME=""
CONFIG_KEY=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL_NAME="$2"; DOWNLOAD_MODE="specific"; shift 2 ;;
        --config-key) CONFIG_KEY="$2"; DOWNLOAD_MODE="key"; shift 2 ;;
        --all) DOWNLOAD_MODE="all"; shift ;;
        --help)
            echo "Usage: bash scripts/download_model.sh [--all | --config-key KEY | --model NAME]"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ "$DOWNLOAD_MODE" = "specific" ]; then
    python download_model.py "$MODEL_NAME"
elif [ "$DOWNLOAD_MODE" = "key" ]; then
    python download_model.py --config-key "$CONFIG_KEY"
else
    python download_model.py --all
fi

status=$?
if [ $status -eq 0 ]; then
    echo "Download complete. Cache: $XDG_CACHE_HOME"
else
    echo "Download failed (exit code: $status)"
fi
exit $status
