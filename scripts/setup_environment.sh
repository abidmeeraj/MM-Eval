#!/bin/bash

# Setup script for MM-Eval environment.
# Creates a virtual environment, installs dependencies, and downloads required assets.

set -e

FORCE_RECREATE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE_RECREATE=1
fi

echo "========================================================"
echo "  MM-Eval Environment Setup"
echo "========================================================"
echo "Started at: $(date)"

# Optional HPC module loads (ignored if unavailable)
if command -v module >/dev/null 2>&1; then
  module load python3/3.10.0 2>/dev/null || true
  module load cuda/12.5.1 2>/dev/null || true
fi

CONFIG_FILE="configurations.json"
if [ ! -f "$CONFIG_FILE" ]; then
  echo "Error: Configuration file $CONFIG_FILE not found!"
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

mkdir -p "$CACHE_DIR" "$VENV_DIR"

export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"
export XDG_CACHE_HOME="$CACHE_DIR"

echo "Cache directory: $CACHE_DIR"
echo "Venv directory:  $VENV_DIR"
echo "Python version:  $(python3 --version)"

if [ -d "$VENV_DIR" ] && [ "$FORCE_RECREATE" -eq 1 ]; then
  echo "Removing existing virtual environment (--force)..."
  rm -rf "$VENV_DIR"
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
  echo "Virtual environment created."
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt

echo "Installing spaCy English model..."
python -m spacy download en_core_web_sm

if [ ! -f "roberta_stopwords.txt" ]; then
  echo "Downloading roberta_stopwords.txt..."
  curl -fsSL "https://raw.githubusercontent.com/shmsw25/FActScore/main/roberta_stopwords.txt" -o roberta_stopwords.txt
fi

if [ ! -f ".cache/factscore/demos/demons.json" ]; then
  echo "Downloading OpenFactScore demo files..."
  pip install gdown
  python -m gdown "1IseEAflk1qqV0z64eM60Fs3dTgnbgiyt" -O demos.zip
  mkdir -p .cache/factscore
  unzip -o demos.zip -d .cache/factscore/
  rm -f demos.zip
fi

echo "========================================================"
echo "  Installation Summary"
echo "========================================================"
python --version
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo ""
echo "Setup complete. Activate with:"
echo "  source scripts/activate_env.sh"
echo "========================================================"
