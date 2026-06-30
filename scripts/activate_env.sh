#!/bin/bash

# Environment activation script for MMS-LLaVA
# Source this script to set up the environment for future sessions
# Usage: source activate_env.sh

echo "Activating MM-Eval environment..."

# Optional HPC module loads (ignored if unavailable)
if command -v module >/dev/null 2>&1; then
  module load python3/3.10.0 2>/dev/null || true
  module load cuda/12.5.1 2>/dev/null || true
fi

# Read cache directory and venv directory from configuration file
CONFIG_FILE="configurations.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file $CONFIG_FILE not found!"
    return 1
fi

# Extract cache directory and venv directory from config file
CONFIG_VALUES=$(python3 -c "
import json
import sys
try:
    with open('$CONFIG_FILE', 'r') as f:
        config = json.load(f)
    cache_dir = config.get('hpc', {}).get('cache_directory', '')
    venv_dir = config.get('hpc', {}).get('venv_directory', '')
    
    if not cache_dir:
        print('Error: cache_directory not found in config file', file=sys.stderr)
        sys.exit(1)
    if not venv_dir:
        print('Error: venv_directory not found in config file', file=sys.stderr)
        sys.exit(1)
    
    # Output both values separated by a delimiter
    print(f'{cache_dir}|||{venv_dir}')
except Exception as e:
    print(f'Error reading config file: {e}', file=sys.stderr)
    sys.exit(1)
")

if [ $? -ne 0 ]; then
    echo "Failed to read configuration from config file"
    return 1
fi

# Split the output into separate variables
CACHE_DIR=$(echo "$CONFIG_VALUES" | cut -d'|' -f1)
VENV_DIR=$(echo "$CONFIG_VALUES" | cut -d'|' -f4)

# Set up cache directory to avoid disk quota issues
export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"
export XDG_CACHE_HOME="$CACHE_DIR"

# Disable DeepEval telemetry/analytics
export DEEPEVAL_TELEMETRY_OPT_OUT=YES
export POSTHOG_DISABLED=1

# Activate virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "Error: Virtual environment not found at $VENV_DIR"
    echo "Please run setup_environment.sh first to create the environment."
    return 1
fi

source $VENV_DIR/bin/activate

echo "Environment activated successfully!"
echo "Cache directory: $CACHE_DIR"
echo "Venv directory: $VENV_DIR"
echo "Python: $(which python)"
echo "Virtual environment: $(echo $VIRTUAL_ENV)"
