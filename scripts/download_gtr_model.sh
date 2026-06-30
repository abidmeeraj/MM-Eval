#!/bin/bash

# Script to download sentence-transformers/gtr-t5-large for OpenFactScore
# This model is required for the retrieval component (NPM)

CONFIG_PATH="configurations.json"

# Extract cache directory from config
CACHE_DIR=$(python3 -c "
import json
with open('$CONFIG_PATH', 'r') as f:
    config = json.load(f)
print(config.get('hpc', {}).get('cache_directory', './.cache/huggingface'))
")

# Set up environment
export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"
export XDG_CACHE_HOME="$CACHE_DIR"

# Temporarily disable offline mode for download
unset TRANSFORMERS_OFFLINE
unset HF_HUB_OFFLINE

echo "========================================================"
echo "Downloading sentence-transformers/gtr-t5-large"
echo "========================================================"
echo "Cache directory: $CACHE_DIR"
echo ""

# Activate virtual environment if available
VENV_DIR=$(python3 -c "
import json
with open('$CONFIG_PATH', 'r') as f:
    config = json.load(f)
print(config.get('hpc', {}).get('venv_directory', ''))
")

if [ -d "$VENV_DIR" ]; then
    echo "Activating virtual environment: $VENV_DIR"
    source $VENV_DIR/bin/activate
fi

# Download the model
python3 << 'EOF'
from sentence_transformers import SentenceTransformer
import os

model_name = "sentence-transformers/gtr-t5-large"

print(f"Downloading {model_name}...")
print(f"Cache directory: {os.environ.get('HF_HOME', 'default')}")
print("")

try:
    # Download and cache the model
    model = SentenceTransformer(model_name)
    print(f"\n✅ Successfully downloaded {model_name}")
    print(f"Model is cached and ready for offline use.")
    
    # Test encoding to ensure it works
    test_embedding = model.encode("Test sentence")
    print(f"✅ Model test successful (embedding dimension: {len(test_embedding)})")
    
except Exception as e:
    print(f"\n❌ Error downloading model: {e}")
    exit(1)

EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================================"
    echo "✅ Model download complete!"
    echo "========================================================"
    echo "You can now run OpenFactScore in offline mode."
else
    echo ""
    echo "========================================================"
    echo "❌ Model download failed"
    echo "========================================================"
    exit 1
fi

