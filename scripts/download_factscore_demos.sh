#!/bin/bash
#
# Download OpenFactScore demo files (run once during setup)
#
# Usage:
#   bash scripts/download_factscore_demos.sh
#

set -e  # Exit on error

echo "======================================================================"
echo "  OpenFactScore Demo Files Setup"
echo "======================================================================"
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

echo "📂 Project root: $PROJECT_ROOT"
echo ""

# Change to project root
cd "$PROJECT_ROOT"

# Check if configurations.json exists
CONFIG_FILE="configurations.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Error: Configuration file not found: $CONFIG_FILE"
    echo "   Please ensure you're in the project root directory"
    exit 1
fi

# Extract cache directory from config using Python
echo "📖 Reading cache directory from $CONFIG_FILE..."
CACHE_DIR=$(python3 -c "
import json
import sys
try:
    with open('$CONFIG_FILE') as f:
        config = json.load(f)
    cache_dir = config.get('hpc', {}).get('cache_directory', '')
    if cache_dir:
        print(cache_dir)
    else:
        sys.exit(1)
except Exception as e:
    print(f'Error: {e}', file=sys.stderr)
    sys.exit(1)
")

if [ $? -ne 0 ] || [ -z "$CACHE_DIR" ]; then
    echo "❌ Failed to read cache directory from config file"
    echo "   Please check that configurations.json has 'hpc.cache_directory' set"
    exit 1
fi

echo "✅ Cache directory: $CACHE_DIR"
echo ""

# Check if cache directory exists
if [ ! -d "$CACHE_DIR" ]; then
    echo "❌ Error: Cache directory does not exist: $CACHE_DIR"
    echo "   Please create it first or update configurations.json"
    exit 1
fi

# Check if we have write access
if [ ! -w "$CACHE_DIR" ]; then
    echo "❌ Error: No write access to cache directory: $CACHE_DIR"
    echo "   Please check permissions"
    exit 1
fi

echo "✅ Cache directory exists and is writable"
echo ""

# Check if demos already exist
DEMOS_FILE="$CACHE_DIR/factscore/demos/demons.json"
if [ -f "$DEMOS_FILE" ]; then
    echo "📄 Demo files already exist at: $DEMOS_FILE"
    FILE_SIZE=$(du -h "$DEMOS_FILE" | cut -f1)
    echo "   File size: $FILE_SIZE"
    echo ""
    read -p "   Re-download anyway? (y/n): " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "   Skipping download"
        echo ""
        echo "======================================================================"
        echo "  Demo files already present - no action needed"
        echo "======================================================================"
        exit 0
    fi
    FORCE_FLAG="--force"
else
    FORCE_FLAG=""
fi

echo "======================================================================"
echo "  Starting download..."
echo "======================================================================"
echo ""

# Check if gdown is installed
echo "🔍 Checking for gdown package..."
if ! python3 -c "import gdown" 2>/dev/null; then
    echo "📦 Installing gdown package..."
    pip install gdown
    if [ $? -ne 0 ]; then
        echo "❌ Failed to install gdown"
        echo "   Try installing manually: pip install gdown"
        exit 1
    fi
    echo "✅ gdown installed successfully"
else
    echo "✅ gdown is already installed"
fi
echo ""

# Run the Python download script
echo "🚀 Running download script..."
echo ""

python3 download_factscore_demos.py --cache-dir "$CACHE_DIR" $FORCE_FLAG

DOWNLOAD_STATUS=$?

echo ""
echo "======================================================================"

if [ $DOWNLOAD_STATUS -eq 0 ]; then
    echo "✅ SUCCESS!"
    echo "======================================================================"
    echo ""
    echo "Demo files have been downloaded to:"
    echo "  $CACHE_DIR/factscore/demos/"
    echo ""
    echo "You can now run OpenFactScore evaluations with:"
    echo "  bash scripts/run_local.sh --component geval"
    echo ""
else
    echo "❌ FAILED!"
    echo "======================================================================"
    echo ""
    echo "The download script encountered an error."
    echo "Please check the output above for details."
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check your internet connection"
    echo "  2. Ensure you have write access to $CACHE_DIR"
    echo "  3. Try running manually: python3 download_factscore_demos.py"
    echo ""
    exit 1
fi

