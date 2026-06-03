#!/bin/bash
# =============================================================================
# Loss Analysis Tool — Model Download
# =============================================================================
set -e

HF_CACHE="${HF_CACHE:-/home/curtburk/.cache/huggingface}"

echo ""
echo "=============================================="
echo "  Loss Analysis Tool — Model Download"
echo "=============================================="
echo ""
echo "  Cache dir: $HF_CACHE"
echo ""

# Check for huggingface-cli
if ! command -v huggingface-cli &>/dev/null; then
    echo "  Installing huggingface_hub..."
    pip install -q huggingface_hub
fi

echo "  Downloading Qwen3.6-35B-A3B (main model)..."
huggingface-cli download Qwen/Qwen3.6-35B-A3B --cache-dir "$HF_CACHE"

echo ""
echo "  Downloading Qwen3.6-35B-A3B-DFlash (speculative draft model)..."
huggingface-cli download z-lab/Qwen3.6-35B-A3B-DFlash --cache-dir "$HF_CACHE"

echo ""
echo "=============================================="
echo "  Downloads complete."
echo "=============================================="
echo ""
