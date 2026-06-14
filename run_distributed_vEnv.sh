#!/usr/bin/env bash
# Launches train.py with torchrun (multi-GPU) or python (CPU fallback).
# Override: USE_GPU=false bash run_distributed.sh --epochs 5
# This is to run on my local machine with venv activated for python 3.12.

PYTHON="C:/Users/nyssa/dev/tafe/DataProcessingAT2/.venv/Scripts/python"

GPU_COUNT=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)

if [ "${USE_GPU}" = "false" ]; then
    GPU_COUNT=0
fi

echo "Detected GPUs: $GPU_COUNT"

if [ "$GPU_COUNT" -gt 0 ]; then
    echo "Launching with torchrun on $GPU_COUNT GPU(s)..."
    torchrun --nproc_per_node="$GPU_COUNT" train.py "$@"
else
    echo "No GPUs detected (or USE_GPU=false). Running on CPU..."
    "$PYTHON" train.py "$@"
fi
