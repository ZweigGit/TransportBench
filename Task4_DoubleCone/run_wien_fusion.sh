#!/usr/bin/env bash
# Golden-protocol launcher for wien_fusion_deeponet: train + eval.
# Usage: run_wien_fusion.sh [seed] [save_dir_suffix]
set -euo pipefail
cd "$(dirname "$0")"
PY=/c/Users/86177/Anaconda3/envs/pytorch/python.exe
SEED="${1:-42}"
DIR="output/wien_fusion_deeponet${2:-}"
T4_SAVE_DIR="$DIR" "$PY" train.py --model wien_fusion_deeponet --seed "$SEED"
"$PY" eval.py --model wien_fusion_deeponet --output_dir "$DIR" \
    --checkpoint "$DIR/best_model.pth"
