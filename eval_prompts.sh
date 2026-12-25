#!/usr/bin/env bash
#
# Evaluate the paper's trained prompts (prompts/<rb>.pt: Prompt A, Prompt B and
# the suffix baseline) on each roadblock's held-out test frames.  No training:
# this reproduces the paper's per-roadblock numbers in minutes per roadblock.
# To retrain the prompts from scratch instead, use run_clap.sh.
#
# Usage:
#   bash eval_prompts.sh all               # all 42 roadblocks
#   bash eval_prompts.sh 14541 19086       # selected roadblocks
#   python aggregate.py results_prompts    # summary table
#
# Required environment:
#   OPENSCENE_DATA_ROOT  NAVSIM dataset root (navsim_logs/, sensor_blobs/, maps/)
#   VLM_PATH             ReCogDrive VLM directory (ReCogDrive_VLM_2B)
#   CKPT                 diffusion planner checkpoint (Diffusion_Planner_For_2B.ckpt)
# Optional:
#   PYTHON_BIN (python), OUTPUT_DIR (./results_prompts), SEED (2048), CUDA_VISIBLE_DEVICES
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

for v in OPENSCENE_DATA_ROOT VLM_PATH CKPT; do
    if [ -z "${!v:-}" ]; then echo "error: set $v (see README.md)" >&2; exit 1; fi
done
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$ROOT/navsim_exp}"
export METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-$NAVSIM_EXP_ROOT/metric_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RBS=()
for a in "$@"; do
    if [ "$a" = all ]; then RBS+=($(ls prompts | sed 's/\.pt$//')); else RBS+=("$a"); fi
done
[ ${#RBS[@]} -gt 0 ] || { sed -n 2,18p "$0"; exit 1; }

"${PYTHON_BIN:-python}" -m clap.eval_prompts "${RBS[@]}" \
    --prompts-dir prompts \
    --labels-dir labels \
    --output-dir "${OUTPUT_DIR:-$ROOT/results_prompts}" \
    --vlm-path "$VLM_PATH" \
    --checkpoint "$CKPT" \
    --data-root "$OPENSCENE_DATA_ROOT" \
    --seed "${SEED:-2048}"
