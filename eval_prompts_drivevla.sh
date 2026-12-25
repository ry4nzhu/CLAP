#!/usr/bin/env bash
#
# Evaluate the trained DriveVLA prompts (drivevla/prompts/<rb>.pt: Prompt B and
# the suffix baseline) on each roadblock's held-out test frames, with no
# training.  To retrain the prompts instead, use run_clap_drivevla.sh.
#
# Usage:
#   bash eval_prompts_drivevla.sh all              # all 42 roadblocks
#   bash eval_prompts_drivevla.sh 19316 50413      # selected roadblocks
#   python aggregate.py results_prompts_drivevla   # summary table
#
# Required environment:
#   OPENSCENE_DATA_ROOT  NAVSIM dataset root (navsim_logs/, sensor_blobs/, maps/)
#   DRIVEVLA_ROOT        DriveVLA-W0 checkout with its weights (see README.md)
# Optional:
#   PYTHON_BIN (python), OUTPUT_DIR (./results_prompts_drivevla), SEED (2048), CUDA_VISIBLE_DEVICES
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

for v in OPENSCENE_DATA_ROOT DRIVEVLA_ROOT; do
    if [ -z "${!v:-}" ]; then echo "error: set $v (see README.md)" >&2; exit 1; fi
done
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RBS=()
for a in "$@"; do
    if [ "$a" = all ]; then RBS+=($(ls drivevla/prompts | sed 's/\.pt$//')); else RBS+=("$a"); fi
done
[ ${#RBS[@]} -gt 0 ] || { sed -n 2,16p "$0"; exit 1; }

"${PYTHON_BIN:-python}" -m clap.eval_prompts "${RBS[@]}" \
    --backbone drivevla \
    --prompts-dir drivevla/prompts \
    --labels-dir drivevla/labels \
    --output-dir "${OUTPUT_DIR:-$ROOT/results_prompts_drivevla}" \
    --data-root "$OPENSCENE_DATA_ROOT" \
    --seed "${SEED:-2048}"
