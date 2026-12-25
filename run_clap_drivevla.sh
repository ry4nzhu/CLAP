#!/usr/bin/env bash
#
# CLAP on DriveVLA-W0: train Prompt B (Stage 2; Stage 1 is off for DriveVLA)
# and the unconstrained suffix baseline for each roadblock, then evaluate base /
# CLAP / suffix on the roadblock's held-out test frames.
#
# Usage:
#   bash run_clap_drivevla.sh 19316                # one roadblock
#   bash run_clap_drivevla.sh all                  # all 42 roadblocks in drivevla/labels/
#   bash run_clap_drivevla.sh 19316 -- --s2-epochs 5   # extra flags after "--" override the recipe
#
# Required environment:
#   OPENSCENE_DATA_ROOT  NAVSIM dataset root (navsim_logs/, sensor_blobs/, maps/)
#   DRIVEVLA_ROOT        DriveVLA-W0 checkout with its weights (see README.md)
# Optional:
#   PYTHON_BIN (python), OUTPUT_DIR (./results_drivevla), SEED (2048), CUDA_VISIBLE_DEVICES
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

for v in OPENSCENE_DATA_ROOT DRIVEVLA_ROOT; do
    if [ -z "${!v:-}" ]; then echo "error: set $v (see README.md)" >&2; exit 1; fi
done
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$ROOT/navsim_exp}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/results_drivevla}"
SEED="${SEED:-2048}"
LABELS=drivevla/labels

RBS=(); EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --) shift; EXTRA=("$@"); break ;;
        all) RBS+=($(ls $LABELS | sed 's/\.json$//')) ;;
        *) RBS+=("$1") ;;
    esac
    shift
done
[ ${#RBS[@]} -gt 0 ] || { sed -n 2,16p "$0"; exit 1; }

mkdir -p "$OUTPUT_DIR"
for RB in "${RBS[@]}"; do
    [ -f "$LABELS/$RB.json" ] || { echo "error: no $LABELS/$RB.json" >&2; exit 1; }
    echo "=== roadblock $RB  (Prompt B 5, seed $SEED) ==="
    STAMP="$(mktemp)"
    "$PYTHON_BIN" -m clap.comprehensive_eval \
        --roadblock-id "$RB" \
        --backbone drivevla --drivevla-keep-positions \
        --data-root "$OPENSCENE_DATA_ROOT" \
        --auto-label-dir "$LABELS" \
        --baseline-ade-dir drivevla/baseline_ade_cache \
        --label-method percentile --ade-percentile 70 --ade-threshold 1.5 \
        --seg-base-method threshold --seg-min-len 3 --seg-gap-fill 2 \
        --min-hard 2 --min-normal 3 --max-train-routes 3 --max-train-frames 50 \
        --s1-epochs 0 --s1-prompt-len 0 \
        --s2-epochs 50 --s2-prompt-len 5 --s2-lr 1e-3 \
        --s2-no-dir --s2-lambda-reg 1.0 --s2-reg-mode traj \
        --s2-grad-clip 1.0 --s2-suffix-reg 1e-4 --s2-no-val-restore \
        --val-split 0.2 \
        --seed "$SEED" \
        --device cuda \
        --output-dir "$OUTPUT_DIR" \
        "${EXTRA[@]}"
    # comprehensive_eval logs a failed roadblock and exits 0; fail loudly here.
    if [ -z "$(find "$OUTPUT_DIR" -path "*/$RB/result.json" -newer "$STAMP" 2>/dev/null)" ]; then
        rm -f "$STAMP"; echo "error: roadblock $RB produced no result.json (see the log above)" >&2; exit 1
    fi
    rm -f "$STAMP"
done
