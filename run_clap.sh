#!/usr/bin/env bash
#
# CLAP on ReCogDrive: train Prompt A (Stage 1) and Prompt B (Stage 2) plus the
# unconstrained suffix baseline for each roadblock, then evaluate base / CLAP /
# suffix on the roadblock's held-out test frames.
#
# Usage:
#   bash run_clap.sh 14541                 # one roadblock
#   bash run_clap.sh 14541 19086 50149     # several, one after another
#   bash run_clap.sh all                   # all 42 roadblocks in labels/
#   bash run_clap.sh 14541 -- --s2-epochs 5    # extra flags after "--" override the recipe
#
# Required environment:
#   OPENSCENE_DATA_ROOT  NAVSIM dataset root (navsim_logs/, sensor_blobs/, maps/)
#   VLM_PATH             ReCogDrive VLM directory (ReCogDrive_VLM_2B)
#   CKPT                 diffusion planner checkpoint (Diffusion_Planner_For_2B.ckpt)
# Optional:
#   PYTHON_BIN (python), OUTPUT_DIR (./results), SEED (2048), CUDA_VISIBLE_DEVICES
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

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/results}"
SEED="${SEED:-2048}"

RBS=(); EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --) shift; EXTRA=("$@"); break ;;
        all) RBS+=($(ls labels | sed 's/\.json$//')) ;;
        *) RBS+=("$1") ;;
    esac
    shift
done
[ ${#RBS[@]} -gt 0 ] || { sed -n 2,18p "$0"; exit 1; }

# Prompt A / B lengths: 50 / 50 except the 7 roadblocks listed in
# configs/prompt_lengths.json with shorter prompts.
plen() {
    "$PYTHON_BIN" -c "import json,sys; d=json.load(open('configs/prompt_lengths.json'))[sys.argv[1]]; print(d['prompt_a'], d['prompt_b'])" "$1"
}

mkdir -p "$OUTPUT_DIR"
for RB in "${RBS[@]}"; do
    [ -f "labels/$RB.json" ] || { echo "error: no labels/$RB.json" >&2; exit 1; }
    read -r PA PB < <(plen "$RB")
    echo "=== roadblock $RB  (Prompt A $PA, Prompt B $PB, seed $SEED) ==="
    STAMP="$(mktemp)"
    # Recipe of the paper (Sec. 4).  --s2-grad-agg sample_mean and
    # --s2-no-val-restore select the paper's Stage 2: gradients averaged over
    # all samples, and Prompt B kept from the final epoch.
    "$PYTHON_BIN" -m clap.comprehensive_eval \
        --roadblock-id "$RB" \
        --backbone recogdrive \
        --vlm-path "$VLM_PATH" \
        --checkpoint "$CKPT" \
        --data-root "$OPENSCENE_DATA_ROOT" \
        --auto-label-dir labels \
        --baseline-ade-dir baseline_ade_cache_recogdrive \
        --label-method segment --seg-base-method threshold --ade-threshold 1.5 \
        --seg-min-len 3 --seg-gap-fill 2 --min-hard 3 --min-normal 3 \
        --max-train-routes 3 --max-train-frames 50 \
        --s1-epochs 50 --s1-lr 1e-3 --s1-prompt-len "$PA" --s1-temperature 0.07 --s1-layer 0 \
        --s2-epochs 100 --s2-lr 1e-3 --s2-prompt-len "$PB" \
        --s2-lambda-dir 0.1 --s2-lambda-reg 0.1 \
        --s2-grad-agg sample_mean --s2-no-val-restore \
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
