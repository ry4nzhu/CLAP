"""
comprehensive_eval.py — Multi-roadblock CLAP evaluation pipeline (entrypoint).

For each roadblock in the trainval set that also has a test split:
  1. Load trainval tokens → compute baseline ADE → auto-label hard/normal
  2. Stage 1: train Prompt A (contrastive)
  3. Stage 2: train Prompt B (planning)
  4. Evaluate CLAP (PA+PB) on held-out test tokens
  5. Baseline: unconstrained suffix (same k, same epochs) on same split
  6. Save per-roadblock JSON + aggregate CSV

The agent is loaded ONCE and reused across all roadblocks for efficiency.

Usage:
    # Evaluate all roadblocks with test overlap (up to --max-roadblocks):
    python clap/comprehensive_eval.py --all-roadblocks

    # Evaluate a single roadblock:
    python clap/comprehensive_eval.py --roadblock-id 14541

    # SLURM array: set SLURM_ARRAY_TASK_ID to roadblock list index
    python clap/comprehensive_eval.py --slurm-array
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

# Block SIGTERM before any import starts threads (torch / OpenMP); otherwise the
# kernel can deliver it to one of those threads and _log_sigterm_sender never
# sees it.  Only when run as a script, so importing this module changes nothing.
if __name__ == "__main__":
    import signal as _signal
    _signal.pthread_sigmask(_signal.SIG_BLOCK, {_signal.SIGTERM})

import pytorch_lightning as pl
pl.seed_everything(2048, verbose=False)

# ── Environment defaults ───────────────────────────────────────────────────────
os.environ.setdefault("OPENSCENE_DATA_ROOT",
                      "navsim_workspace/dataset")
os.environ.setdefault("NUPLAN_MAP_VERSION",  "nuplan-maps-v1.0")
os.environ.setdefault("NUPLAN_MAPS_ROOT",
                      "navsim_workspace/dataset/maps")
os.environ.setdefault("NAVSIM_EXP_ROOT",
                      "navsim_workspace/exp")
os.environ.setdefault("METRIC_CACHE_PATH",
                      "navsim_workspace/exp/metric_cache")

PROJECT_ROOT = Path(__file__).parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clap.data_utils import _set_seed
from clap.explicit_notice import NOTICE_PRESETS
from clap.roadblock_runner import process_roadblock
from clap.viz import write_aggregate_summary


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Comprehensive multi-roadblock CLAP evaluation"
    )

    # Roadblock selection
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--roadblock-id",   type=str,
                     help="Evaluate a single roadblock.")
    grp.add_argument("--all-roadblocks", action="store_true",
                     help="Evaluate all roadblocks with trainval+test coverage.")
    grp.add_argument("--slurm-array",    action="store_true",
                     help="Pick roadblock by SLURM_ARRAY_TASK_ID env var.")

    # Data
    p.add_argument("--trainval-json",    default=None)
    p.add_argument("--test-json",        default=None)
    p.add_argument("--data-root",        default=None)
    p.add_argument("--scenario-idx",     type=int, default=0)
    p.add_argument("--start-roadblock",  type=int, default=0)
    p.add_argument("--max-roadblocks",   type=int, default=None)

    # Auto-labelling
    p.add_argument("--label-method",   default="percentile",
                   choices=["threshold", "percentile", "kmeans", "segment"])
    p.add_argument("--ade-threshold",  type=float, default=1.5)
    p.add_argument("--ade-percentile", type=float, default=70.0)
    p.add_argument("--min-hard",       type=int,   default=3)
    p.add_argument("--min-normal",     type=int,   default=3)

    # Training-set size limits
    p.add_argument("--max-train-routes", type=int, default=None)
    p.add_argument("--max-train-frames", type=int, default=None)
    p.add_argument("--geo-train-selection", action="store_true", default=True)
    p.add_argument("--no-geo-train-selection", dest="geo_train_selection",
                   action="store_false")

    # Segment-method options
    p.add_argument("--seg-base-method", default="threshold",
                   choices=["threshold", "percentile"])
    p.add_argument("--seg-min-len",  type=int, default=3)
    p.add_argument("--seg-gap-fill", type=int, default=2)

    # Model paths
    p.add_argument("--vlm-path",
                   default="checkpoints/"
                           "ReCogDrive_VLM_2B/ReCogDrive_VLM_2B")
    p.add_argument("--checkpoint",
                   default="checkpoints/"
                           "Diffusion_Planner_2B/Diffusion_Planner_2B/"
                           "Diffusion_Planner_For_2B.ckpt")

    # Stage 1
    p.add_argument("--s1-epochs",      type=int,   default=50)
    p.add_argument("--s1-lr",          type=float, default=1e-3)
    p.add_argument("--s1-prompt-len",  type=int,   default=10)
    p.add_argument("--s1-temperature", type=float, default=0.07)
    p.add_argument("--s1-layer",       type=int,   default=0)
    # Exact full-batch SupCon regardless of dataset size (the trainer
    # otherwise switches to per-anchor mode above 50 frames).
    p.add_argument("--s1-full-batch",  action="store_true")
    p.add_argument("--s1-grad-cache",  action="store_true",
                   help="exact full-batch SupCon gradient with one frame in memory (two passes)")
    p.add_argument("--s1-pool", default="auto",
                   choices=["auto", "vis_all", "vis_last", "inst_last", "inst_all"],
                   help="AlpaMayo only: Stage 1 / d* pooling positions "
                        "(auto = Prompt A positions).")
    p.add_argument("--s1-layer-ablation", nargs="+", type=int, default=None,
                   metavar="L",
                   help="Run Stage 1 with each of these LLM extract_layer values "
                        "and compare CLAP performance. Replaces the standard single-"
                        "layer run; results saved under <rb_out>/s1_layer_ablation/.")

    # Stage 2
    p.add_argument("--s2-epochs",     type=int,   default=100)
    p.add_argument("--s2-lr",         type=float, default=1e-3)
    p.add_argument("--s2-prompt-len", type=int,   default=10)
    p.add_argument("--s2-lambda-dir", type=float, default=0.1)
    p.add_argument("--s2-lambda-reg", type=float, default=0.1)
    p.add_argument("--s2-no-dir", action="store_true")
    p.add_argument("--s2-no-reg", action="store_true")

    # Ablations
    p.add_argument("--no-stage1", action="store_true",
                   help="Skip Stage 1 entirely.  Prompt A is length 0, d* is "
                        "not computed, and Stage 2 implicitly drops L_dir "
                        "(L_plan + λ₂·L_reg only).")
    p.add_argument("--random-d-star", action="store_true",
                   help="Run Stage 1 normally but replace the SVD-derived d* "
                        "with a fresh unit-norm random vector (seeded by "
                        "args.seed) before Stage 2 begins.")
    # Optional gradient clipping + L2 reg on the trainable prompts (Prompt B
    # and the suffix baseline); off by default.
    p.add_argument("--s2-grad-clip",  type=float, default=None)
    p.add_argument("--s2-train-pa", action="store_true",
                   help="Keep the Stage 1 Prompt A trainable in Stage 2 (joint A+B fine-tuning).")
    p.add_argument("--s2-pa-lr", type=float, default=None,
                   help="Prompt A lr when --s2-train-pa (default: --s2-lr).")
    p.add_argument("--s2-suffix-reg", type=float, default=0.0)
    # L_reg form: hidden = ||h(A,B)-h(A)||^2 in the pooled hidden-state
    # space; traj = ADE(pred_traj(A,B), pred_traj(A)) in trajectory space.
    p.add_argument("--s2-reg-mode", default="hidden",
                   choices=["hidden", "traj"],
                   help="L_reg formulation for normal frames (default hidden).")
    p.add_argument("--s2-grad-agg", default="group_mean", choices=["group_mean", "sample_mean"],
                   help="Combine per-sample Prompt B gradients as per-group means "
                        "(default) or one mean over all samples.")
    p.add_argument("--s1-reuse-dir", default=None,
                   help="Results dir (<dir>/<rb>/stage1/{prompt_a_epoch*.pt,d_star.pt}) "
                        "to reuse Prompt A and d* from instead of training Stage 1.")
    p.add_argument("--s2-plan-objective", default="ade", choices=["ade", "grpo"],
                   help="Hard-frame planning objective in Stage 2 (default ade).")
    p.add_argument("--s2-grpo-group",    type=int,   default=8,
                   help="Trajectories sampled per hard frame for GRPO.")
    p.add_argument("--s2-grpo-gamma",    type=float, default=0.6,
                   help="Per-denoising-step discount on the GRPO log-prob.")
    p.add_argument("--s2-grpo-ade-coef", type=float, default=0.1,
                   help="Weight of the GT-ADE anchor added to the GRPO loss.")
    p.add_argument("--s2-grpo-reward",   default="pdms", choices=["pdms", "safety"],
                   help="GRPO reward: full PDMS or safety-only NC·DAC·TTC.")
    p.add_argument("--s2-grpo-normal", action="store_true",
                   help="Also apply the GRPO objective to a random subset of normal frames each epoch.")
    p.add_argument("--s2-grpo-normal-per-epoch", type=int, default=8,
                   help="Normal frames per epoch that get the GRPO objective (with --s2-grpo-normal).")
    p.add_argument("--s2-normal-plan-coef", type=float, default=0.0,
                   help="Weight of the ADE L_plan on normal frames (0 = hard frames only, as in CLAP).")
    p.add_argument("--s2-normal-progress-coef", type=float, default=0.0,
                   help="One-sided progress-shortfall penalty on normal frames (needs --s2-normal-plan-coef > 0).")
    p.add_argument("--s2-anchor-coef", type=float, default=0.0,
                   help="Weight of the anchor term: ADE between the prompted and the un-prompted "
                        "trajectory on the label cache's anchor_trainval_tokens (0 = off).")
    p.add_argument("--s2-anchor-per-epoch", type=int, default=0,
                   help="Anchors sampled per Stage 2 epoch (0 = all).")
    p.add_argument("--s2-safety-coef", type=float, default=0.0,
                   help="Weight of the differentiable PDMS-safety surrogate (safety_loss.py) on every "
                        "training frame; also added (same weight) to the validation restore metric.")
    p.add_argument("--s2-safety-spec", default="",
                   help="Safety objective overrides (safety_loss.DEFAULT_SPEC), e.g. "
                        "'ttc_mode=grad,w_ttc=1,col_margin=0.3,ref=none'.")
    p.add_argument("--s2-prompt-init-std", type=float, default=None,
                   help="Init std of Prompt B only (default: --prompt-init-std, else 0.01).")
    p.add_argument("--s2-select", default="val", choices=["val", "pdms_gate", "train_loss"],
                   help="Prompt B selection: best val ADE (val), best PDMS on train-hard + val "
                        "frames with the un-prompted model as a fallback candidate "
                        "(pdms_gate), or lowest training L_plan (train_loss).")
    p.add_argument("--s2-select-every", type=int, default=5,
                   help="Epochs between PDMS selection evaluations (with --s2-select pdms_gate).")
    p.add_argument("--prompt-init-std", type=float, default=None,
                   help="Init std of Prompt A and Prompt B (default 0.01).")
    p.add_argument("--baseline-from-dir", default=None,
                   help="Reuse <dir>/<rb>/baseline_best_suffix.pt instead of training the suffix baseline.")
    p.add_argument("--s2-no-val-restore", action="store_true",
                   help="Skip the best-val Prompt B restore at the end of "
                        "Stage 2.  Keeps the PB from the FINAL epoch instead "
                        "of rolling back to the epoch with the lowest val ADE.")

    p.add_argument("--drivevla-inject-layer", type=int, default=0,
                   help="DriveVLA only: VLM layer whose input receives the CLAP prompt "
                        "(0 = input embeddings).  Layers below it never see the prompt.")
    p.add_argument("--drivevla-keep-positions", action="store_true",
                   help="DriveVLA only: the prompt shares the last visual token's position, so "
                        "inserting it does not shift the positions of the tokens after it.")
    p.add_argument("--alpamayo-grad-dstar", action="store_true",
                   help="AlpaMayo only: no Prompt A; d* is the negative mean hard-frame "
                        "planning gradient at the output of layer --s1-layer, with the "
                        "top normal-frame gradient directions projected out.")
    p.add_argument("--alpamayo-grad-subspace", type=int, default=0,
                   help="With --alpamayo-grad-dstar: use the top-K hard-gradient subspace; "
                        "L_dir then penalises the fraction of a hard frame's representation "
                        "change outside it.")
    p.add_argument("--alpamayo-skip-stage1", action="store_true",
                   help="AlpaMayo only: skip Stage 1 SupCon and compute d* "
                        "from un-prompted layer-0 vis_all reps.")
    # Stage 2 representation pooling (AlpaMayo only).  'auto' uses the
    # backbone-defined positions.  'inst_last' / 'inst_all' pool at the
    # instruction tokens after the prompts, which causally see PA+PB.
    # 'vis_all' / 'vis_last' pool at <image_pad> positions, which precede
    # the prompts in the [visual] [PA] [PB] [instruction] layout and so
    # do not see them.
    p.add_argument("--alpamayo-rep-pool", default="auto",
                   choices=["auto", "vis_all", "vis_last", "inst_last", "inst_all"],
                   help="AlpaMayo only: which positions Stage-2 representation "
                        "extractor pools over for L_dir / L_reg.")
    # Rain-augmentation: when set + the rb has a matching
    # ``<root>/roadblock_<rb_id>/rain/resized/`` directory, tokens with the
    # ``__rain`` suffix in the auto-label cache are loaded as the base
    # token's scene with cam_f0's CURRENT frame replaced by the rain edit.
    p.add_argument("--alpamayo-rain-aug-root", default=None,
                   help="AlpaMayo only: root dir of rain-edit images "
                        "(e.g. navsim_rain_edits). "
                        "Enables runtime cam_f0 substitution for ``__rain`` tokens.")
    p.add_argument("--val-split",     type=float, default=0.2)
    p.add_argument("--val-hard-stratified", action="store_true",
                   help="Stratify train/val so val contains both hard and "
                        "normal tokens, and restore Prompt B on val_hard_ade "
                        "instead of val_ade. Default off: val = normals only, "
                        "restore on val_ade.")

    # Selective CLAP
    p.add_argument("--selective-clap", action="store_true")
    p.add_argument("--selective-clap-radius", type=float, default=30.0)

    # Ablation / debug
    p.add_argument("--eval-pa-only", action="store_true")
    p.add_argument("--taxonomy-dir", default=None)

    # Pre-computed baseline ADE cache
    p.add_argument("--baseline-ade-dir", default=None,
                   help="Directory with <roadblock_id>_{trainval,test}.json ADE caches.")

    # Pre-computed auto-label cache
    p.add_argument("--auto-label-dir", default=None,
                   help="Directory with <roadblock_id>.json auto-label caches "
                        "(e.g. labels/). When provided, skips "
                        "route selection, ADE lookup, and auto_label — only "
                        "Stage 1/2 training runs.")

    # Baseline suffix cache
    p.add_argument("--baseline-suffix-dir", default=None,
                   help="Directory to save/load cached baseline suffix tensors "
                        "(<roadblock_id>.pt). First run trains and caches; "
                        "subsequent runs load from cache, skipping baseline training.")

    # Explicit notice baseline
    p.add_argument("--explicit-notice-text", default=None,
                   help="Append this explicit notice to the end of ReCogDrive's "
                        "text input and evaluate it as a baseline.")
    p.add_argument("--explicit-notice-preset", default=None,
                   choices=sorted(NOTICE_PRESETS),
                   help="Named explicit notice baseline to append to the text input.")

    # Output
    p.add_argument("--output-dir", default="clap/comprehensive_results")
    p.add_argument("--device",     default="cuda")
    p.add_argument("--seed",       type=int, default=42)

    # Backbone selection
    p.add_argument("--backbone", default="recogdrive",
                   choices=["recogdrive", "drivevla", "alpamayo"],
                   help="VLM backbone family (default: recogdrive)")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def _reserve_gpu_memory() -> None:
    """CLAP_RESERVE_GB=<n>: on a shared GPU, other jobs grab the memory this
    process frees between frames (the trainers call torch.cuda.empty_cache()
    after nearly every forward), so a later peak OOMs.  Reserve n GB in the
    caching allocator up front and make empty_cache a no-op so it stays ours."""
    import torch
    gb = float(os.environ.get("CLAP_RESERVE_GB", "0") or 0)
    if gb <= 0 or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache = lambda: None
    buf = torch.empty(int(gb * 2**30), dtype=torch.uint8, device="cuda")
    del buf   # returned to PyTorch's cache, not to the driver
    print(f"Reserved {gb:.0f} GB in the CUDA caching allocator (empty_cache disabled)")


def _log_sigterm_sender() -> None:
    """Jobs on the shared machine are being SIGTERMed by something other than
    keep_gpu_free.py.  Record who sends the signal (pid / uid) before exiting."""
    import signal
    import threading
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})   # already blocked at import time

    def _wait():
        info = signal.sigwaitinfo({signal.SIGTERM})
        try:
            sender = open(f"/proc/{info.si_pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()[:200]
        except OSError:
            sender = "?"
        print(f"\n[SIGTERM] received from pid {info.si_pid} uid {info.si_uid}: {sender}", flush=True)
        os._exit(143)

    threading.Thread(target=_wait, daemon=True).start()


def main() -> None:
    args = parse_args()
    _log_sigterm_sender()
    _reserve_gpu_memory()
    _set_seed(args.seed, args.device)

    data_root     = args.data_root or os.environ["OPENSCENE_DATA_ROOT"]
    trainval_json = args.trainval_json or str(PROJECT_ROOT / "roadblocks_scenarios_trainval.json")
    test_json     = args.test_json     or str(PROJECT_ROOT / "roadblocks_scenarios_test.json")

    # Build roadblock list
    with open(trainval_json) as f: tv_all = json.load(f)
    with open(test_json)     as f: ts_all = json.load(f)
    both = sorted(set(tv_all.keys()) & set(ts_all.keys()))
    print(f"Roadblocks with trainval+test coverage: {len(both)}")

    if args.roadblock_id:
        roadblocks: List[str] = [args.roadblock_id]
    elif args.slurm_array:
        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        if task_id >= len(both):
            print(f"SLURM_ARRAY_TASK_ID={task_id} out of range ({len(both)}). Exiting.")
            sys.exit(0)
        roadblocks = [both[task_id]]
        print(f"SLURM array task {task_id} → roadblock {roadblocks[0]}")
    else:
        start = args.start_roadblock
        end   = start + args.max_roadblocks if args.max_roadblocks else len(both)
        roadblocks = both[start:end]
        print(f"Processing {len(roadblocks)} roadblocks "
              f"(index {start}–{start+len(roadblocks)-1}"
              + (f", max={args.max_roadblocks}" if args.max_roadblocks else "") + ")")

    # Output directory
    ts       = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.output_dir) / ts
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"Output root: {out_root}")
    with open(out_root / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # Load backbone once (wraps the agent + VLM; freezes params; patches
    # forward if required). ``backbone.agent`` is the agent handle used by
    # the eval / baseline paths.
    print(f"\n── Loading backbone ({args.backbone}) ────────────────────")
    from clap.backbones import build_backbone

    backbone_kwargs = {"device": args.device, "load_agent": True}
    if args.backbone == "recogdrive":
        backbone_kwargs.update(
            vlm_path=args.vlm_path,
            checkpoint_path=args.checkpoint,
        )
    backbone = build_backbone(args.backbone, **backbone_kwargs)
    # Eagerly apply any monkey-patches so direct agent.forward(..., suffix)
    # calls in eval_ade / run_baseline work before compute_planning_ade runs.
    backbone.prepare_for_training()
    if args.backbone == "drivevla":
        backbone.model._clap_inject_layer = args.drivevla_inject_layer
        backbone.model._clap_keep_positions = args.drivevla_keep_positions
    agent = backbone.agent
    print("  Backbone initialized.")

    # Process roadblocks
    all_results, skipped = [], []
    for i, rb_id in enumerate(roadblocks):
        print(f"\n[{i+1}/{len(roadblocks)}] roadblock {rb_id}")
        t0 = time.time()
        try:
            result = process_roadblock(
                roadblock_id=rb_id,
                backbone=backbone,
                args=args,
                trainval_json=trainval_json,
                test_json=test_json,
                data_root=data_root,
                out_root=out_root,
            )
        except Exception as exc:
            import traceback
            print(f"  ERROR in roadblock {rb_id}: {exc}")
            traceback.print_exc()
            result = {"roadblock_id": rb_id, "skipped": f"exception: {exc}"}

        elapsed = time.time() - t0
        if result is None or "skipped" in result:
            skipped.append(rb_id)
            print(f"  Skipped in {elapsed:.0f}s")
        else:
            all_results.append(result)
            print(f"  Done in {elapsed:.0f}s")

    # Aggregate summary
    print(f"\n{'='*70}")
    print(f"Processed: {len(all_results)} roadblocks  |  Skipped: {len(skipped)}")

    std_results      = [r for r in all_results if "aggregate" in r]
    ablation_results = [r for r in all_results if "aggregate" not in r]
    if ablation_results:
        print("  Layer-ablation roadblocks (see s1_layer_ablation/ subdirs): "
              + ", ".join(str(r.get("roadblock_id", "?")) for r in ablation_results))

    if std_results:
        write_aggregate_summary(std_results, out_root)

    print("\nComprehensive evaluation complete.")


if __name__ == "__main__":
    main()
