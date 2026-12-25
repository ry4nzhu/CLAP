"""
roadblock_runner.py — Per-roadblock CLAP pipeline and layer ablation.

Functions
---------
process_roadblock      Full Stage-1 → Stage-2 → eval pipeline for one roadblock.
_run_s1_layer_ablation Run the pipeline for each of several LLM extract_layer
                       values and compare performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clap.data_utils import (
    _build_features,
    _get_ego_poses,
    _load_cached_ade,
    _select_train_tokens,
    _select_train_tokens_geo,
    _set_seed,
)
from clap.explicit_notice import resolve_notice_text
from clap.stages import (
    eval_ade,
    eval_selective_clap,
    run_baseline,
    run_stage1,
    run_stage2,
)
from clap.viz import plot_roadblock_results

# Keys that must match between the cached config and the current run
_LABEL_SNAPSHOT_KEYS = [
    "label_method", "ade_threshold", "ade_percentile",
    "min_hard", "min_normal",
    "seg_base_method", "seg_min_len", "seg_gap_fill",
    "max_train_routes", "max_train_frames", "geo_train_selection",
    "seed",
]


def _load_cached_auto_label(
    auto_label_dir: Optional[str],
    roadblock_id: str,
    args: argparse.Namespace,
) -> Optional[Dict]:
    """
    Load pre-computed auto-label result from cache.

    Two on-disk layouts are supported:

    1. Flat layout (written by ``precompute_auto_label.py``)::

           {auto_label_dir}/{roadblock_id}.json

       Record schema: ``{tv_ordered, hard_tokens, normal_tokens, label_info,
       route_info, ade_scores, test_ordered, test_hard_tokens,
       test_ade_scores, config_snapshot, ...}``.

    2. Results layout (written by ``comprehensive_eval.py`` into
       ``results/<bucket>/<rb>/``)::

           {auto_label_dir}/{roadblock_id}/auto_label.json     # trainval only

       Only the **trainval** hard/normal split is reused from this file
       (it was derived from a particular backbone's baseline ADE).  Test
       tokens always flow from ``test_json`` and the backbone re-computes
       its own baseline ADE on them — cross-backbone test labels are
       intentionally not reused.

    Returns the full record dict on success, or None if:
    - ``--auto-label-dir`` was not set
    - No cache file exists under either layout
    """
    if not auto_label_dir:
        return None

    flat_file   = Path(auto_label_dir) / f"{roadblock_id}.json"
    nested_dir  = Path(auto_label_dir) / roadblock_id
    nested_al   = nested_dir / "auto_label.json"

    if flat_file.exists():
        with open(flat_file) as f:
            record = json.load(f)

        # Validate config snapshot (best-effort warning — still use cache).
        snap = record.get("config_snapshot", {})
        mismatches = []
        for key in _LABEL_SNAPSHOT_KEYS:
            arg_val  = getattr(args, key, None)
            snap_val = snap.get(key)
            if arg_val != snap_val:
                mismatches.append(f"{key}: cached={snap_val!r} vs current={arg_val!r}")
        if mismatches:
            print(f"  [auto_label cache] Config mismatch for {roadblock_id} "
                  f"— using cache anyway (re-run precompute_auto_label.py to update):")
            for m in mismatches:
                print(f"    {m}")

        return record

    if nested_al.exists():
        with open(nested_al) as f:
            al = json.load(f)

        # ``ade_scores`` preserves the original trainval token order.
        ade_scores = al.get("ade_scores", {}) or {}
        tv_ordered = list(ade_scores.keys()) or (
            list(al.get("hard", [])) + list(al.get("normal", []))
        )

        record: Dict = {
            "tv_ordered":    tv_ordered,
            "hard_tokens":   list(al.get("hard", [])),
            "normal_tokens": list(al.get("normal", [])),
            "label_info":    al.get("label_info", {}),
            "route_info":    al.get("route_info", {}),
            "ade_scores":    ade_scores,
        }
        print(f"  [auto_label] Results-layout cache: "
              f"{len(record['hard_tokens'])} trainval hard, "
              f"{len(record['normal_tokens'])} trainval normal "
              f"(from {nested_al}) — test labels will be recomputed")
        return record

    return None


# ── Baseline suffix cache ─────────────────────────────────────────────────────

_BASELINE_SNAPSHOT_KEYS = ("k", "s2_epochs", "s2_lr", "seed")


def _baseline_cache_path(baseline_suffix_dir: str, roadblock_id: str) -> Path:
    return Path(baseline_suffix_dir) / f"{roadblock_id}.pt"


def _train_ord_hash(train_ord: List[str]) -> str:
    return hashlib.md5("_".join(train_ord).encode()).hexdigest()[:10]


def _load_baseline_from_dir(args: argparse.Namespace, roadblock_id: str,
                            dtype: torch.dtype) -> Optional[torch.Tensor]:
    """--baseline-from-dir: reuse <dir>/<rb>/baseline_best_suffix.pt from an
    earlier run instead of retraining it."""
    src = getattr(args, "baseline_from_dir", None)
    if not src or not (Path(src) / str(roadblock_id) / "baseline_best_suffix.pt").exists():
        return None
    path = Path(src) / str(roadblock_id) / "baseline_best_suffix.pt"
    s = torch.load(path, map_location="cpu")["suffix_embedding"]
    if s.dim() == 2:
        s = s.unsqueeze(0)
    print(f"  Baseline suffix REUSED from {path}")
    return s.to(device=args.device, dtype=dtype)


def _load_cached_baseline_suffix(
    baseline_suffix_dir: Optional[str],
    roadblock_id: str,
    k: int,
    train_ord: List[str],
    args: argparse.Namespace,
    device: str,
) -> Optional[torch.Tensor]:
    """
    Load a cached baseline suffix tensor from disk.

    Returns the suffix [1, k, d_llm] on the target device if the cache exists
    and its config matches current args, otherwise None (caller recomputes).
    """
    if not baseline_suffix_dir:
        return None
    cache_file = _baseline_cache_path(baseline_suffix_dir, roadblock_id)
    if not cache_file.exists():
        return None

    data = torch.load(cache_file, map_location="cpu", weights_only=False)
    snap = data.get("config", {})

    mismatches = []
    current = {"k": k, "s2_epochs": args.s2_epochs,
                "s2_lr": args.s2_lr, "seed": args.seed}
    for key in _BASELINE_SNAPSHOT_KEYS:
        if snap.get(key) != current[key]:
            mismatches.append(f"{key}: cached={snap.get(key)!r} vs now={current[key]!r}")
    cur_hash = _train_ord_hash(train_ord)
    if snap.get("train_ord_hash") != cur_hash:
        mismatches.append("train_ord_hash mismatch (training tokens changed)")

    if mismatches:
        print(f"  [baseline cache] Config mismatch — recomputing:")
        for m in mismatches:
            print(f"    {m}")
        return None

    suffix = data["suffix_embedding"].to(device=device)
    print(f"  Loaded baseline suffix from cache ({cache_file.name})")
    return suffix


def _save_baseline_suffix_cache(
    baseline_suffix_dir: str,
    roadblock_id: str,
    suffix: torch.Tensor,
    k: int,
    train_ord: List[str],
    args: argparse.Namespace,
) -> None:
    """Save trained baseline suffix + config snapshot to disk."""
    Path(baseline_suffix_dir).mkdir(parents=True, exist_ok=True)
    cache_file = _baseline_cache_path(baseline_suffix_dir, roadblock_id)
    torch.save(
        {
            "suffix_embedding": suffix.cpu(),
            "roadblock_id":     roadblock_id,
            "computed_at":      datetime.now().isoformat(),
            "config": {
                "k":               k,
                "s2_epochs":       args.s2_epochs,
                "s2_lr":           args.s2_lr,
                "seed":            args.seed,
                "train_ord_hash":  _train_ord_hash(train_ord),
            },
        },
        cache_file,
    )
    print(f"  Saved baseline suffix cache: {cache_file}")


def _get_explicit_notice(args: argparse.Namespace) -> Optional[str]:
    """Resolve the optional explicit notice baseline text."""
    return resolve_notice_text(
        text=getattr(args, "explicit_notice_text", None),
        preset=getattr(args, "explicit_notice_preset", None),
    )


# ── Stage-1 layer ablation ────────────────────────────────────────────────────

def _run_s1_layer_ablation(
    layers:        List[int],
    backbone,
    hard_tokens:   List[str],
    normal_tokens: List[str],
    train_feats:   List[Dict],
    train_tgts_:   List[Dict],
    train_ord:     List[str],
    val_feats:     List[Dict],
    val_tgts_:     List[Dict],
    test_feats:    List[Dict],
    test_tgts:     List[Dict],
    test_ordered:  List[str],
    base_ade:      Dict[str, float],
    test_hard_set: set,
    data_root:     str,
    roadblock_id:  str,
    rb_out:        Path,
    args:          argparse.Namespace,
) -> Dict:
    """
    Run Stage 1 → Stage 2 → CLAP-eval for each value in ``layers`` and compare
    how the choice of LLM extract_layer affects performance.

    The baseline (full-embedding optimisation) is shared across all layers.
    Test features and base ADE scores are pre-computed by the caller.

    Outputs per-layer artefacts to ``rb_out/s1_layer_ablation/layer_{L}/``
    and writes ``ablation_summary.json`` to ``rb_out/s1_layer_ablation/``.
    """
    from clap.model import PromptA

    ablation_dir = rb_out / "s1_layer_ablation"
    ablation_dir.mkdir(exist_ok=True)

    def _mean(d: Dict, toks: List[str]) -> float:
        vals = [d[t] for t in toks if t in d]
        return float(np.mean(vals)) if vals else float("nan")

    hard_toks = [t for t in test_ordered if t in test_hard_set]
    norm_toks = [t for t in test_ordered if t not in test_hard_set]

    # Agent handle (for run_baseline, eval_ade, etc.)
    agent = backbone.agent

    # Shared baseline (does not depend on s1_layer)
    k = args.s1_prompt_len + args.s2_prompt_len
    _bl_suffix_dir = getattr(args, "baseline_suffix_dir", None)
    best_bl_suffix = _load_cached_baseline_suffix(
        _bl_suffix_dir, roadblock_id, k, train_ord, args, args.device
    )
    if best_bl_suffix is None:
        best_bl_suffix = _load_baseline_from_dir(args, roadblock_id, backbone.model_dtype)
    if best_bl_suffix is None:
        print(f"  [Ablation] Baseline full-embedding training (k={k}, {args.s2_epochs} epochs)…")
        best_bl_suffix = run_baseline(
            backbone=backbone, k=k,
            train_features=train_feats, train_targets=train_tgts_,
            epochs=args.s2_epochs, lr=args.s2_lr, device=args.device,
            grad_clip=getattr(args, "s2_grad_clip", None),
            suffix_reg=getattr(args, "s2_suffix_reg", 0.0),
        )
        if _bl_suffix_dir:
            _save_baseline_suffix_cache(
                _bl_suffix_dir, roadblock_id, best_bl_suffix, k, train_ord, args
            )
    baseline_ade = eval_ade(agent, test_feats, test_tgts, test_ordered, best_bl_suffix)
    torch.save({"suffix_embedding": best_bl_suffix}, ablation_dir / "baseline_best_suffix.pt")

    # Per-layer loop
    layer_results: Dict[int, Dict] = {}
    for layer in layers:
        print(f"\n  [Ablation] Layer {layer} {'─' * max(0, 50 - len(str(layer)))}")
        layer_dir = ablation_dir / f"layer_{layer}"
        layer_dir.mkdir(exist_ok=True)

        # Stage 1
        s1_out = layer_dir / "stage1"
        s1_out.mkdir(exist_ok=True)
        print(f"    Stage 1 (extract_layer={layer}, {args.s1_epochs} epochs)…")
        d_star = run_stage1(
            backbone=backbone,
            hard_tokens=hard_tokens,
            normal_tokens=normal_tokens,
            data_root=data_root,
            data_split="trainval",
            out_dir=s1_out,
            args=args,
            layer_override=layer,
        )
        if d_star is None:
            print(f"    Stage 1 failed for layer {layer} — skipping.")
            layer_results[layer] = {"skipped": "Stage 1 failed"}
            torch.cuda.empty_cache()
            continue

        # Reload Prompt A from checkpoint
        d_llm    = backbone.d_llm
        prompt_a = PromptA(length=args.s1_prompt_len, d_llm=d_llm).to(args.device)
        pa_ckpts = sorted(s1_out.glob("prompt_a_epoch*.pt"))
        if pa_ckpts:
            pa_data = torch.load(pa_ckpts[-1], map_location=args.device, weights_only=True)
            prompt_a.load_state_dict(pa_data["prompt_a"])
        for p in prompt_a.parameters():
            p.requires_grad_(False)

        # Stage 2
        s2_out = layer_dir / "stage2"
        s2_out.mkdir(exist_ok=True)
        print(f"    Stage 2 (extract_layer={layer}, {args.s2_epochs} epochs)…")
        s2_extractor, _ = run_stage2(
            backbone=backbone,
            prompt_a=prompt_a,
            d_star=d_star,
            hard_tokens=hard_tokens,
            normal_tokens=normal_tokens,
            train_features=train_feats,
            train_targets=train_tgts_,
            train_ordered=train_ord,
            val_features=val_feats,
            val_targets=val_tgts_,
            out_dir=s2_out,
            args=args,
            extract_layer=layer,
        )

        # CLAP evaluation
        pb = s2_extractor.prompt_b
        clap_suffix = torch.cat(
            [prompt_a.tokens.detach(), pb.tokens.detach()], dim=0
        ).unsqueeze(0).to(
            dtype=backbone.model_dtype, device=args.device
        )
        clap_ade = eval_ade(agent, test_feats, test_tgts, test_ordered, clap_suffix)

        agg = {
            grp: {
                "base_ade":     _mean(base_ade,     toks),
                "clap_ade":     _mean(clap_ade,     toks),
                "baseline_ade": _mean(baseline_ade, toks),
                "delta_clap":   _mean(clap_ade, toks)     - _mean(base_ade, toks),
                "delta_base":   _mean(baseline_ade, toks) - _mean(base_ade, toks),
            }
            for grp, toks in [
                ("hard",   hard_toks),
                ("normal", norm_toks),
                ("all",    test_ordered),
            ]
        }
        layer_results[layer] = {"extract_layer": layer, "aggregate": agg}

        per_layer = {
            "roadblock_id": roadblock_id,
            "extract_layer": layer,
            "n_test":       len(test_ordered),
            "n_test_hard":  len(hard_toks),
            "aggregate":    agg,
            "test": {
                tok: {
                    "label":        "hard" if tok in test_hard_set else "normal",
                    "base_ade":     base_ade.get(tok),
                    "clap_ade":     clap_ade.get(tok),
                    "baseline_ade": baseline_ade.get(tok),
                    "delta_clap":   (clap_ade[tok] - base_ade[tok])
                                    if tok in clap_ade else None,
                    "delta_base":   (baseline_ade[tok] - base_ade[tok])
                                    if tok in baseline_ade else None,
                }
                for tok in test_ordered
            },
        }
        with open(layer_dir / "result.json", "w") as f:
            json.dump(per_layer, f, indent=2)

        print(f"    Layer {layer}:  "
              + "  ".join(
                  f"{g}={agg[g]['clap_ade']:.4f}(Δ={agg[g]['delta_clap']:+.4f})"
                  for g in ["hard", "normal", "all"]
              ))

        del clap_suffix, s2_extractor, prompt_a, d_star
        torch.cuda.empty_cache()

    # Ablation summary
    ablation_summary = {
        "roadblock_id":     roadblock_id,
        "layers_tested":    layers,
        "n_test":           len(test_ordered),
        "n_test_hard":      len(hard_toks),
        "n_train_hard":     len(hard_tokens),
        "n_train_normal":   len(normal_tokens),
        "results_by_layer": {str(L): v for L, v in layer_results.items()},
    }
    with open(ablation_dir / "ablation_summary.json", "w") as f:
        json.dump(ablation_summary, f, indent=2)

    print(f"\n  [Ablation] Layer comparison — roadblock {roadblock_id}")
    print(f"  {'Layer':>6}  {'ΔCLAP hard':>12}  {'ΔCLAP norm':>12}  {'ΔCLAP all':>12}")
    for L in layers:
        if "skipped" in layer_results.get(L, {}):
            print(f"  {L:>6}  SKIP")
            continue
        agg = layer_results[L]["aggregate"]
        print(f"  {L:>6}  "
              f"{agg['hard']['delta_clap']:+12.4f}  "
              f"{agg['normal']['delta_clap']:+12.4f}  "
              f"{agg['all']['delta_clap']:+12.4f}")
    print(f"  Ablation summary saved: {ablation_dir / 'ablation_summary.json'}")

    return ablation_summary


# ── Per-roadblock pipeline ────────────────────────────────────────────────────

def _reusable_stage1(args: argparse.Namespace, roadblock_id: str) -> Optional[Path]:
    """<s1_reuse_dir>/<rb>/stage1 if it holds a Prompt A checkpoint and d*."""
    root = getattr(args, "s1_reuse_dir", None)
    if not root:
        return None
    src = Path(root) / roadblock_id / "stage1"
    if (src / "d_star.pt").exists() and any(src.glob("prompt_a_epoch*.pt")):
        return src
    return None


def process_roadblock(
    roadblock_id:  str,
    backbone,
    args:          argparse.Namespace,
    trainval_json: str,
    test_json:     str,
    data_root:     str,
    out_root:      Path,
    agent=None,   # Deprecated: pass ``backbone`` (its ``.agent`` is used)
) -> Optional[Dict]:
    """
    Full CLAP pipeline for one roadblock.

    Steps:
      1. Load trainval/test tokens; select training routes (geo or random).
      2. Build trainval navsim features.
      3. Compute/load baseline ADE → auto-label hard/normal.
      4. Train/val split.
      5. Stage 1 — Prompt A (contrastive).
      6. Stage 2 — Prompt B (planning + directional + reg).
      7. Build test features; compute baseline ADE on test set.
      8. Evaluate CLAP (PA+PB), optional PA-only, baseline suffix,
         optional selective CLAP, optional taxonomy centroid distances.
      9. Aggregate, save result.json / eval_summary.json, generate plots.

    Returns result dict or None if the roadblock was skipped.
    """
    from clap.auto_label import compute_baseline_ade, auto_label
    from clap.model import PromptA

    # ``agent`` is derived from ``backbone`` for call sites that use agent.forward.
    if agent is None:
        agent = backbone.agent

    rb_out = out_root / roadblock_id
    rb_out.mkdir(parents=True, exist_ok=True)

    rb_seed = args.seed + int(roadblock_id)
    _set_seed(rb_seed, args.device)

    print(f"\n{'='*70}")
    print(f"  Roadblock {roadblock_id}")
    print(f"{'='*70}")

    # Optional rain-augmentation hook. When the user passes
    # --alpamayo-rain-aug-root, point the backbone at the per-rb
    # rain-edit directory so ``__rain``-suffixed tokens in the cache get
    # their cam_f0 substituted at runtime. Supported on alpamayo and
    # recogdrive backbones (both expose ``set_rain_edit_dir``).
    rain_root = getattr(args, "alpamayo_rain_aug_root", None)
    if rain_root and getattr(args, "backbone", "") in ("alpamayo", "recogdrive"):
        try:
            backbone.set_rain_edit_dir(roadblock_id, root=rain_root)
        except FileNotFoundError as exc:
            print(f"  [rain-aug] disabled — {exc}")
            if hasattr(backbone, "clear_rain_edit_dir"):
                backbone.clear_rain_edit_dir()

    # 1. Load tokens
    with open(trainval_json) as f: tv_data = json.load(f)
    with open(test_json)     as f: ts_data = json.load(f)

    tv_scenarios = tv_data.get(roadblock_id, {})
    ts_scenarios = ts_data.get(roadblock_id, {})
    if not tv_scenarios:
        print("  SKIP: roadblock not in trainval JSON")
        return None
    if not ts_scenarios:
        print("  SKIP: roadblock not in test JSON")
        return None

    ts_tokens = [tok for toks in ts_scenarios.values() for tok in toks]

    # ── Try loading pre-computed auto-label cache ─────────────────────────────
    cached_labels = _load_cached_auto_label(
        getattr(args, "auto_label_dir", None), roadblock_id, args
    )

    anchor_feats, anchor_tgts, anchor_ord = [], [], []
    if cached_labels is not None:
        # Fast path: skip route selection, ADE computation, and auto_label
        tv_ordered     = cached_labels["tv_ordered"]
        hard_tokens    = cached_labels["hard_tokens"]
        normal_tokens  = cached_labels["normal_tokens"]
        label_info     = cached_labels["label_info"]
        route_info     = cached_labels.get("route_info", {})
        ade_scores     = cached_labels.get("ade_scores", {})
        # Pre-labeled test tokens (may be empty if test wasn't cached)
        _cached_test_ordered    = cached_labels.get("test_ordered", [])
        _cached_test_hard_set   = set(cached_labels.get("test_hard_tokens", []))
        _cached_test_ade        = cached_labels.get("test_ade_scores", {})
        print(f"  [auto_label cache] Loaded: {len(hard_tokens)} hard, "
              f"{len(normal_tokens)} normal  (tv_ordered={len(tv_ordered)})")

        if hard_tokens is None or not hard_tokens:
            print(f"  SKIP: cached labels show no hard tokens")
            return {"roadblock_id": roadblock_id,
                    "skipped": "cached auto-label: no hard tokens",
                    "label_info": label_info}

        # Build trainval features using the cached token order
        print(f"  Building trainval features ({len(tv_ordered)} tokens)…")
        tv_feats, tv_tgts, tv_ordered = backbone.build_features_targets(
            tv_ordered, data_root, "trainval"
        )
        if not tv_feats:
            print("  SKIP: no trainval features loaded")
            return None

        # Test-split extension:
        # whole test passes moved into training.  They are loaded from the
        # test split and are absent from every test_* field of the cache.
        ext_tokens = cached_labels.get("tv_ext_test_tokens") or []
        if ext_tokens:
            assert not set(ext_tokens) & set(_cached_test_ordered), \
                "test-extension tokens overlap the evaluation tokens"
            ts_tokens = [t for t in ts_tokens if t not in set(ext_tokens)]
            print(f"  Building test-extension training features ({len(ext_tokens)} tokens)…")
            ext_feats, ext_tgts, ext_ord = backbone.build_features_targets(
                ext_tokens, data_root, "test"
            )
            tv_feats, tv_tgts, tv_ordered = tv_feats + ext_feats, tv_tgts + ext_tgts, tv_ordered + ext_ord
        # Extra trainval normal frames.
        extra_tokens = cached_labels.get("tv_extra_trainval_tokens") or []
        if extra_tokens:
            assert not set(extra_tokens) & set(_cached_test_ordered), \
                "trainval-extra tokens overlap the evaluation tokens"
            print(f"  Building trainval-extra training features ({len(extra_tokens)} tokens)…")
            ex_feats, ex_tgts, ex_ord = backbone.build_features_targets(
                extra_tokens, data_root, "trainval"
            )
            tv_feats, tv_tgts, tv_ordered = tv_feats + ex_feats, tv_tgts + ex_tgts, tv_ordered + ex_ord
        # Anchor frames: unlabelled trainval
        # frames for the Stage 2 anchor term only, never trained on or validated.
        anchor_tokens = cached_labels.get("anchor_trainval_tokens") or []
        if anchor_tokens and getattr(args, "s2_anchor_coef", 0.0) > 0:
            assert not set(anchor_tokens) & set(_cached_test_ordered), \
                "anchor tokens overlap the evaluation tokens"
            assert not set(anchor_tokens) & set(tv_ordered), "anchor tokens overlap the training tokens"
            print(f"  Building anchor features ({len(anchor_tokens)} tokens)…")
            anchor_feats, anchor_tgts, anchor_ord = backbone.build_features_targets(
                anchor_tokens, data_root, "trainval"
            )

    else:
        # Slow path: full route selection → ADE → auto_label
        _cached_test_ordered  = []
        _cached_test_hard_set = set()
        _cached_test_ade      = {}

        _rng = random.Random(rb_seed)
        if args.geo_train_selection and args.max_train_routes is not None:
            all_tv_tokens = [t for toks in tv_scenarios.values() for t in toks]
            print(f"  Loading positions for geo-aware route selection "
                  f"({len(all_tv_tokens)} trainval, {len(ts_tokens)} test)…")
            tv_positions = _get_ego_poses(all_tv_tokens, data_root, "trainval")
            ts_positions = _get_ego_poses(ts_tokens,     data_root, "test")
            tv_tokens, route_info = _select_train_tokens_geo(
                scenarios=tv_scenarios,
                tv_positions=tv_positions,
                ts_positions=ts_positions,
                max_routes=args.max_train_routes,
                max_frames=args.max_train_frames,
                rng=_rng,
            )
            if route_info["geo_scores"]:
                top = sorted(route_info["geo_scores"].items(), key=lambda x: x[1])[:5]
                print("  Geo scores (top-5 closest): "
                      + ", ".join(f"{r}={d:.1f}m" for r, d in top))
        else:
            tv_tokens, route_info = _select_train_tokens(
                scenarios=tv_scenarios,
                max_routes=args.max_train_routes,
                max_frames=args.max_train_frames,
                rng=_rng,
            )

        sel_method = route_info.get("selection_method", "random")
        print(f"  Routes: {route_info['used_routes']}/{route_info['total_routes']} used"
              + (f"  (capped at {args.max_train_routes}, method={sel_method})"
                 if args.max_train_routes and
                 route_info["used_routes"] < route_info["total_routes"] else ""))
        if route_info["frame_capped"]:
            print(f"  Frames: {route_info['tokens_before_cap']} → "
                  f"{route_info['tokens_after_cap']} (capped at {args.max_train_frames})")

        if len(tv_tokens) < args.min_hard + args.min_normal:
            print(f"  SKIP: only {len(tv_tokens)} trainval tokens "
                  f"(need ≥{args.min_hard+args.min_normal})")
            return None

        print(f"  Building trainval features ({len(tv_tokens)} tokens)…")
        tv_feats, tv_tgts, tv_ordered = backbone.build_features_targets(
            tv_tokens, data_root, "trainval"
        )
        if not tv_feats:
            print("  SKIP: no trainval features loaded")
            return None

        ade_scores = _load_cached_ade(
            args.baseline_ade_dir, roadblock_id, "trainval", tv_ordered
        )
        if ade_scores is not None:
            print(f"  Loaded trainval ADE from cache ({len(ade_scores)} tokens)")
        else:
            print(f"  Computing baseline ADE for {len(tv_feats)} frames…")
            ade_scores = compute_baseline_ade(
                agent, tv_feats, tv_tgts, tv_ordered, args.device
            )

        hard_tokens, normal_tokens, label_info = auto_label(
            tokens=tv_ordered,
            ade_scores=ade_scores,
            method=args.label_method,
            threshold=args.ade_threshold,
            percentile=args.ade_percentile,
            min_hard=args.min_hard,
            min_normal=args.min_normal,
            seg_base_method=args.seg_base_method,
            seg_min_len=args.seg_min_len,
            seg_gap_fill=args.seg_gap_fill,
        )
        with open(rb_out / "auto_label.json", "w") as f:
            json.dump({"ade_scores": ade_scores, "label_info": label_info,
                       "route_info": route_info,
                       "hard": hard_tokens, "normal": normal_tokens}, f, indent=2)

        if hard_tokens is None:
            print(f"  SKIP: auto-label failed — {label_info.get('skipped', label_info)}")
            return {"roadblock_id": roadblock_id,
                    "skipped": label_info.get("skipped", "auto-label failed"),
                    "label_info": label_info}

    # 4. Train/val split
    #   Default: val = normals only, all hard -> train.
    #   With --val-hard-stratified: val also samples hard tokens so val_hard_ade
    #     can be used for Stage 2 best-checkpoint restore. Keeps hard frames
    #     in val only when there are ≥4 hard in total (otherwise it strips
    #     too many from training).
    if getattr(args, "val_hard_stratified", False):
        n_val_normal = max(1, int(len(normal_tokens) * args.val_split))
        val_normal   = random.sample(normal_tokens, n_val_normal)
        if len(hard_tokens) >= 4:
            n_val_hard = max(1, int(len(hard_tokens) * args.val_split))
            val_hard   = random.sample(hard_tokens, n_val_hard)
        else:
            val_hard   = []
        val_set_s    = set(val_normal) | set(val_hard)
        train_toks   = ([t for t in hard_tokens   if t not in val_set_s] +
                        [t for t in normal_tokens if t not in val_set_s])
    else:
        n_val        = max(1, int(len(normal_tokens) * args.val_split))
        val_normal   = random.sample(normal_tokens, n_val)
        val_hard     = []
        val_set_s    = set(val_normal)
        train_toks   = hard_tokens + [t for t in normal_tokens if t not in val_set_s]

    train_feats = [f for f, t in zip(tv_feats, tv_ordered) if t in set(train_toks)]
    train_tgts_ = [g for g, t in zip(tv_tgts,  tv_ordered) if t in set(train_toks)]
    train_ord   = [t for t in tv_ordered if t in set(train_toks)]
    val_feats   = [f for f, t in zip(tv_feats, tv_ordered) if t in val_set_s]
    val_tgts_   = [g for g, t in zip(tv_tgts,  tv_ordered) if t in val_set_s]
    val_ord     = [t for t in tv_ordered if t in val_set_s]
    val_hard_set = set(val_hard)
    if val_hard_set:
        print(f"  Train/val split (stratified): train={len(train_ord)} "
              f"(hard={len([t for t in train_toks if t in set(hard_tokens)])}), "
              f"val={len(val_ord)} (hard={len(val_hard_set)})")

    # Layer ablation (optional): pre-build test features, hand off to ablation
    if args.s1_layer_ablation:
        print(f"  [Ablation] Building test features ({len(ts_tokens)} tokens)…")
        ab_test_feats, ab_test_tgts, ab_test_ord = backbone.build_features_targets(
            ts_tokens, data_root, "test"
        )
        if not ab_test_feats:
            print("  SKIP: no test features — cannot run layer ablation")
            return {"roadblock_id": roadblock_id, "skipped": "no test features (ablation)"}
        if _cached_test_ordered and set(_cached_test_ordered) == set(ab_test_ord):
            ab_base_ade = _cached_test_ade
            ab_hard_tok = list(_cached_test_hard_set)
            print(f"  [Ablation] Using cached test labels ({len(ab_hard_tok)} hard)")
        else:
            ab_base_ade = _load_cached_ade(
                args.baseline_ade_dir, roadblock_id, "test", ab_test_ord
            )
            if ab_base_ade is not None:
                print(f"  [Ablation] Loaded test ADE from cache ({len(ab_base_ade)} tokens)")
            else:
                ab_base_ade = compute_baseline_ade(
                    agent, ab_test_feats, ab_test_tgts, ab_test_ord, args.device
                )
            ab_hard_tok, _, _ = auto_label(
                tokens=ab_test_ord, ade_scores=ab_base_ade,
                method=args.label_method, threshold=args.ade_threshold,
                percentile=args.ade_percentile, min_hard=0, min_normal=0,
                seg_base_method=args.seg_base_method,
                seg_min_len=args.seg_min_len, seg_gap_fill=args.seg_gap_fill,
            )
        return _run_s1_layer_ablation(
            layers=args.s1_layer_ablation,
            backbone=backbone,
            hard_tokens=hard_tokens,
            normal_tokens=normal_tokens,
            train_feats=train_feats,
            train_tgts_=train_tgts_,
            train_ord=train_ord,
            val_feats=val_feats,
            val_tgts_=val_tgts_,
            test_feats=ab_test_feats,
            test_tgts=ab_test_tgts,
            test_ordered=ab_test_ord,
            base_ade=ab_base_ade,
            test_hard_set=set(ab_hard_tok or []),
            data_root=data_root,
            roadblock_id=roadblock_id,
            rb_out=rb_out,
            args=args,
        )

    # 5. Stage 1
    #
    # ``--alpamayo-skip-stage1`` (AlpaMayo only) skips SupCon training and
    # computes d* directly from the un-prompted layer-0 ``vis_all``
    # representations.  Other backbones use the standard Stage 1 path.
    s1_out = rb_out / "stage1"
    s1_out.mkdir(exist_ok=True)
    d_llm = backbone.d_llm
    use_alpamayo_skip = (
        getattr(args, "alpamayo_skip_stage1", False)
        and backbone.__class__.__name__ == "AlpaMayoBackbone"
    )
    no_stage1     = getattr(args, "no_stage1", False)
    random_d_star = getattr(args, "random_d_star", False)
    if no_stage1:
        print(f"  Stage 1 SKIPPED (--no-stage1) — Prompt A length 0, "
              f"L_dir disabled in Stage 2.")
        # Force Stage 2 to drop L_dir; d_star is unused but kept as a
        # zero placeholder so downstream callers can dereference it safely.
        args.s2_no_dir = True
        d_star = torch.zeros(d_llm, device=args.device)
        torch.save(d_star, s1_out / "d_star.pt")
        prompt_a = PromptA(length=0, d_llm=d_llm).to(args.device)
    elif getattr(args, "alpamayo_grad_dstar", False):
        hard_set = set(hard_tokens)
        d_star = backbone.compute_gradient_d_star(
            train_feats, train_tgts_, [t in hard_set for t in train_ord], layer=args.s1_layer,
            k_hard=getattr(args, "alpamayo_grad_subspace", 0),
        )
        torch.save(d_star, s1_out / "d_star.pt")
        prompt_a = PromptA(length=0, d_llm=d_llm).to(args.device)
    elif use_alpamayo_skip:
        print(f"  [AlpaMayo] Stage 1 SKIPPED — computing d* from un-prompted "
              f"layer-{args.s1_layer} vis_all reps")
        d_star = backbone.compute_unprompted_d_star(
            hard_tokens=hard_tokens,
            normal_tokens=normal_tokens,
            data_root=data_root,
            data_split="trainval",
            layer=args.s1_layer,
            pool=getattr(args, "alpamayo_rep_pool", "vis_all"),
        )
        torch.save(d_star, s1_out / "d_star.pt")
        # Empty PA: Stage 2 splices [PA(empty) | PB] = just PB; suffix length
        # at planning time is k = s2_prompt_len.
        prompt_a = PromptA(length=0, d_llm=d_llm).to(args.device)
    elif _reusable_stage1(args, roadblock_id) is not None:
        # --s1-reuse-dir: take Prompt A and d* from an earlier run so a
        # Stage 2 variant (e.g. --s2-plan-objective grpo) shares the exact
        # same Stage 1 as the run it is compared with.
        src = _reusable_stage1(args, roadblock_id)
        print(f"  Stage 1 REUSED from {src}")
        for f in [sorted(src.glob("prompt_a_epoch*.pt"))[-1], src / "d_star.pt"]:
            shutil.copy2(f, s1_out / f.name)
        d_star = torch.load(s1_out / "d_star.pt", map_location=args.device, weights_only=True)
        prompt_a = PromptA(length=args.s1_prompt_len, d_llm=d_llm).to(args.device)
        pa_ckpts = sorted(s1_out.glob("prompt_a_epoch*.pt"))
        prompt_a.load_state_dict(
            torch.load(pa_ckpts[-1], map_location=args.device, weights_only=True)["prompt_a"]
        )
    else:
        print(f"  Stage 1 training ({args.s1_epochs} epochs)…")
        d_star = run_stage1(
            backbone=backbone,
            hard_tokens=hard_tokens,
            normal_tokens=normal_tokens,
            data_root=data_root,
            data_split="trainval",
            out_dir=s1_out,
            args=args,
            ext_tokens=(cached_labels or {}).get("tv_ext_test_tokens") or [],
        )
        if d_star is None:
            print("  SKIP: Stage 1 failed")
            return {"roadblock_id": roadblock_id, "skipped": "Stage 1 failed"}

        prompt_a = PromptA(length=args.s1_prompt_len, d_llm=d_llm).to(args.device)
        pa_ckpts = sorted(s1_out.glob("prompt_a_epoch*.pt"))
        if pa_ckpts:
            pa_data = torch.load(pa_ckpts[-1], map_location=args.device, weights_only=True)
            prompt_a.load_state_dict(pa_data["prompt_a"])

    if random_d_star and not no_stage1:
        # Replace the learned contrastive direction with a fresh random unit
        # vector; Prompt A and Stage 2's L_dir are kept.
        gen = torch.Generator(device=args.device).manual_seed(args.seed)
        rand_vec = torch.randn(d_llm, generator=gen, device=args.device)
        d_star = torch.nn.functional.normalize(rand_vec, dim=0)
        torch.save(d_star, s1_out / "d_star_random.pt")
        print("  d_star REPLACED with seeded random unit vector (--random-d-star).")
    for p in prompt_a.parameters():
        p.requires_grad_(False)

    # 6. Stage 2
    s2_out = rb_out / "stage2"
    s2_out.mkdir(exist_ok=True)
    print(f"  Stage 2 training ({args.s2_epochs} epochs)…")
    s2_extractor, s2_trainer = run_stage2(
        backbone=backbone,
        prompt_a=prompt_a,
        d_star=d_star,
        hard_tokens=hard_tokens,
        normal_tokens=normal_tokens,
        train_features=train_feats,
        train_targets=train_tgts_,
        train_ordered=train_ord,
        val_features=val_feats,
        val_targets=val_tgts_,
        val_ordered=val_ord,
        val_hard_tokens=list(val_hard_set),
        out_dir=s2_out,
        args=args,
        anchor_features=anchor_feats,
        anchor_targets=anchor_tgts,
        anchor_ordered=anchor_ord,
    )

    # 7. Build test features + baseline ADE on test
    # When the cache provides test_ordered (e.g. rain-aug caches that
    # include __rain test tokens), use it as the canonical token list so
    # synthetic tokens get loaded.  Otherwise use ts_tokens from the
    # test_json.
    if _cached_test_ordered:
        test_token_list = _cached_test_ordered
        print(f"  Building test features ({len(test_token_list)} tokens, from cached test_ordered)…")
    else:
        test_token_list = ts_tokens
        print(f"  Building test features ({len(test_token_list)} tokens)…")
    test_feats, test_tgts, test_ordered = backbone.build_features_targets(
        test_token_list, data_root, "test"
    )
    if not test_feats:
        print("  WARNING: no test features loaded — skipping eval")
        return {"roadblock_id": roadblock_id, "skipped": "no test features"}

    # Use cached test labels if available, test_ordered matches, AND
    # the cache has ADE scores for every test token.  When the cache is
    # missing ADE for synthetic tokens (e.g. __rain twins, whose base
    # ADE depends on the substituted image and must be computed fresh),
    # fall through to compute_baseline_ade.
    cache_has_all_ade = (
        _cached_test_ordered
        and set(_cached_test_ordered) == set(test_ordered)
        and all(t in _cached_test_ade for t in test_ordered)
    )
    if cache_has_all_ade:
        test_ade_base = _cached_test_ade
        test_hard_set = _cached_test_hard_set
        print(f"  Using cached test labels ({len(test_hard_set)} hard)")
    elif _cached_test_ordered and _cached_test_hard_set is not None and \
         set(_cached_test_ordered) == set(test_ordered):
        # Cache provides labels but not all ADE scores (e.g. __rain
        # synthetic tokens). Keep the cached hard/normal split, but
        # recompute baseline ADE for the full test set so deltas are
        # truthful for the substituted tokens too.
        test_hard_set = _cached_test_hard_set
        print(f"  Cached labels ({len(test_hard_set)} hard) — recomputing baseline ADE on test ({len(test_ordered)} tokens)…")
        test_ade_base = compute_baseline_ade(
            agent, test_feats, test_tgts, test_ordered, args.device
        )
    else:
        test_ade_base = _load_cached_ade(
            args.baseline_ade_dir, roadblock_id, "test", test_ordered
        )
        if test_ade_base is not None:
            print(f"  Loaded test ADE from cache ({len(test_ade_base)} tokens)")
        else:
            test_ade_base = compute_baseline_ade(
                agent, test_feats, test_tgts, test_ordered, args.device
            )
        test_hard_tok, _, _ = auto_label(
            tokens=test_ordered, ade_scores=test_ade_base,
            method=args.label_method, threshold=args.ade_threshold,
            percentile=args.ade_percentile, min_hard=0, min_normal=0,
            seg_base_method=args.seg_base_method,
            seg_min_len=args.seg_min_len,
            seg_gap_fill=args.seg_gap_fill,
        )
        test_hard_set = set(test_hard_tok or [])

    if cached_labels is not None and cached_labels.get("tv_ext_test_tokens"):
        assert not set(cached_labels["tv_ext_test_tokens"]) & set(test_ordered), \
            "test-extension (training) tokens leaked into the evaluation set"

    # 8. Evaluate CLAP
    print(f"  Evaluating CLAP on {len(test_feats)} test frames…")
    pb = s2_extractor.prompt_b
    clap_suffix = torch.cat(
        [prompt_a.tokens.detach(), pb.tokens.detach()], dim=0
    ).unsqueeze(0).to(dtype=backbone.model_dtype, device=args.device)
    # Persist the combined PA+PB suffix for downstream viz / reuse.
    torch.save(
        {"suffix_embedding": clap_suffix.squeeze(0).cpu(),
         "prompt_a_len": int(prompt_a.tokens.shape[0]),
         "prompt_b_len": int(pb.tokens.shape[0]),
         "gated": bool(getattr(s2_trainer, "gated", False))},
        rb_out / "clap_best_suffix.pt",
    )
    if getattr(s2_trainer, "gated", False):
        # --s2-select pdms_gate rejected every checkpoint: deploy no prompt.
        print("  CLAP gated → evaluating the un-prompted model as CLAP")
        clap_suffix = None
    clap_ade = eval_ade(agent, test_feats, test_tgts, test_ordered, clap_suffix)
    base_ade = test_ade_base

    # 8b. PA-only (optional)
    pa_only_ade: Dict[str, float] = {}
    if args.eval_pa_only:
        print(f"  Evaluating PA-only on {len(test_feats)} test frames…")
        pa_only_suffix = prompt_a.tokens.detach().unsqueeze(0).to(
            dtype=backbone.model_dtype, device=args.device
        )
        pa_only_ade = eval_ade(agent, test_feats, test_tgts, test_ordered, pa_only_suffix)

    # 9. Baseline
    k = args.s1_prompt_len + args.s2_prompt_len
    _bl_suffix_dir = getattr(args, "baseline_suffix_dir", None)
    best_bl_suffix = _load_cached_baseline_suffix(
        _bl_suffix_dir, roadblock_id, k, train_ord, args, args.device
    )
    if best_bl_suffix is None:
        best_bl_suffix = _load_baseline_from_dir(args, roadblock_id, backbone.model_dtype)
    if best_bl_suffix is None:
        print(f"  Baseline full-embedding training (k={k}, {args.s2_epochs} epochs)…")
        best_bl_suffix = run_baseline(
            backbone=backbone, k=k,
            train_features=train_feats, train_targets=train_tgts_,
            epochs=args.s2_epochs, lr=args.s2_lr, device=args.device,
            grad_clip=getattr(args, "s2_grad_clip", None),
            suffix_reg=getattr(args, "s2_suffix_reg", 0.0),
        )
        if _bl_suffix_dir:
            _save_baseline_suffix_cache(
                _bl_suffix_dir, roadblock_id, best_bl_suffix, k, train_ord, args
            )
    baseline_ade = eval_ade(agent, test_feats, test_tgts, test_ordered, best_bl_suffix)
    torch.save({"suffix_embedding": best_bl_suffix}, rb_out / "baseline_best_suffix.pt")

    # 9c. Explicit notice baseline (optional)
    explicit_notice = _get_explicit_notice(args)
    notice_ade: Dict[str, float] = {}
    if explicit_notice:
        print(f"  Evaluating explicit notice baseline on {len(test_feats)} test frames…")
        print(f"    Notice: {explicit_notice}")
        notice_ade = eval_ade(
            agent,
            test_feats,
            test_tgts,
            test_ordered,
            suffix=None,
            text_notice=explicit_notice,
        )

    # 9d. Selective CLAP (optional)
    selective_ade:    Dict[str, float] = {}
    selective_routing: Dict[str, str]  = {}
    hard_centroid_xy: Optional[Tuple[float, float]] = None

    if args.selective_clap:
        if hard_tokens:
            print(f"  Computing hard centroid from {len(hard_tokens)} training hard tokens…")
            hard_poses = _get_ego_poses(hard_tokens, data_root, "trainval")
            if hard_poses:
                hx = float(np.mean([v[0] for v in hard_poses.values()]))
                hy = float(np.mean([v[1] for v in hard_poses.values()]))
                hard_centroid_xy = (hx, hy)
                print(f"  Hard centroid: ({hx:.1f}, {hy:.1f})  "
                      f"radius={args.selective_clap_radius}m")
                test_poses = _get_ego_poses(test_ordered, data_root, "test")
                n_in = sum(
                    1 for t in test_ordered
                    if t in test_poses
                    and math.hypot(test_poses[t][0]-hx, test_poses[t][1]-hy)
                    <= args.selective_clap_radius
                )
                print(f"  Tokens within radius: {n_in}/{len(test_ordered)}")
                selective_ade, selective_routing = eval_selective_clap(
                    agent=agent,
                    features=test_feats, targets=test_tgts, tokens=test_ordered,
                    token_poses=test_poses,
                    hard_centroid=hard_centroid_xy,
                    radius_m=args.selective_clap_radius,
                    clap_suffix=clap_suffix,
                    baseline_suffix=best_bl_suffix,
                )
                n_clap = sum(1 for v in selective_routing.values() if v == "clap")
                n_base = sum(1 for v in selective_routing.values() if v == "baseline")
                print(f"  Routing: {n_clap} → CLAP,  {n_base} → baseline")
            else:
                print("  WARNING: could not load any hard token positions; "
                      "skipping selective CLAP.")
        else:
            print("  WARNING: no hard tokens in training set; skipping selective CLAP.")

    # 10. Taxonomy centroid distances (optional)
    tok_centroid_dist: Dict[str, Optional[float]] = {}
    if args.taxonomy_dir is not None:
        taxonomy_path = Path(args.taxonomy_dir) / roadblock_id / "taxonomy_label.json"
        if taxonomy_path.exists():
            with open(taxonomy_path) as _tf:
                _tax = json.load(_tf)
            _centroid = _tax.get("spatial_coherence", {}).get("centroid")
            if _centroid:
                cx, cy = float(_centroid[0]), float(_centroid[1])
                for _tok in test_ordered:
                    try:
                        _ai   = agent.scene_loader.get_agent_input_from_token(_tok)
                        _pose = _ai.ego_statuses[-1].ego_pose
                        tok_centroid_dist[_tok] = round(
                            math.hypot(_pose[0] - cx, _pose[1] - cy), 2
                        )
                    except Exception:
                        tok_centroid_dist[_tok] = None
        else:
            print(f"  [taxonomy] No file at {taxonomy_path}, skipping centroid distances.")

    # 11. Aggregate & save
    def _mean(d, toks):
        return float(np.mean([d[t] for t in toks if t in d])) if toks else float("nan")

    result = {
        "roadblock_id":   roadblock_id,
        "n_train_hard":   len(hard_tokens),
        "n_train_normal": len(normal_tokens),
        "n_test":         len(test_ordered),
        "n_test_hard":    len(test_hard_set),
        "label_info":     label_info,
        "test": {
            tok: {
                "label":        "hard" if tok in test_hard_set else "normal",
                "base_ade":     base_ade.get(tok),
                "clap_ade":     clap_ade.get(tok),
                "baseline_ade": baseline_ade.get(tok),
                "delta_clap":   (clap_ade[tok]    - base_ade[tok]) if tok in clap_ade    else None,
                "delta_base":   (baseline_ade[tok] - base_ade[tok]) if tok in baseline_ade else None,
                **({"pa_only_ade":   pa_only_ade.get(tok),
                    "delta_pa_only": (pa_only_ade[tok] - base_ade[tok])
                                     if tok in pa_only_ade else None}
                   if args.eval_pa_only else {}),
                **({"selective_clap_ade":   selective_ade.get(tok),
                    "delta_selective_clap": (selective_ade[tok] - base_ade[tok])
                                            if tok in selective_ade else None,
                    "selective_routing":    selective_routing.get(tok)}
                   if args.selective_clap else {}),
                **({"dist_to_hard_centroid_m": tok_centroid_dist.get(tok)}
                   if tok_centroid_dist else {}),
            }
            for tok in test_ordered
        },
        "aggregate": {
            grp: {
                "base_ade":     _mean(base_ade,     toks),
                "clap_ade":     _mean(clap_ade,     toks),
                "baseline_ade": _mean(baseline_ade, toks),
                "delta_clap":   _mean(clap_ade, toks)     - _mean(base_ade, toks),
                "delta_base":   _mean(baseline_ade, toks) - _mean(base_ade, toks),
                **({"notice_ade":   _mean(notice_ade, toks),
                    "delta_notice": _mean(notice_ade, toks) - _mean(base_ade, toks)}
                   if explicit_notice else {}),
                **({"pa_only_ade":   _mean(pa_only_ade, toks),
                    "delta_pa_only": _mean(pa_only_ade, toks) - _mean(base_ade, toks)}
                   if args.eval_pa_only else {}),
                **({"selective_clap_ade":   _mean(selective_ade, toks),
                    "delta_selective_clap": _mean(selective_ade, toks) - _mean(base_ade, toks)}
                   if args.selective_clap else {}),
            }
            for grp, toks in [
                ("hard",   [t for t in test_ordered if t in test_hard_set]),
                ("normal", [t for t in test_ordered if t not in test_hard_set]),
                ("all",    test_ordered),
            ]
        },
        **({"explicit_notice": {"text": explicit_notice}}
           if explicit_notice else {}),
        **({"hard_centroid_trainval": list(hard_centroid_xy)} if hard_centroid_xy else {}),
    }

    if explicit_notice:
        for tok in test_ordered:
            result["test"][tok]["notice_ade"] = notice_ade.get(tok)
            result["test"][tok]["delta_notice"] = (
                notice_ade[tok] - base_ade[tok]
            ) if tok in notice_ade else None

    with open(rb_out / "result.json", "w") as f:
        json.dump(result, f, indent=2)

    # Print summary table
    print(f"\n  ── Results for roadblock {roadblock_id} ──────────────────────")
    for grp in ["hard", "normal", "all"]:
        agg = result["aggregate"][grp]
        if np.isnan(agg["base_ade"]):
            print(f"  {grp:8s}  (no test frames)")
            continue
        sel_str = ""
        if args.selective_clap and "selective_clap_ade" in agg:
            sv, sd = agg["selective_clap_ade"], agg["delta_selective_clap"]
            if not (isinstance(sv, float) and np.isnan(sv)):
                sel_str = f"  selCLAP={sv:.4f} (Δ={sd:+.4f})"
        notice_str = ""
        if explicit_notice and "notice_ade" in agg:
            nv, nd = agg["notice_ade"], agg["delta_notice"]
            if not (isinstance(nv, float) and np.isnan(nv)):
                notice_str = f"  notice={nv:.4f} (Δ={nd:+.4f})"
        print(f"  {grp:8s}  base={agg['base_ade']:.4f}  "
              f"CLAP={agg['clap_ade']:.4f} (Δ={agg['delta_clap']:+.4f})  "
              f"baseline={agg['baseline_ade']:.4f} (Δ={agg['delta_base']:+.4f})"
              + notice_str + sel_str)

    # Plots
    try:
        plot_roadblock_results(result, rb_out)
    except Exception as e:
        print(f"  WARNING: plot generation failed — {e}")

    # eval_summary.json (stage2_eval.py-compatible format)
    def _agg_mean(d, toks, key):
        vals = [d[t][key] for t in toks if t in d and d[t][key] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def _nan_to_none(obj):
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: _nan_to_none(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_nan_to_none(v) for v in obj]
        return obj

    hard_test = [t for t in test_ordered if t in test_hard_set]
    norm_test = [t for t in test_ordered if t not in test_hard_set]
    pf_summary = {
        tok: {
            "label":        "hard" if tok in test_hard_set else "normal",
            "base_ade":     result["test"][tok]["base_ade"],
            "prompted_ade": result["test"][tok]["clap_ade"],
            "delta_ade":    result["test"][tok]["delta_clap"],
        }
        for tok in test_ordered
    }
    eval_summary = {
        "roadblock_id": roadblock_id,
        "per_frame":    pf_summary,
        "aggregate": {
            grp: {
                "base":     _agg_mean(pf_summary, toks, "base_ade"),
                "prompted": _agg_mean(pf_summary, toks, "prompted_ade"),
                "delta":    _agg_mean(pf_summary, toks, "delta_ade"),
            }
            for grp, toks in [("hard", hard_test), ("normal", norm_test), ("all", test_ordered)]
        },
    }
    with open(rb_out / "eval_summary.json", "w") as f:
        json.dump(_nan_to_none(eval_summary), f, indent=2)
    print(f"    eval_summary.json saved: {rb_out / 'eval_summary.json'}")

    return result
