"""
stages.py — CLAP training stages and ADE evaluation helpers.

Functions
---------
run_stage1          Train Prompt A with supervised contrastive loss.
run_stage2          Train Prompt B with planning + directional + reg loss.
eval_ade            Per-token ADE evaluation (no grad).
eval_selective_clap Spatially-gated ADE evaluation (CLAP vs baseline suffix).
run_baseline        Unconstrained full-embedding suffix optimisation.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Stage 1 ───────────────────────────────────────────────────────────────────

def run_stage1(
    backbone,
    hard_tokens:   List[str],
    normal_tokens: List[str],
    data_root:     str,
    data_split:    str,
    out_dir:       Path,
    args:          argparse.Namespace,
    layer_override: Optional[int] = None,
    ext_tokens: Sequence[str] = (),
) -> Optional[torch.Tensor]:
    """
    Train Prompt A with supervised contrastive loss.

    Returns d_star tensor (saved to out_dir/d_star.pt), or None on failure.

    Args:
        layer_override: When provided, use this LLM layer instead of
                        args.s1_layer.  Used by the layer ablation.
        ext_tokens:     training tokens that live in the test split
                        (test-split extension); loaded from there.
    """
    from clap.config import (
        Config, PromptConfig, TrainConfig, EvalConfig, DataConfig,
    )
    from clap.dataset import build_frame_records, FrameDataset
    from clap.model import PromptA, RepresentationExtractor
    from clap.trainer import Trainer
    from clap.evaluate import run_evaluation
    from clap.direction import estimate_hard_direction

    ext = set(ext_tokens)
    records = build_frame_records([t for t in hard_tokens if t not in ext],
                                  [t for t in normal_tokens if t not in ext], data_root, data_split)
    if ext:
        records += build_frame_records([t for t in hard_tokens if t in ext],
                                       [t for t in normal_tokens if t in ext], data_root, "test")
    if not records:
        print("  [Stage1] No records loaded — skipping.")
        return None

    # AlpaMayo's prepare_input expects ``img_path`` to be a token (its
    # AgentInput cache is keyed by token).  Rewrite the FrameRecord paths
    # to tokens so each call hits the cache instead of paying a per-call
    # SceneLoader cost.  Pre-populate the cache in one bulk call.
    if backbone.__class__.__name__ == "AlpaMayoBackbone":
        for r in records:
            r.img_path = r.token
        n = backbone.populate_agent_input_cache(
            [r.token for r in records], data_root, data_split,
        )
        print(f"  [Stage1] Pre-populated AlpaMayo AgentInput cache: "
              f"{n}/{len(records)} tokens")
    n_hard   = sum(1 for r in records if r.label == 1)
    n_normal = sum(1 for r in records if r.label == 0)
    if n_hard < args.min_hard or n_normal < args.min_normal:
        print(f"  [Stage1] Too few hard ({n_hard}) or normal ({n_normal}) — skipping.")
        return None

    dataset  = FrameDataset(records)
    d_llm    = backbone.d_llm
    s1_layer = layer_override if layer_override is not None else args.s1_layer

    cfg = Config(
        prompt=PromptConfig(length=args.s1_prompt_len),
        train=TrainConfig(
            epochs=args.s1_epochs, lr=args.s1_lr,
            temperature=args.s1_temperature,
            representation_layer=s1_layer,
            batch_size=len(records),
        ),
        eval=EvalConfig(tsne_perplexity=min(5.0, n_hard + n_normal - 1)),
        data=DataConfig(data_root=data_root, data_split=data_split),
        vlm_path=args.vlm_path,
        device=args.device,
        seed=args.seed,
        output_dir=str(out_dir),
    )

    prompt_a  = PromptA(length=args.s1_prompt_len, d_llm=d_llm,
                        init_std=getattr(args, "prompt_init_std", None) or 0.01).to(args.device)
    # --s1-pool (AlpaMayo only): pool Stage 1 / d* at the same positions as
    # Stage 2 (--alpamayo-rep-pool), so L_dir uses d* in the space it moves.
    s1_pool = getattr(args, "s1_pool", "auto")
    if backbone.__class__.__name__ != "AlpaMayoBackbone":
        s1_pool = "auto"
    extractor = RepresentationExtractor(
        backbone=backbone, prompt_a=prompt_a,
        extract_layer=s1_layer, pooling="mean", pool_mode=s1_pool,
    )
    trainer = Trainer(
        extractor=extractor, dataset=dataset, cfg=cfg,
        out_dir=out_dir, full_batch=getattr(args, "s1_full_batch", False),
        grad_cache=getattr(args, "s1_grad_cache", False),
    )

    # Baseline t-SNE (before training)
    try:
        base_reps, base_labels, base_toks = trainer.extract_all_representations()
        run_evaluation(
            reps=base_reps, labels=base_labels, tokens=base_toks,
            out_dir=out_dir, tag="baseline",
            tsne_perplexity=cfg.eval.tsne_perplexity,
        )
    except Exception as e:
        print(f"    [Stage1] Baseline t-SNE failed: {e}")

    for epoch in range(cfg.train.epochs):
        loss = trainer.train_epoch(epoch)
        if (epoch + 1) % 10 == 0:
            print(f"    S1 epoch {epoch+1}/{cfg.train.epochs}  loss={loss:.4f}")

    trainer.save_checkpoint(cfg.train.epochs)

    try:
        trainer.plot_loss_curve()
    except Exception as e:
        print(f"    [Stage1] Loss curve plot failed: {e}")

    # Compute d*
    reps, labels, toks = trainer.extract_all_representations()
    hard_mask   = (labels == 1).bool()
    normal_mask = (labels == 0).bool()
    if hard_mask.sum() == 0 or normal_mask.sum() == 0:
        print("  [Stage1] Empty hard or normal rep set — cannot compute d*.")
        return None

    d_star = estimate_hard_direction(
        reps[hard_mask].to(args.device), reps[normal_mask].to(args.device)
    )
    torch.save(d_star, out_dir / "d_star.pt")
    with open(out_dir / "config.json", "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    print(f"    d* saved  norm={d_star.norm():.3f}")

    # Trained t-SNE (after Prompt A converges)
    try:
        run_evaluation(
            reps=reps, labels=labels, tokens=toks,
            out_dir=out_dir, tag="trained",
            d_star=d_star,
            cv_folds=cfg.eval.cv_folds,
            tsne_perplexity=cfg.eval.tsne_perplexity,
        )
    except Exception as e:
        print(f"    [Stage1] Trained t-SNE failed: {e}")

    return d_star


# ── Stage 2 ───────────────────────────────────────────────────────────────────

def run_stage2(
    backbone,
    prompt_a,
    d_star:         torch.Tensor,
    hard_tokens:    List[str],
    normal_tokens:  List[str],
    train_features: List[Dict],
    train_targets:  List[Dict],
    train_ordered:  List[str],
    val_features:   List[Dict],
    val_targets:    List[Dict],
    out_dir:        Path,
    args:           argparse.Namespace,
    extract_layer:  Optional[int] = None,
    val_ordered:    Optional[List[str]] = None,
    val_hard_tokens: Optional[List[str]] = None,
    anchor_features: Optional[List[Dict]] = None,
    anchor_targets:  Optional[List[Dict]] = None,
    anchor_ordered:  Optional[List[str]] = None,
):
    """
    Train Prompt B with L_plan + L_dir + L_reg.

    Returns (Stage2Extractor, Stage2Trainer).

    Args:
        extract_layer: When provided, use this LLM layer instead of
                       args.s1_layer.  Used by the layer ablation.
    """
    from clap.config import (
        Config, Stage2Config, TrainConfig, PromptConfig, DataConfig, EvalConfig,
    )
    from clap.dataset import FrameDataset, FrameRecord
    from clap.model import PromptA as _PromptA, Stage2Extractor
    from clap.stage2_trainer import Stage2Trainer
    from helper import decode_path_from_tensor

    agent    = backbone.agent   # handle for agent.forward(...) paths
    d_llm    = backbone.d_llm
    prompt_b = _PromptA(length=args.s2_prompt_len, d_llm=d_llm,
                         init_std=getattr(args, "s2_prompt_init_std", None)
                         or getattr(args, "prompt_init_std", None) or 0.01).to(args.device)
    s2_layer = extract_layer if extract_layer is not None else args.s1_layer

    s2cfg = Stage2Config(
        prompt_b_length=args.s2_prompt_len,
        lambda_dir=args.s2_lambda_dir,
        lambda_reg=args.s2_lambda_reg,
        use_dir=not args.s2_no_dir,
        use_reg=not args.s2_no_reg,
        epochs=args.s2_epochs,
        lr=args.s2_lr,
        representation_layer=s2_layer,
        grad_clip=getattr(args, "s2_grad_clip", None),
        suffix_reg=getattr(args, "s2_suffix_reg", 0.0),
        reg_mode=getattr(args, "s2_reg_mode", "hidden"),
        grad_agg=getattr(args, "s2_grad_agg", "group_mean"),
        plan_objective=getattr(args, "s2_plan_objective", "ade"),
        grpo_group=getattr(args, "s2_grpo_group", 8),
        grpo_gamma=getattr(args, "s2_grpo_gamma", 0.6),
        grpo_ade_coef=getattr(args, "s2_grpo_ade_coef", 0.1),
        grpo_reward=getattr(args, "s2_grpo_reward", "pdms"),
        grpo_normal=getattr(args, "s2_grpo_normal", False),
        grpo_normal_per_epoch=getattr(args, "s2_grpo_normal_per_epoch", 8),
        normal_plan_coef=getattr(args, "s2_normal_plan_coef", 0.0),
        normal_progress_coef=getattr(args, "s2_normal_progress_coef", 0.0),
        anchor_coef=getattr(args, "s2_anchor_coef", 0.0),
        anchor_per_epoch=getattr(args, "s2_anchor_per_epoch", 0),
        safety_coef=getattr(args, "s2_safety_coef", 0.0),
        safety_spec=getattr(args, "s2_safety_spec", ""),
        select=getattr(args, "s2_select", "val"),
        select_every=getattr(args, "s2_select_every", 5),
        train_prompt_a=getattr(args, "s2_train_pa", False),
        pa_lr=getattr(args, "s2_pa_lr", None),
    )
    cfg = Config(
        prompt=PromptConfig(length=args.s1_prompt_len),
        train=TrainConfig(pooling="mean"),
        eval=EvalConfig(),
        data=DataConfig(),
        stage2=s2cfg,
        device=args.device,
    )

    token_to_img: Dict[str, str] = {}
    for feat, tok in zip(train_features, train_ordered):
        if "image_path_tensor" in feat:
            token_to_img[tok] = decode_path_from_tensor(feat["image_path_tensor"])

    # DriveVLA features don't carry image_path_tensor — its backbone caches
    # AgentInput under the token string too, so passing the token as "img_path"
    # resolves correctly in prepare_input.  Fall back to the token for any
    # train frame that has no decoded path.
    for tok in train_ordered:
        if tok not in token_to_img or not token_to_img[tok]:
            token_to_img[tok] = tok

    train_set = set(train_ordered)
    all_records = (
        [FrameRecord(token=t, label=1, img_path=token_to_img.get(t, ""))
         for t in hard_tokens   if t in train_set] +
        [FrameRecord(token=t, label=0, img_path=token_to_img.get(t, ""))
         for t in normal_tokens if t in train_set]
    )
    missing_paths = [r.token for r in all_records if not r.img_path]
    if missing_paths:
        print(f"  WARNING: {len(missing_paths)} train tokens have no decoded image path")
    dataset = FrameDataset(all_records)

    # AlpaMayo's prepare_input reads from a token → AgentInput cache.  When
    # called the first time per token, the cache miss costs one fresh
    # SceneLoader.  Pre-populate in bulk for all training records.
    if backbone.__class__.__name__ == "AlpaMayoBackbone":
        n = backbone.populate_agent_input_cache(
            [r.token for r in all_records],
            data_root=getattr(args, "data_root", None) or
                      __import__("os").environ["OPENSCENE_DATA_ROOT"],
            data_split="trainval",
        )
        print(f"  [Stage2] Pre-populated AlpaMayo AgentInput cache: "
              f"{n}/{len(all_records)} tokens")

    # AlpaMayo: optional pooling override (--alpamayo-rep-pool).
    pool_mode = getattr(args, "alpamayo_rep_pool", "auto")
    if backbone.__class__.__name__ != "AlpaMayoBackbone":
        # Other backbones keep the default pooling.
        pool_mode = "auto"
    s2_extractor = Stage2Extractor(
        backbone=backbone,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        extract_layer=s2_layer,
        pooling="mean",
        pool_mode=pool_mode,
    )
    trainer = Stage2Trainer(
        agent=agent,
        s2_extractor=s2_extractor,
        dataset=dataset,
        cfg=cfg,
        d_star=d_star,
        train_features=train_features,
        train_targets=train_targets,
        out_dir=out_dir,
    )
    trainer.set_train_tokens(train_ordered)
    if anchor_features and s2cfg.anchor_coef > 0:
        trainer.set_anchors(anchor_features, anchor_targets)
        print(f"  [Stage2] {len(anchor_features)} anchor frames (coef={s2cfg.anchor_coef}, "
              f"per_epoch={s2cfg.anchor_per_epoch or 'all'})")

    hard_set_train = set(hard_tokens) & set(train_ordered)
    hard_fi  = [i for i, t in enumerate(train_ordered) if t in hard_set_train]
    hard_fl  = [train_features[i] for i in hard_fi]
    hard_tl  = [train_targets[i]  for i in hard_fi]

    # Build val_hard subset (for restore) when the caller supplied val tokens
    # and val_hard_tokens. Otherwise restore on val_ade.
    val_hard_fl: List[Dict] = []
    val_hard_tl: List[Dict] = []
    val_hard_ord: List[str] = []
    if val_ordered is not None and val_hard_tokens:
        val_hard_set = set(val_hard_tokens)
        val_hard_fl = [f for f, t in zip(val_features, val_ordered) if t in val_hard_set]
        val_hard_tl = [g for g, t in zip(val_targets,  val_ordered) if t in val_hard_set]
        val_hard_ord = [t for t in val_ordered if t in val_hard_set]
    use_val_hard = len(val_hard_fl) > 0
    # GRPO: restore by val-hard PDM reward (higher is better) when cached.
    use_val_pdms = (
        s2cfg.plan_objective == "grpo" and use_val_hard
        and any(trainer.rewarder.has(t) for t in val_hard_ord)
    )
    print(f"    Stage 2 restore metric: "
          f"{'val_hard_pdms' if use_val_pdms else 'val_hard_ade' if use_val_hard else 'val_ade (no val-hard tokens)'} "
          f"({len(val_hard_fl)} val-hard frames)")

    import copy

    def _snap():
        return {"pb": copy.deepcopy(prompt_b.state_dict()),
                "pa": prompt_a.tokens.detach().clone()}

    def _restore(state):
        prompt_b.load_state_dict(state["pb"])
        with torch.no_grad():
            prompt_a.tokens.copy_(state["pa"])

    best_metric = float("inf")
    best_state  = _snap()
    best_epoch  = 0
    eval_every  = max(1, s2cfg.epochs // 20)

    # pdms_gate: select by mean PDMS of (train-hard, val) frames, equal weight
    # per group; the un-prompted model is candidate "epoch -1".
    use_gate = s2cfg.select == "pdms_gate"
    if use_gate:
        hard_ord = [train_ordered[i] for i in hard_fi]

        def _sel_score(with_suffix: bool = True):
            parts = []
            if hard_fl:
                parts.append(trainer.evaluate_pdms(hard_fl, hard_tl, hard_ord, with_suffix))
            if val_features and val_ordered is not None:
                parts.append(trainer.evaluate_pdms(val_features, val_targets, val_ordered, with_suffix))
            parts = [p for p in parts if p == p]
            return (sum(parts) / len(parts) if parts else float("nan")), parts

        base_sel, base_parts = _sel_score(with_suffix=False)
        init_sel, init_parts = _sel_score(with_suffix=True)
        print(f"    [select] base (no prompt): sel={base_sel:.4f} (hard, val)={base_parts}")
        print(f"    [select] epoch 0 (PA + init PB): sel={init_sel:.4f} (hard, val)={init_parts}", flush=True)
        # Track the best trained checkpoint; the gate against base is applied
        # at the end so the best trained Prompt B is kept either way.
        best_metric, best_epoch = -init_sel, 0

    # train_loss: keep Prompt B from the epoch with the lowest mean training
    # L_plan, as run_baseline does for the suffix (state after that epoch's step).
    use_train_sel = s2cfg.select == "train_loss"
    best_train, best_train_state, best_train_epoch = float("inf"), None, 0
    for epoch in range(s2cfg.epochs):
        metrics = trainer.train_epoch(epoch)
        if use_train_sel and metrics["plan"] < best_train:
            best_train, best_train_epoch = metrics["plan"], epoch + 1
            best_train_state = _snap()
        if use_gate and ((epoch + 1) % s2cfg.select_every == 0 or (epoch + 1) == s2cfg.epochs):
            sel, parts = _sel_score(with_suffix=True)
            if -sel < best_metric:
                best_metric = -sel
                best_state  = _snap()
                best_epoch  = epoch + 1
            print(f"    [select] epoch {epoch+1}: sel={sel:.4f} (hard, val)={[round(p, 4) for p in parts]}"
                  f"  best@{best_epoch}={-best_metric:.4f} base={base_sel:.4f}", flush=True)
        if (epoch + 1) % eval_every == 0 or (epoch + 1) == s2cfg.epochs:
            val_ade  = trainer.evaluate_ade(val_features, val_targets, with_suffix=True)
            hard_ade = trainer.evaluate_ade(hard_fl, hard_tl, with_suffix=True)
            val_hard_pdms = float("nan")
            if use_val_pdms:
                val_hard_ade = trainer.evaluate_ade(val_hard_fl, val_hard_tl, with_suffix=True)
                val_hard_pdms = trainer.evaluate_pdms(val_hard_fl, val_hard_tl, val_hard_ord)
                cand = -val_hard_pdms
            elif use_val_hard:
                val_hard_ade = trainer.evaluate_ade(val_hard_fl, val_hard_tl, with_suffix=True)
                cand = val_hard_ade
            else:
                val_hard_ade = float("nan")
                cand = val_ade
            # Safety surrogate on every val frame (hard and normal), same weight as in training.
            val_safe = float("nan")
            if trainer.safety_geom is not None and val_ordered is not None:
                val_safe = trainer.evaluate_safety(val_features, val_targets, val_ordered)
                cand = cand + s2cfg.safety_coef * val_safe
            if not use_gate and cand < best_metric:
                best_metric = cand
                best_state  = _snap()
                best_epoch  = epoch + 1
            tag = ("-sel_pdms" if use_gate else "-val_hard_pdms" if use_val_pdms
                   else "val_hard" if use_val_hard else "val")
            print(f"    S2 epoch {epoch+1}/{s2cfg.epochs} "
                  f"L_plan={metrics['plan']:.3f} L_dir={metrics.get('dir',0.0):.2e} "
                  f"L_reg={metrics.get('reg',0.0):.2e} "
                  f"ADE={metrics['ade']:.3f} "
                  + (f"reward={metrics['reward']:.3f} " if "reward" in metrics else "")
                  + (f"L_safe={metrics['safe']:.3f} " if "safe" in metrics else "")
                  + (f"L_anchor={metrics['anchor']:.3f} " if "anchor" in metrics else "")
                  + (f"reward_n={metrics['reward_normal']:.3f} " if "reward_normal" in metrics else "")
                  + f"hard_ade={hard_ade:.3f} val_ade={val_ade:.3f}"
                  + (f" val_hard_ade={val_hard_ade:.3f}" if use_val_hard else "")
                  + (f" val_hard_pdms={val_hard_pdms:.3f}" if use_val_pdms else "")
                  + (f" val_safe={val_safe:.3f}" if val_safe == val_safe else "")
                  + (f"  [best@{best_epoch} ({tag})={best_metric:.3f}]" if best_epoch else ""), flush=True)

    # Restore best-val Prompt B before final checkpoint (unless caller opted out).
    if use_gate:
        if best_epoch < s2cfg.epochs:
            _restore(best_state)
        # Prompt B now holds the best trained checkpoint; gated means it did
        # not beat the un-prompted model, so the runner deploys no prompt
        # (the checkpoint is still saved, flagged).
        trainer.gated = not (-best_metric > base_sel)
        print(f"    [select] best Prompt B: epoch {best_epoch} (sel={-best_metric:.4f}, base={base_sel:.4f})"
              + ("  → GATED: no prompt deployed" if trainer.gated else ""))
    elif use_train_sel:
        _restore(best_train_state)
        print(f"    Kept Prompt B from epoch {best_train_epoch} (lowest train L_plan={best_train:.3f})")
    elif getattr(args, "s2_no_val_restore", False):
        print(f"    Skipped val-restore (kept PB from final epoch {s2cfg.epochs}).")
    elif best_epoch and best_epoch < s2cfg.epochs:
        _restore(best_state)
        tag = "-val_hard_pdms" if use_val_pdms else "val_hard_ade" if use_val_hard else "val_ade"
        print(f"    Restored Prompt B from epoch {best_epoch} ({tag}={best_metric:.3f})")
    trainer.save_checkpoint(s2cfg.epochs)
    try:
        trainer.plot_loss_curve()
    except Exception as e:
        print(f"  WARNING: stage2 loss curve failed: {e}")

    return s2_extractor, trainer


# ── ADE evaluation ────────────────────────────────────────────────────────────

@torch.no_grad()
def eval_ade(
    agent,
    features: List[Dict],
    targets:  List[Dict],
    tokens:   List[str],
    suffix:   Optional[torch.Tensor],
    text_notice: Optional[str] = None,
) -> Dict[str, float]:
    """Per-token ADE evaluation. Returns {token: ade}."""
    results = {}
    agent.eval()
    for feat, tgt, tok in zip(features, targets, tokens):
        pred = agent.forward(feat, tgt, None, suffix, text_notice=text_notice)
        target_traj = tgt["trajectory"].to(pred["pred_traj"].dtype)
        if target_traj.dim() == 2:
            target_traj = target_traj.unsqueeze(0)
        ade = torch.norm(
            pred["pred_traj"][:, :, :2] - target_traj[:, :, :2], dim=-1
        ).mean().item()
        results[tok] = ade
        torch.cuda.empty_cache()
    return results


# ── Selective CLAP evaluation ─────────────────────────────────────────────────

def eval_selective_clap(
    agent,
    features:        List[Dict],
    targets:         List[Dict],
    tokens:          List[str],
    token_poses:     Dict[str, Tuple[float, float]],
    hard_centroid:   Tuple[float, float],
    radius_m:        float,
    clap_suffix:     torch.Tensor,
    baseline_suffix: torch.Tensor,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Spatially-gated ADE evaluation.

    Tokens within ``radius_m`` of ``hard_centroid`` use ``clap_suffix``;
    all others fall back to ``baseline_suffix``.

    Returns:
        ade_dict     : {token: ade}
        routing_dict : {token: "clap" | "baseline" | "no_pose"}
    """
    import math
    cx, cy = hard_centroid
    ade_results: Dict[str, float] = {}
    routing:     Dict[str, str]   = {}
    agent.eval()
    for feat, tgt, tok in zip(features, targets, tokens):
        pose = token_poses.get(tok)
        if pose is None:
            suffix       = baseline_suffix
            routing[tok] = "no_pose"
        else:
            dist = math.hypot(pose[0] - cx, pose[1] - cy)
            if dist <= radius_m:
                suffix       = clap_suffix
                routing[tok] = "clap"
            else:
                suffix       = baseline_suffix
                routing[tok] = "baseline"
        pred = agent.forward(feat, tgt, None, suffix)
        target_traj = tgt["trajectory"].to(pred["pred_traj"].dtype)
        if target_traj.dim() == 2:
            target_traj = target_traj.unsqueeze(0)
        ade = torch.norm(
            pred["pred_traj"][:, :, :2] - target_traj[:, :, :2], dim=-1
        ).mean().item()
        ade_results[tok] = ade
        torch.cuda.empty_cache()
    return ade_results, routing


# ── Baseline (unconstrained suffix) ──────────────────────────────────────────

def run_baseline(
    backbone,
    k:              int,
    train_features: List[Dict],
    train_targets:  List[Dict],
    epochs:         int,
    lr:             float,
    device:         str,
    grad_clip:      Optional[float] = None,
    suffix_reg:     float = 0.0,
) -> torch.Tensor:
    """Train a raw suffix [1, k, d_llm] with ADE loss. Returns best suffix.

    Args:
        grad_clip   : if not None, clip the suffix gradient norm to this
                      value after per-token grads are averaged.
        suffix_reg  : if > 0, adds an L2 penalty ``suffix_reg * mean(suffix²)``
                      to the per-token loss.
    """
    import torch.optim as optim
    from helper import compute_combined_loss

    agent       = backbone.agent
    d_llm       = backbone.d_llm
    if backbone.__class__.__name__ == "ReCogDriveBackbone":
        init = torch.randn(1, k, d_llm, device=device, dtype=backbone.model_dtype)
    else:
        init = torch.randn(1, k, d_llm, device=device, dtype=torch.float32) * 0.02
    suffix      = torch.nn.Parameter(init).requires_grad_(True)
    optimizer   = optim.Adam([suffix], lr=lr)
    scheduler   = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_loss   = float("inf")
    best_suffix = suffix.detach().clone()

    agent.train()
    for epoch in range(epochs):
        grads, total = [], 0.0
        for feat, tgt in zip(train_features, train_targets):
            optimizer.zero_grad()
            pred = agent.forward(feat, tgt, None, suffix)
            target_traj = tgt["trajectory"].to(pred["pred_traj"].dtype)
            loss, _, _ = compute_combined_loss(pred["pred_traj"], target_traj)
            if suffix_reg > 0:
                loss = loss + suffix_reg * torch.mean(suffix.float() ** 2)
            loss.backward()
            if suffix.grad is not None:
                grads.append(suffix.grad.clone().detach())
            total += loss.item()
            del pred, loss
            torch.cuda.empty_cache()
        if grads:
            suffix.grad = torch.stack(grads).mean(dim=0)
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_([suffix], max_norm=grad_clip)
            optimizer.step()
        scheduler.step()
        avg = total / max(len(train_features), 1)
        if avg < best_loss:
            best_loss   = avg
            best_suffix = suffix.detach().clone()
        if (epoch + 1) % 20 == 0:
            print(f"    Baseline epoch {epoch+1}/{epochs}  loss={avg:.3f}")

    agent.eval()
    return best_suffix
