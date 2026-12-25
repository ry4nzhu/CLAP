"""
auto_label.py — Frame-Level Safety Metric.

Automatically splits a roadblock's frames into hard / normal classes by
running baseline inference (no suffix) and analysing the per-frame ADE.

Four labelling strategies are supported:

  threshold  — hard if ADE > fixed threshold (default 1.5 m)
  percentile — hard if ADE >= p-th percentile (default top-30%)
  kmeans     — K-means(K=2) on ADE; high-ADE cluster = hard
  segment    — find contiguous runs of high-ADE frames (temporally ordered);
               gaps ≤ gap_fill frames are bridged; only runs ≥ min_seg_len kept.
               Initial flagging uses the threshold or percentile criterion.

All strategies return a consistent (hard_tokens, normal_tokens, info) triple.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np


# ── Default thresholds ────────────────────────────────────────────────────────
DEFAULT_THRESHOLD  = 1.5   # metres (typical ADE threshold in nav benchmarks)
DEFAULT_PERCENTILE = 70    # top-30% by ADE → hard  (100 - percentile = hard %)


# ── ADE computation ───────────────────────────────────────────────────────────

@torch.no_grad()
def compute_baseline_ade(
    agent,
    features: List[Dict],
    targets:  List[Dict],
    tokens:   List[str],
    device:   str = "cuda",
) -> Dict[str, float]:
    """
    Run baseline inference (no suffix) and return {token: ADE} for every frame.

    Args:
        agent    : Initialised ReCogDriveAgent (backbone + action head).
        features : List of feature dicts from navsim Dataset.
        targets  : List of target dicts containing 'trajectory'.
        tokens   : Token strings corresponding to features/targets.
        device   : Torch device string.

    Returns:
        Dict mapping each token to its scalar ADE (mean L2 over waypoints).
    """
    agent.eval()
    results: Dict[str, float] = {}
    for feat, tgt, tok in zip(features, targets, tokens):
        pred = agent.forward(feat, tgt, None, None)
        target_traj = tgt["trajectory"].to(pred["pred_traj"].dtype)
        if target_traj.dim() == 2:
            target_traj = target_traj.unsqueeze(0)
        ade = torch.norm(
            pred["pred_traj"][:, :, :2] - target_traj[:, :, :2], dim=-1
        ).mean().item()
        results[tok] = ade
        torch.cuda.empty_cache()
    return results


# ── Labelling strategies ──────────────────────────────────────────────────────

def _label_threshold(
    tokens: List[str],
    ade:    Dict[str, float],
    threshold: float,
) -> Tuple[List[str], List[str], Dict]:
    hard   = [t for t in tokens if ade.get(t, 0.0) >  threshold]
    normal = [t for t in tokens if ade.get(t, 0.0) <= threshold]
    return hard, normal, {"threshold": threshold,
                          "mean_hard_ade":   float(np.mean([ade[t] for t in hard]))   if hard   else 0.0,
                          "mean_normal_ade": float(np.mean([ade[t] for t in normal])) if normal else 0.0}


def _label_percentile(
    tokens: List[str],
    ade:    Dict[str, float],
    percentile: float,
) -> Tuple[List[str], List[str], Dict]:
    scores  = np.array([ade.get(t, 0.0) for t in tokens])
    cutoff  = float(np.percentile(scores, percentile))
    hard    = [t for t, s in zip(tokens, scores) if s >= cutoff]
    normal  = [t for t, s in zip(tokens, scores) if s <  cutoff]
    return hard, normal, {"percentile": percentile, "cutoff": cutoff,
                          "mean_hard_ade":   float(scores[scores >= cutoff].mean()) if hard   else 0.0,
                          "mean_normal_ade": float(scores[scores <  cutoff].mean()) if normal else 0.0}


def _label_kmeans(
    tokens:     List[str],
    ade:        Dict[str, float],
    n_clusters: int = 2,
) -> Tuple[List[str], List[str], Dict]:
    from sklearn.cluster import KMeans

    scores = np.array([ade.get(t, 0.0) for t in tokens]).reshape(-1, 1)
    km     = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = km.fit_predict(scores)
    # Identify high-ADE cluster
    cluster_means = {c: float(scores[labels == c].mean()) for c in range(n_clusters)}
    hard_cluster  = max(cluster_means, key=cluster_means.__getitem__)
    hard   = [t for t, lbl in zip(tokens, labels) if lbl == hard_cluster]
    normal = [t for t, lbl in zip(tokens, labels) if lbl != hard_cluster]
    return hard, normal, {"n_clusters": n_clusters,
                          "cluster_means": cluster_means,
                          "hard_cluster": int(hard_cluster)}


def _label_segment(
    tokens:      List[str],
    ade:         Dict[str, float],
    threshold:   float,
    percentile:  float,
    base_method: str = "threshold",
    min_seg_len: int = 3,
    gap_fill:    int = 2,
) -> Tuple[List[str], List[str], Dict]:
    """
    Identify hard frames as contiguous road segments with elevated ADE.

    Algorithm:
    1. Flag each frame whose ADE exceeds ``threshold`` (or the ``percentile``-th
       percentile if ``base_method="percentile"``).
    2. Bridge isolated gaps: if two flagged frames are separated by ≤ ``gap_fill``
       unflagged frames, fill the gap so the segment is contiguous.
    3. Discard any resulting segment shorter than ``min_seg_len`` frames.

    The token order is assumed to reflect temporal/spatial ordering along the route
    (as produced by the navsim SceneLoader).
    """
    scores = np.array([ade.get(t, 0.0) for t in tokens])

    # ── Step 1: initial per-frame flagging ────────────────────────────────
    if base_method == "percentile":
        cutoff  = float(np.percentile(scores, percentile))
        flagged = scores >= cutoff
    else:  # threshold
        flagged = scores > threshold

    flagged = flagged.copy()

    # ── Step 2: fill small gaps ───────────────────────────────────────────
    if gap_fill > 0:
        i = 0
        while i < len(flagged):
            if not flagged[i]:
                # How long is this unflagged run?
                j = i
                while j < len(flagged) and not flagged[j]:
                    j += 1
                gap_len = j - i
                if gap_len <= gap_fill:
                    # Check that both sides have a flagged frame
                    left_ok  = i > 0 and flagged[i - 1]
                    right_ok = j < len(flagged) and flagged[j]
                    if left_ok and right_ok:
                        flagged[i:j] = True
                i = j
            else:
                i += 1

    # ── Step 3: extract contiguous runs and filter by length ──────────────
    hard_mask       = np.zeros(len(tokens), dtype=bool)
    valid_segments  = []
    run_start       = None

    for i, f in enumerate(np.append(flagged, False)):   # sentinel at end
        if f and run_start is None:
            run_start = i
        elif not f and run_start is not None:
            length = i - run_start
            if length >= min_seg_len:
                hard_mask[run_start:i] = True
                valid_segments.append({
                    "start":    run_start,
                    "end":      i - 1,
                    "length":   length,
                    "mean_ade": float(scores[run_start:i].mean()),
                    "max_ade":  float(scores[run_start:i].max()),
                })
            run_start = None

    hard   = [t for t, m in zip(tokens, hard_mask) if m]
    normal = [t for t, m in zip(tokens, hard_mask) if not m]

    return hard, normal, {
        "base_method":    base_method,
        "base_threshold": threshold,
        "base_percentile": percentile,
        "min_seg_len":    min_seg_len,
        "gap_fill":       gap_fill,
        "n_segments":     len(valid_segments),
        "segments":       valid_segments,
        "mean_hard_ade":   float(scores[hard_mask].mean())  if hard   else 0.0,
        "mean_normal_ade": float(scores[~hard_mask].mean()) if normal else 0.0,
    }


# ── Public API ────────────────────────────────────────────────────────────────

def auto_label(
    tokens:      List[str],
    ade_scores:  Dict[str, float],
    method:      str   = "percentile",
    threshold:   float = DEFAULT_THRESHOLD,
    percentile:  float = DEFAULT_PERCENTILE,
    n_clusters:  int   = 2,
    min_hard:    int   = 3,
    min_normal:  int   = 3,
    # segment-method parameters (ignored for other methods)
    seg_base_method: str = "threshold",
    seg_min_len:     int = 3,
    seg_gap_fill:    int = 2,
) -> Tuple[Optional[List[str]], Optional[List[str]], Dict]:
    """
    Split tokens into hard / normal classes based on baseline ADE.

    Args:
        tokens      : List of token strings to classify (must be in temporal order
                      for method="segment").
        ade_scores  : {token: ADE} from compute_baseline_ade().
        method      : "threshold" | "percentile" | "kmeans" | "segment".
        threshold   : ADE cutoff for method="threshold" or segment base flagging.
        percentile  : Percentile for method="percentile" (default 70 → top 30% = hard)
                      or segment base flagging when seg_base_method="percentile".
        n_clusters  : Number of clusters for method="kmeans".
        min_hard    : Minimum hard frames required (returns None if not met).
        min_normal  : Minimum normal frames required (returns None if not met).
        seg_base_method : Initial flagging for "segment": "threshold" or "percentile".
        seg_min_len : Minimum contiguous run length to count as a hard segment.
        seg_gap_fill: Bridge gaps ≤ this many frames between flagged runs.

    Returns:
        (hard_tokens, normal_tokens, info)
        hard_tokens / normal_tokens are None if class sizes are too small.
    """
    # Only label tokens that were actually evaluated
    tokens = [t for t in tokens if t in ade_scores]

    if method == "threshold":
        hard, normal, info = _label_threshold(tokens, ade_scores, threshold)
    elif method == "percentile":
        hard, normal, info = _label_percentile(tokens, ade_scores, percentile)
    elif method == "kmeans":
        if len(tokens) < n_clusters:
            return None, None, {"error": "too few tokens for kmeans"}
        hard, normal, info = _label_kmeans(tokens, ade_scores, n_clusters)
    elif method == "segment":
        hard, normal, info = _label_segment(
            tokens, ade_scores,
            threshold=threshold,
            percentile=percentile,
            base_method=seg_base_method,
            min_seg_len=seg_min_len,
            gap_fill=seg_gap_fill,
        )
    else:
        raise ValueError(f"Unknown auto-label method: {method!r}")

    info.update({
        "method":     method,
        "n_hard":     len(hard),
        "n_normal":   len(normal),
        "n_total":    len(tokens),
        "mean_ade":   float(np.mean(list(ade_scores.values()))) if ade_scores else 0.0,
    })

    if len(hard) < min_hard or len(normal) < min_normal:
        info["skipped"] = (
            f"too few hard ({len(hard)}<{min_hard}) "
            f"or normal ({len(normal)}<{min_normal})"
        )
        return None, None, info

    return hard, normal, info


def auto_label_from_roadblock(
    agent,
    roadblock_id:    str,
    trainval_json:   str,
    data_root:       str,
    data_split:      str = "trainval",
    scenario_idx:    int = 0,
    method:          str   = "percentile",
    threshold:       float = DEFAULT_THRESHOLD,
    percentile:      float = DEFAULT_PERCENTILE,
    n_clusters:      int   = 2,
    min_hard:        int   = 3,
    min_normal:      int   = 3,
    device:          str   = "cuda",
) -> Tuple[Optional[List[str]], Optional[List[str]], Dict[str, float], Dict]:
    """
    Full pipeline: load tokens → build navsim features → compute ADE → auto-label.

    Returns:
        hard_tokens   : List[str] or None
        normal_tokens : List[str] or None
        ade_scores    : {token: ADE}
        info          : Labelling metadata dict
    """
    import json
    from pathlib import Path
    from navsim.common.dataloader import SceneLoader, SceneFilter
    from navsim.common.dataclasses import SensorConfig
    from navsim.planning.training.dataset import Dataset
    from torch.utils.data import DataLoader

    # Load tokens for this roadblock/scenario
    with open(trainval_json) as f:
        rb_data = json.load(f)
    scenarios = rb_data.get(str(roadblock_id), {})
    if not scenarios:
        return None, None, {}, {"error": f"roadblock {roadblock_id} not in {trainval_json}"}

    scenario_keys = list(scenarios.keys())
    if scenario_idx >= len(scenario_keys):
        return None, None, {}, {"error": f"scenario_idx {scenario_idx} out of range"}

    all_tokens = scenarios[scenario_keys[scenario_idx]]
    if not all_tokens:
        return None, None, {}, {"error": "empty token list"}

    # Build navsim features
    root = Path(data_root)
    scene_filter = SceneFilter(
        tokens=all_tokens,
        num_history_frames=4, num_future_frames=10,
        frame_interval=1, has_route=True,
    )
    scene_loader = SceneLoader(
        sensor_blobs_path=root / "sensor_blobs" / data_split,
        data_path=root / "navsim_logs" / data_split,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_all_sensors(include=[3]),
        load_image_path=True,
    )
    feat_dataset = Dataset(
        scene_loader=scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        force_cache_computation=True,
        is_decoder=False,
    )
    token_set = set(all_tokens)
    features, targets, loaded_tokens = [], [], []
    for tok, feat, tgt in DataLoader(feat_dataset, batch_size=1, shuffle=False):
        t = tok[0]
        if t not in token_set:
            continue
        for k, v in feat.items():
            if isinstance(v, torch.Tensor): feat[k] = v.to(device)
        for k, v in tgt.items():
            if isinstance(v, torch.Tensor): tgt[k] = v.to(device)
        features.append(feat); targets.append(tgt); loaded_tokens.append(t)

    if not features:
        return None, None, {}, {"error": "no tokens loaded from navsim dataset"}

    # Compute baseline ADE
    ade_scores = compute_baseline_ade(agent, features, targets, loaded_tokens, device)

    # Auto-label
    hard, normal, info = auto_label(
        tokens=loaded_tokens,
        ade_scores=ade_scores,
        method=method,
        threshold=threshold,
        percentile=percentile,
        n_clusters=n_clusters,
        min_hard=min_hard,
        min_normal=min_normal,
    )
    info["scenario_key"] = scenario_keys[scenario_idx]
    info["n_loaded"]     = len(loaded_tokens)

    return hard, normal, ade_scores, info
