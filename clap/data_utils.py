"""
data_utils.py — Data loading and training-set selection helpers.

Functions
---------
_set_seed                  Deterministic seeding for random / numpy / torch.
_select_train_tokens       Random route+frame sampling from a roadblock.
_select_train_tokens_geo   Geo-proximity route ranking variant.
_build_features            Load navsim features for a token list.
_get_ego_poses             Load global (x, y) ego-poses from SceneLoader.
_load_cached_ade           Load pre-computed baseline ADE from JSON cache.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Seed ──────────────────────────────────────────────────────────────────────

def _set_seed(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ── Training-set route / frame selectors ─────────────────────────────────────

def _select_train_tokens(
    scenarios:  Dict[str, List[str]],
    max_routes: Optional[int],
    max_frames: Optional[int],
    rng:        "random.Random",
) -> Tuple[List[str], Dict]:
    """
    Select tokens from a roadblock's scenarios for training.

    1. If ``max_routes`` is set and the roadblock has more routes, randomly
       sample ``max_routes`` routes.
    2. Concatenate tokens from selected routes (preserving within-route order).
    3. If ``max_frames`` is set and total tokens exceed it, randomly sample
       ``max_frames`` tokens from the combined list.
    """
    route_ids    = list(scenarios.keys())
    total_routes = len(route_ids)

    if max_routes is not None and total_routes > max_routes:
        route_ids = rng.sample(route_ids, max_routes)
        route_ids.sort()
    used_routes = len(route_ids)

    tokens: List[str] = []
    for rid in route_ids:
        tokens.extend(scenarios[rid])

    total_before = len(tokens)
    frame_capped = False
    if max_frames is not None and len(tokens) > max_frames:
        tokens = rng.sample(tokens, max_frames)
        frame_capped = True

    info = {
        "total_routes":      total_routes,
        "used_routes":       used_routes,
        "route_ids":         route_ids,
        "tokens_before_cap": total_before,
        "tokens_after_cap":  len(tokens),
        "frame_capped":      frame_capped,
        "selection_method":  "random",
    }
    return tokens, info


def _select_train_tokens_geo(
    scenarios:    Dict[str, List[str]],
    tv_positions: Dict[str, Tuple[float, float]],
    ts_positions: Dict[str, Tuple[float, float]],
    max_routes:   Optional[int],
    max_frames:   Optional[int],
    rng:          "random.Random",
) -> Tuple[List[str], Dict]:
    """
    Select training routes ranked by geographic proximity to test tokens.

    For each trainval route the mean nearest-neighbour distance from the
    route's token positions to the set of test token positions is computed.
    The ``max_routes`` closest routes are kept, giving maximum spatial overlap
    with the held-out test region.

    Falls back to random sampling when positions are unavailable or
    no route limit is set.
    """
    route_ids    = list(scenarios.keys())
    total_routes = len(route_ids)
    geo_scores: Dict[str, float] = {}

    ts_pts = (
        np.array(list(ts_positions.values()), dtype=float)
        if ts_positions else None
    )

    if (
        ts_pts is not None and len(ts_pts) > 0
        and max_routes is not None and total_routes > max_routes
    ):
        for rid in route_ids:
            route_pts = np.array(
                [tv_positions[t] for t in scenarios[rid] if t in tv_positions],
                dtype=float,
            )
            if len(route_pts) == 0:
                geo_scores[rid] = float("inf")
            else:
                diffs = route_pts[:, np.newaxis, :] - ts_pts[np.newaxis, :, :]
                dists = np.linalg.norm(diffs, axis=2)          # (n_route, n_test)
                geo_scores[rid] = float(dists.min(axis=1).mean())

        route_ids = sorted(route_ids, key=lambda r: geo_scores.get(r, float("inf")))
        route_ids = route_ids[:max_routes]
        route_ids.sort()
    elif max_routes is not None and total_routes > max_routes:
        route_ids = rng.sample(route_ids, max_routes)
        route_ids.sort()

    used_routes = len(route_ids)
    tokens: List[str] = []
    for rid in route_ids:
        tokens.extend(scenarios[rid])

    total_before = len(tokens)
    frame_capped = False
    if max_frames is not None and len(tokens) > max_frames:
        tokens = rng.sample(tokens, max_frames)
        frame_capped = True

    info = {
        "total_routes":      total_routes,
        "used_routes":       used_routes,
        "route_ids":         route_ids,
        "tokens_before_cap": total_before,
        "tokens_after_cap":  len(tokens),
        "frame_capped":      frame_capped,
        "geo_scores":        {k: round(v, 2) for k, v in geo_scores.items()},
        "selection_method":  "geo",
    }
    return tokens, info


# ── Feature builder ───────────────────────────────────────────────────────────

def _build_features(
    agent,
    tokens:     List[str],
    data_root:  str,
    data_split: str,
) -> Tuple[List[Dict], List[Dict], List[str]]:
    """Load navsim Dataset features for ``tokens``. Returns (feats, tgts, ordered)."""
    from navsim.common.dataloader import SceneLoader, SceneFilter
    from navsim.common.dataclasses import SensorConfig
    from navsim.planning.training.dataset import Dataset
    from torch.utils.data import DataLoader as DL

    root = Path(data_root)
    sl = SceneLoader(
        sensor_blobs_path=root / "sensor_blobs" / data_split,
        data_path=root / "navsim_logs" / data_split,
        scene_filter=SceneFilter(
            tokens=tokens, num_history_frames=4, num_future_frames=10,
            frame_interval=1, has_route=True,
        ),
        sensor_config=SensorConfig.build_all_sensors(include=[3]),
        load_image_path=True,
    )
    ds = Dataset(
        scene_loader=sl,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        force_cache_computation=True,
        is_decoder=False,
    )
    token_set = set(tokens)
    feats, tgts, ordered = [], [], []
    for tok, feat, tgt in DL(ds, batch_size=1, shuffle=False):
        t = tok[0]
        if t not in token_set:
            continue
        for k, v in feat.items():
            if isinstance(v, torch.Tensor):
                feat[k] = v.cuda()
        for k, v in tgt.items():
            if isinstance(v, torch.Tensor):
                tgt[k] = v.cuda()
        feats.append(feat)
        tgts.append(tgt)
        ordered.append(t)
    return feats, tgts, ordered


def _build_features_rainaug(
    agent,
    tokens:     List[str],
    data_root:  str,
    data_split: str,
    rain_substitute,           # callable(agent_input, base_token, data_split)
    split_rain_token,          # callable(tok) -> (base_token, is_rain)
) -> Tuple[List[Dict], List[Dict], List[str]]:
    """Variant of ``_build_features`` that handles ``__rain`` token suffixes
    by deep-copying the base agent_input and substituting cam_f0 before
    the navsim feature builders see it.

    Implementation strategy:
      1. SceneLoader is built from the deduplicated BASE token list (so
         only real navsim tokens are loaded).
      2. For each iteration of the navsim Dataset over base tokens, we
         build features once with the clean cam_f0 (yielding the base
         feature) — and once with cam_f0 substituted (yielding the
         __rain feature) if any rain twin was requested for that base.
      3. We re-build per-token feature dicts by manually instantiating
         the navsim feature builders against the (mutated) AgentInput,
         bypassing the cached Dataset path.

    This is slower than the cached _build_features path because each
    rain twin needs an independent feature build — but functionally
    correct and matches the semantics of alpamayo's rainaug pipeline.
    """
    import copy as _copy
    from navsim.common.dataloader import SceneLoader, SceneFilter
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataclasses import Trajectory  # noqa: F401  (used by feature builders)

    root = Path(data_root)

    # Deduplicate base tokens for SceneLoader.
    base_tokens: List[str] = []
    seen = set()
    base_to_requested: Dict[str, List[str]] = {}
    for t in tokens:
        base, _is = split_rain_token(t)
        if base not in seen:
            seen.add(base); base_tokens.append(base)
        base_to_requested.setdefault(base, []).append(t)

    sl = SceneLoader(
        sensor_blobs_path=root / "sensor_blobs" / data_split,
        data_path=root / "navsim_logs" / data_split,
        scene_filter=SceneFilter(
            tokens=base_tokens, num_history_frames=4, num_future_frames=10,
            frame_interval=1, has_route=True,
        ),
        sensor_config=SensorConfig.build_all_sensors(include=[3]),
        load_image_path=True,
    )
    loaded = set(sl.tokens)

    feature_builders = agent.get_feature_builders()
    target_builders  = agent.get_target_builders()

    def _build_one(agent_input, scene):
        feat = {}
        for fb in feature_builders:
            feat.update(fb.compute_features(agent_input))
        tgt = {}
        for tb in target_builders:
            tgt.update(tb.compute_targets(scene))
        for k, v in feat.items():
            if isinstance(v, torch.Tensor):
                feat[k] = v.unsqueeze(0).cuda() if v.dim() == feat[k].dim() else v.cuda()
        for k, v in tgt.items():
            if isinstance(v, torch.Tensor):
                tgt[k] = v.unsqueeze(0).cuda() if v.dim() == tgt[k].dim() else v.cuda()
        return feat, tgt

    feats, tgts, ordered = [], [], []
    for base in base_tokens:
        if base not in loaded:
            continue
        try:
            base_ai = sl.get_agent_input_from_token(base)
            scene   = sl.get_scene_from_token(base)
        except Exception as exc:
            print(f"  [recogdrive rainaug] skip base {base}: {exc}")
            continue
        for requested_tok in base_to_requested[base]:
            _, is_rain = split_rain_token(requested_tok)
            if is_rain:
                ai = _copy.deepcopy(base_ai)
                rain_substitute(ai, base, data_split)
            else:
                ai = base_ai
            try:
                feat, tgt = _build_one(ai, scene)
            except Exception as exc:
                print(f"  [recogdrive rainaug] skip {requested_tok}: {exc}")
                continue
            feats.append(feat)
            tgts.append(tgt)
            ordered.append(requested_tok)

    return feats, tgts, ordered


# ── Ego-pose loader ───────────────────────────────────────────────────────────

def _get_ego_poses(
    tokens:     List[str],
    data_root:  str,
    data_split: str,
) -> Dict[str, Tuple[float, float]]:
    """Return {token: (global_x, global_y)} from a no-sensor SceneLoader."""
    from navsim.common.dataloader import SceneLoader, SceneFilter
    from navsim.common.dataclasses import SensorConfig

    root = Path(data_root)
    sl = SceneLoader(
        sensor_blobs_path=root / "sensor_blobs" / data_split,
        data_path=root / "navsim_logs" / data_split,
        scene_filter=SceneFilter(
            tokens=tokens, num_history_frames=4, num_future_frames=10,
            frame_interval=1, has_route=True,
        ),
        sensor_config=SensorConfig.build_no_sensors(),
        load_image_path=False,
    )
    poses: Dict[str, Tuple[float, float]] = {}
    for tok in tokens:
        try:
            scene = sl.get_scene_from_token(tok)
            frame = scene.frames[scene.scene_metadata.num_history_frames - 1]
            x, y, _ = frame.ego_status.ego_pose
            poses[tok] = (float(x), float(y))
        except Exception:
            pass
    return poses


# ── Pre-computed baseline ADE cache ──────────────────────────────────────────

def _load_cached_ade(
    baseline_ade_dir: Optional[str],
    roadblock_id:     str,
    split:            str,
    tokens:           List[str],
) -> Optional[Dict[str, float]]:
    """
    Try to load baseline ADE scores from a pre-computed cache file.

    Returns a {token: ade} dict restricted to ``tokens`` if the cache exists
    and contains all requested tokens, otherwise returns None (caller falls
    back to on-the-fly computation).

    Cache files are expected at:
        <baseline_ade_dir>/<roadblock_id>_<split>.json
    as written by precompute_baseline_ade.py.
    """
    if not baseline_ade_dir:
        return None
    cache_file = Path(baseline_ade_dir) / f"{roadblock_id}_{split}.json"
    if not cache_file.exists():
        return None
    with open(cache_file) as f:
        record = json.load(f)
    cached: Dict[str, float] = record.get("ade_scores", {})
    missing = [t for t in tokens if t not in cached]
    if missing:
        print(f"  [ADE cache] {len(missing)}/{len(tokens)} tokens missing "
              f"in {cache_file.name} — falling back to on-the-fly computation")
        return None
    return {t: cached[t] for t in tokens}
