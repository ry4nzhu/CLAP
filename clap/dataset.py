"""
dataset.py — Token registry and scene loading for the contrastive experiment.

Responsibilities:
  - Assign hard / normal labels to frame tokens.
  - Load sensor image paths via navsim SceneLoader.
  - Provide a FrameDataset usable with the BalancedBatchSampler.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

# ── Built-in example labels (roadblock 19523) ────────────────────────────────
# Hard frames: contain a visible stop sign.
_HARD_TOKENS_19523: List[str] = [
    "cb6554d1127055f4",
    "3cba2aa89638527a",
    "b9a1ed8438585cb1",
    "bd8c0190c3e750d3",
    "63bc1667d514508c",
    "00c3e437e1a05460",
    "ddf66875490f5537",
    "9528cb3419835278",
    "280b9c180c155048",
    "a806db85323754d1",
]

# All 63 tokens (hard + normal)
_SCENARIO_442_TOKENS: List[str] = [
    # hard (stop sign visible)
    "cb6554d1127055f4", "3cba2aa89638527a", "b9a1ed8438585cb1",
    "bd8c0190c3e750d3", "63bc1667d514508c", "00c3e437e1a05460",
    "ddf66875490f5537", "9528cb3419835278", "280b9c180c155048",
    "a806db85323754d1",
    # normal (no stop sign)
    "59e49020bdf15296", "8a394f49bc0553d4", "e55c46bfb2a25f84",
    "9986e5c5f5625ceb", "61c66139dbb25f0d", "d850f4ed915754c6",
    "4453ef40b96d5206", "e2c3cf47cf1d590f", "cf5d2d0245335b2d",
    "9d057a7dcae85264", "ac02fc1031cd531b", "8dbe4d841ed750fb",
    "51cdabba75fe5833", "ff1229fb8eb65dcf", "37be0e2d81ea59d1",
    "77084e8fb94f55f1", "1ad05b1ac1c85896", "f5768afa74765c71",
    "93590022e3e7522e", "e4b8efa8264251be", "9bb9c236ae305b11",
    "05797a4efa0c54c0", "68170585301e598a", "0ecb39c7d379593a",
    "cdac9c566cca519b", "25e6fa9406ab5045", "a84e818a84665854",
    "e5bdf58d85655058", "cf9ed6a0c1e2520e", "e7ef6833dd81583f",
    "288f0194b6d45858", "49d2c1d7c02f56be", "eb55ed0812075334",
    "a5ded11e278a5f13", "0d13c267100c5998", "abc1c11e10185eaa",
    "3de57fec28145500", "eb77ccb9fab25a72", "d929c3b543b45ac2",
    "9e4580be85965fb6", "fab33b7134f359e6", "a7c785a7fb485473",
    "e2ecfa12eacf5200", "e78e4662b3235664", "c348b61dec585dc0",
    "4f80b638c9c35184", "b99daa27d17152b1", "536e3daf3503569e",
    "ba718f743e9d5c9c", "befd3af7dc48558a", "ad4fb7e82fdb5b7d",
    "4197858b135357e7", "16ed1eefedbe5ba8",
]


@dataclass
class FrameRecord:
    """One frame: token + binary label + resolved sensor image path."""
    token: str
    label: int       # 1 = hard, 0 = normal
    img_path: str    # absolute path to front-camera image


def load_label_file(path: str) -> Tuple[List[str], List[str]]:
    """
    Load hard / normal token lists from a JSON label file.

    Expected format:
        {"hard": ["token1", ...], "normal": ["token2", ...]}
    """
    with open(path) as f:
        data = json.load(f)
    return data["hard"], data["normal"]


def load_roadblock_tokens_from_json(
    roadblock_json: str, roadblock_id: str, scenario_idx: int = 0
) -> List[str]:
    """Load all tokens for a roadblock scenario from roadblocks_scenarios_*.json."""
    with open(roadblock_json) as f:
        data = json.load(f)
    scenarios = data.get(str(roadblock_id), {})
    if not scenarios:
        return []
    key = list(scenarios.keys())[scenario_idx]
    return scenarios[key]


def build_scene_loader(tokens: List[str], data_root: str, data_split: str):
    """Create a navsim SceneLoader for the given token list."""
    from navsim.common.dataloader import SceneLoader, SceneFilter
    from navsim.common.dataclasses import SensorConfig

    root = Path(data_root)
    scene_filter = SceneFilter(
        tokens=tokens,
        num_history_frames=4,
        num_future_frames=10,
        frame_interval=1,
        has_route=True,
    )
    return SceneLoader(
        sensor_blobs_path=root / "sensor_blobs" / data_split,
        data_path=root / "navsim_logs" / data_split,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_all_sensors(include=[3]),  # most-recent frame
        load_image_path=True,
    )


def resolve_image_paths(
    tokens: List[str], data_root: str, data_split: str
) -> Dict[str, str]:
    """
    Return {token: img_path} for every token loadable by the scene loader.
    Tokens not found in the dataset are silently skipped.

    Tokens with the rain-augmentation suffix ``__rain`` are resolved to
    their BASE token's image path. Stage 1 uses the resulting record only
    for SupCon training on cached visual representations; the actual
    rain substitution happens later in Stage 2 (build_features_targets
    via the backbone's _apply_rain_substitution hook). Returning the
    base image path here keeps the Stage 1 dataset count consistent with
    the augmented hard_tokens list, which downstream Stage 2 setup
    expects.
    """
    # nuScenes keyframes (nuscenes_benchmark.py) have no NAVSIM scene; the
    # AlpaMayo backbone loads them by token, so the token is the path.
    from clap.nuscenes_benchmark import is_nuscenes_token
    if tokens and all(is_nuscenes_token(t) for t in tokens):
        return {t: t for t in tokens}

    RAIN_SUFFIX = "__rain"
    # Build a query list of UNIQUE base tokens for the SceneLoader.
    base_to_requesters: Dict[str, List[str]] = {}
    base_tokens: List[str] = []
    seen = set()
    for tok in tokens:
        base = tok[: -len(RAIN_SUFFIX)] if tok.endswith(RAIN_SUFFIX) else tok
        if base not in seen:
            seen.add(base); base_tokens.append(base)
        base_to_requesters.setdefault(base, []).append(tok)

    loader = build_scene_loader(base_tokens, data_root, data_split)
    loaded = set(loader.tokens)
    result: Dict[str, str] = {}
    for base in base_tokens:
        if base not in loaded:
            continue
        try:
            agent_input = loader.get_agent_input_from_token(base)
            path = str(agent_input.cameras[-1].cam_f0.image)
            if path and path != "None":
                # Map every requested token (base + any __rain twins)
                # to the base image path.
                for tok in base_to_requesters[base]:
                    result[tok] = path
        except Exception as e:
            print(f"  WARNING: could not get image path for {base}: {e}")
    return result


def build_frame_records(
    hard_tokens: List[str],
    normal_tokens: List[str],
    data_root: str,
    data_split: str,
) -> List[FrameRecord]:
    """
    Build a list of FrameRecord objects with resolved sensor image paths.
    """
    all_tokens = list(dict.fromkeys(hard_tokens + normal_tokens))  # dedup, keep order
    print(f"Resolving image paths for {len(all_tokens)} tokens …")
    path_map = resolve_image_paths(all_tokens, data_root, data_split)

    records: List[FrameRecord] = []
    for token in hard_tokens:
        if token in path_map:
            records.append(FrameRecord(token=token, label=1, img_path=path_map[token]))
        else:
            print(f"  WARNING: hard token not found in dataset: {token}")
    for token in normal_tokens:
        if token in path_map:
            records.append(FrameRecord(token=token, label=0, img_path=path_map[token]))
        else:
            print(f"  WARNING: normal token not found in dataset: {token}")

    n_hard   = sum(1 for r in records if r.label == 1)
    n_normal = sum(1 for r in records if r.label == 0)
    print(f"Dataset: {n_hard} hard frames,  {n_normal} normal frames")
    return records


def build_records_from_config(cfg_data, cfg_project_root: Optional[str] = None) -> List[FrameRecord]:
    """
    Build FrameRecord list from a DataConfig.
    If cfg_data.label_file is given, load labels from it.
    Otherwise use the built-in roadblock-19523 labels.
    """
    if cfg_data.label_file:
        hard_tokens, normal_tokens = load_label_file(cfg_data.label_file)
    else:
        # Default: built-in roadblock 19523 example labels
        hard_set = set(_HARD_TOKENS_19523)
        all_tokens = _SCENARIO_442_TOKENS
        # Try to load dynamically from roadblocks_scenarios_test.json if available
        if cfg_project_root:
            rb_json = Path(cfg_project_root) / "roadblocks_scenarios_test.json"
            if rb_json.exists():
                loaded = load_roadblock_tokens_from_json(
                    str(rb_json), cfg_data.roadblock_id, scenario_idx=0
                )
                if loaded:
                    all_tokens = loaded
        hard_tokens  = [t for t in all_tokens if t in hard_set]
        normal_tokens = [t for t in all_tokens if t not in hard_set]

    return build_frame_records(
        hard_tokens, normal_tokens, cfg_data.data_root, cfg_data.data_split
    )


class FrameDataset(Dataset):
    """
    PyTorch Dataset over FrameRecord objects.
    Returns (img_path, label, token) per item.
    """

    def __init__(self, records: List[FrameRecord]):
        self.records = records
        self.hard_indices   = [i for i, r in enumerate(records) if r.label == 1]
        self.normal_indices = [i for i, r in enumerate(records) if r.label == 0]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[str, int, str]:
        r = self.records[idx]
        return r.img_path, r.label, r.token

    @property
    def labels(self) -> List[int]:
        return [r.label for r in self.records]
