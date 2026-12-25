"""
direction.py — Estimate the hard-scene direction d* after training.

Algorithm:
  1. Extract L2-normalised representations for all frames using trained PromptA.
  2. Compute ΔH = { h_i^hard - mean(h^normal) } for each hard frame i.
  3. SVD(ΔH) → d* = first right singular vector V_1.

d* captures the most consistent axis along which hard frames deviate from
the normal-frame centroid.
"""
from __future__ import annotations
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def estimate_hard_direction(
    hard_reps: torch.Tensor,
    normal_reps: torch.Tensor,
) -> torch.Tensor:
    """
    Estimate d* from extracted representations.

    Args:
        hard_reps   : [N_hard, d_llm] L2-normalised hard-frame representations.
        normal_reps : [N_normal, d_llm] L2-normalised normal-frame representations.

    Returns:
        d_star : [d_llm] unit vector (float32 CPU).
    """
    normal_mean = normal_reps.float().mean(dim=0)         # [d_llm]

    delta_H = hard_reps.float() - normal_mean.unsqueeze(0)   # [N_hard, d_llm]

    # SVD: delta_H = U S V^T  (here V columns = right singular vectors)
    # We want the first right singular vector = V[:, 0]
    try:
        _, _, Vh = torch.linalg.svd(delta_H, full_matrices=False)
        d_star = Vh[0]                                    # [d_llm]
    except Exception:
        # Fallback: use the (hard mean - normal mean) direction
        d_star = hard_reps.float().mean(dim=0) - normal_mean

    return F.normalize(d_star, dim=0).cpu()               # [d_llm]


def projection_energy(
    reps: torch.Tensor,
    d_star: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-frame projection energy ρ_i = <h_i, d*>².

    Args:
        reps   : [N, d_llm] L2-normalised representations.
        d_star : [d_llm] unit direction.

    Returns:
        rhos : [N] float32 projection energies.
    """
    d = F.normalize(d_star.float(), dim=0).to(reps.device)
    dots = reps.float() @ d    # [N]
    return dots ** 2


def compute_projection_ratios(
    hard_reps: torch.Tensor,
    normal_reps: torch.Tensor,
    d_star: torch.Tensor,
) -> Tuple[float, float]:
    """
    Return (rho_hard_mean, rho_normal_mean) as in the plan's evaluation.
    """
    rho_h = float(projection_energy(hard_reps,   d_star).mean())
    rho_n = float(projection_energy(normal_reps, d_star).mean())
    return rho_h, rho_n


def cross_roadblock_consistency(
    hard_reps_per_block: List[torch.Tensor],
    d_star: torch.Tensor,
) -> List[float]:
    """
    Compute mean projection energy for each roadblock separately.
    Useful to verify d* generalises across scenes.

    Args:
        hard_reps_per_block : list of [N_i, d_llm] tensors, one per roadblock.
        d_star              : [d_llm] unit direction estimated from training set.

    Returns:
        List of mean ρ values, one per roadblock.
    """
    return [float(projection_energy(reps, d_star).mean()) for reps in hard_reps_per_block]
