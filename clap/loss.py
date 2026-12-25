"""
loss.py — Supervised Contrastive Loss (Khosla et al., 2020).

Full SupCon formulation:
    L = -1/|A_hard| × Σ_{i ∈ A_hard}
            1/|P(i)| × Σ_{p ∈ P(i)} log [
                exp(sim(h_i, h_p) / τ)  /  Σ_{k≠i} exp(sim(h_i, h_k) / τ)
            ]

where A_hard = set of hard-frame indices in the batch,
      P(i)   = {p ≠ i : y_p = 1} (other hard frames — positive pairs),
      h_i    = L2-normalised representation of frame i.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Full Supervised Contrastive Loss.

    Args:
        temperature : τ, controls how sharply representations are separated.
        eps         : numerical stability constant.
    """

    def __init__(self, temperature: float = 0.07, eps: float = 1e-8):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, reps: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            reps   : [B, d_llm] L2-normalised representations.
            labels : [B] integer labels (1 = hard, 0 = normal).

        Returns:
            scalar loss tensor (0.0 if no valid anchors or no positive pairs).
        """
        B = reps.shape[0]
        device = reps.device

        # Pairwise cosine similarities (reps are L2-normalised)
        sim = reps @ reps.T                          # [B, B]
        sim = sim / self.temperature

        # Numerical stability: subtract row-wise max (log-sum-exp trick)
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        # Mask out self-similarity (diagonal)
        eye = torch.eye(B, dtype=torch.bool, device=device)
        sim.masked_fill_(eye, float("-inf"))

        # Log-softmax denominator (sum over all k ≠ i)
        log_denom = torch.log(
            torch.exp(sim).masked_fill(eye, 0.0).sum(dim=1).clamp(min=self.eps)
        )   # [B]

        # Hard-frame anchor indices
        hard_mask = (labels == 1)                    # [B] bool
        anchor_indices = hard_mask.nonzero(as_tuple=True)[0]

        if anchor_indices.numel() == 0:
            return reps.new_zeros(1).squeeze()

        total_loss = reps.new_zeros(1).squeeze()
        valid_anchors = 0

        for i in anchor_indices:
            # Positive set: all other hard frames
            pos_mask = hard_mask.clone()
            pos_mask[i] = False                      # exclude self
            pos_indices = pos_mask.nonzero(as_tuple=True)[0]

            if pos_indices.numel() == 0:
                continue                             # skip if no positive pair

            # Mean log-probability over positive pairs
            log_probs = sim[i, pos_indices] - log_denom[i]   # [|P(i)|]
            total_loss = total_loss + (-log_probs.mean())
            valid_anchors += 1

        if valid_anchors == 0:
            return reps.new_zeros(1).squeeze()

        return total_loss / valid_anchors


def supcon_loss_single_anchor(
    rep_i: torch.Tensor,
    anchor_idx: int,
    all_reps_detached: list,
    labels: torch.Tensor,
    temperature: float = 0.07,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute the SupCon loss contribution for a SINGLE anchor frame i,
    using detached representations for all other frames.

    This enables memory-efficient gradient accumulation: run one frame at a
    time with grad, accumulate to Prompt A, then call optimizer.step().

    Args:
        rep_i               : [d_llm] representation of anchor i (with grad).
        anchor_idx          : position of anchor i in the batch.
        all_reps_detached   : list of [d_llm] detached tensors (all B frames).
        labels              : [B] integer labels.
        temperature         : τ.

    Returns:
        scalar loss contribution for anchor i.
    """
    B = len(all_reps_detached)
    device = rep_i.device

    # Build full representation matrix with rep_i (with grad) at anchor_idx
    all_reps = torch.stack(
        [rep_i if j == anchor_idx else all_reps_detached[j] for j in range(B)]
    )   # [B, d_llm]

    sim = all_reps @ all_reps.T / temperature   # [B, B]

    # Mask diagonal
    eye = torch.eye(B, dtype=torch.bool, device=device)
    sim_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - sim_max.detach()

    log_denom = torch.log(
        torch.exp(sim).masked_fill(eye, 0.0).sum(dim=1).clamp(min=eps)
    )   # [B]

    # Positive set for anchor i
    hard_mask = (labels == 1)
    pos_mask = hard_mask.clone()
    pos_mask[anchor_idx] = False
    pos_indices = pos_mask.nonzero(as_tuple=True)[0]

    if pos_indices.numel() == 0:
        return rep_i.new_zeros(1).squeeze()

    log_probs = sim[anchor_idx, pos_indices] - log_denom[anchor_idx]
    return -log_probs.mean()
