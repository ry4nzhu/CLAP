"""
stage2_loss.py — Loss functions for Stage 2 (Prompt B planning optimization).

Three components forming the joint objective:
    L_total = L_plan + λ1·L_dir + λ2·L_reg

    L_plan : ADE planning loss on hard frames, computed via full ReCogDrive
             forward pass with suffix [Prompt A | Prompt B].
    L_dir  : Pull hard frame representations further along d* (the hard scene
             direction estimated at the end of Stage 1).
    L_reg  : Prevent Prompt B from displacing normal frame representations
             (orthogonality constraint motivated by Insight III).
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def planning_loss(pred_traj: torch.Tensor, target_traj: torch.Tensor):
    """ADE (+ heading if available) loss.

    Args:
        pred_traj  : [B, T, 2] or [B, T, 3]  predicted (x, y[, heading])
        target_traj: [B, T, 3] or [T, 3]     ground-truth

    Returns:
        (combined, ade, heading) — all scalar tensors with grad.  When the
        prediction lacks a heading channel (DriveVLA predicts only x, y),
        ``heading`` is returned as a zero-valued tensor with grad disabled
        and does not contribute to ``combined``.
    """
    if target_traj.dim() == 2:
        target_traj = target_traj.unsqueeze(0)
    ade = torch.norm(pred_traj[:, :, :2] - target_traj[:, :, :2], dim=-1).mean()
    if pred_traj.shape[-1] >= 3 and target_traj.shape[-1] >= 3:
        heading = torch.abs(pred_traj[:, :, 2] - target_traj[:, :, 2]).mean()
        combined = ade + 0.5 * heading
    else:
        heading = torch.zeros((), device=pred_traj.device, dtype=pred_traj.dtype)
        combined = ade
    return combined, ade, heading


def directional_loss(
    h_AB: torch.Tensor,
    h_A_ref: torch.Tensor,
    d_star: torch.Tensor,
) -> torch.Tensor:
    """Pull hard frame representations along d*.

    L_dir = -mean_i < h_i(A,B) - h_i(A), d* >

    Args:
        h_AB   : [N_hard, d_llm]  representations with Prompt A+B (grad enabled)
        h_A_ref: [N_hard, d_llm]  reference reps with Prompt A only (detached)
        d_star : [d_llm]          L2-normalised hard scene direction from Stage 1,
                 or [k, d_llm] orthonormal basis of the hard subspace

    Returns:
        scalar loss: negative projection on d*, or for a basis the fraction of
        the displacement's energy outside the subspace
    """
    delta = h_AB - h_A_ref.detach().to(h_AB.device)
    if d_star.dim() == 2:
        U = d_star.to(delta)
        out = delta - (delta @ U.T) @ U
        return (out.pow(2).sum(-1) / delta.pow(2).sum(-1).clamp_min(1e-12)).mean()
    return -torch.einsum("nd,d->n", delta, d_star.to(delta)).mean()


def regularization_loss(
    h_AB: torch.Tensor,
    h_A_ref: torch.Tensor,
) -> torch.Tensor:
    """Prevent Prompt B from displacing normal frame representations.

    L_reg = mean_j ||h_j(A,B) - h_j(A)||^2

    Args:
        h_AB   : [N_normal, d_llm]  reps with Prompt A+B (grad enabled)
        h_A_ref: [N_normal, d_llm]  reference reps with Prompt A only (detached)
    """
    return torch.norm(h_AB - h_A_ref.detach().to(h_AB.device), dim=-1).pow(2).mean()


def stage2_total_loss(
    l_plan: torch.Tensor,
    l_dir: torch.Tensor,
    l_reg: torch.Tensor,
    lambda_dir: float,
    lambda_reg: float,
) -> torch.Tensor:
    """Weighted combination of all three Stage 2 loss terms."""
    return l_plan + lambda_dir * l_dir + lambda_reg * l_reg
