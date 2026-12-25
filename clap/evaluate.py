"""
evaluate.py — Evaluation metrics and t-SNE visualisation.

Metrics implemented:
  • Linear separability AUROC (5-fold logistic regression).
  • Projection energy ratio  ρ_hard, ρ_normal  onto d*.
  • Intra-class vs inter-class cosine similarity ratio.
  • t-SNE 2D scatter coloured by label and by roadblock.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ── Linear separability ───────────────────────────────────────────────────────

def linear_separability(
    reps: torch.Tensor,
    labels: torch.Tensor,
    cv_folds: int = 5,
) -> Tuple[float, float]:
    """
    Train a logistic regression classifier on the representations and report
    accuracy and AUROC via k-fold cross-validation.

    Returns:
        (mean_accuracy, mean_auroc)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    X = reps.float().cpu().numpy()
    y = labels.cpu().numpy()

    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    accuracies, aurocs = [], []

    for train_idx, val_idx in kf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_va = scaler.transform(X[val_idx])
        y_tr, y_va = y[train_idx], y[val_idx]

        clf = LogisticRegression(max_iter=500, solver="lbfgs", C=1.0)
        clf.fit(X_tr, y_tr)

        accuracies.append(clf.score(X_va, y_va))
        if len(np.unique(y_va)) > 1:
            proba = clf.predict_proba(X_va)[:, 1]
            aurocs.append(roc_auc_score(y_va, proba))

    return float(np.mean(accuracies)), float(np.mean(aurocs)) if aurocs else float("nan")


# ── Intra / inter-class similarity ratio ──────────────────────────────────────

def intra_inter_ratio(
    reps: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """
    Mean pairwise cosine similarity within hard frames
    divided by mean similarity between hard and normal frames.
    A well-trained model should yield > 1.5.
    """
    hard_mask   = (labels == 1).bool()
    normal_mask = (labels == 0).bool()

    hard_reps   = reps[hard_mask].float()
    normal_reps = reps[normal_mask].float()

    if len(hard_reps) < 2 or len(normal_reps) == 0:
        return float("nan")

    # Intra-class: mean of upper triangle of hard×hard similarity matrix
    sim_hh = hard_reps @ hard_reps.T                         # [Nh, Nh]
    n = len(hard_reps)
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=sim_hh.device), diagonal=1)
    intra = float(sim_hh[mask].mean()) if mask.sum() > 0 else float("nan")

    # Inter-class: mean of hard×normal similarity matrix
    sim_hn = hard_reps @ normal_reps.T                       # [Nh, Nn]
    inter  = float(sim_hn.mean())

    if abs(inter) < 1e-8:
        return float("nan")
    return intra / inter


# ── t-SNE visualisation ───────────────────────────────────────────────────────

def plot_tsne(
    reps: torch.Tensor,
    labels: torch.Tensor,
    tokens: List[str],
    out_path: Path,
    title: str = "t-SNE",
    perplexity: float = 5.0,
    n_iter: int = 1000,
    roadblock_ids: Optional[List[str]] = None,
):
    """
    Produce 2D t-SNE scatter plot coloured by hard / normal label.
    If roadblock_ids is provided, also add roadblock annotations.

    Args:
        reps         : [N, d_llm] representations.
        labels       : [N] integer labels (1=hard, 0=normal).
        tokens       : list of token strings (for annotations).
        out_path     : where to save the PNG.
        perplexity   : t-SNE perplexity (use ≤ N/3 for small datasets).
        roadblock_ids: optional list of roadblock ID strings per frame.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    X = reps.float().cpu().numpy()
    y = labels.cpu().numpy()

    # Clamp perplexity to be valid (< number of samples)
    safe_perplexity = min(perplexity, len(X) - 1)
    tsne = TSNE(n_components=2, perplexity=safe_perplexity, max_iter=n_iter,
                random_state=42, init="pca" if len(X) >= 4 else "random")
    Z = tsne.fit_transform(X)                                 # [N, 2]

    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {1: "tomato", 0: "steelblue"}
    names  = {1: "Hard",   0: "Normal"}

    for lbl in [0, 1]:
        mask = (y == lbl)
        ax.scatter(Z[mask, 0], Z[mask, 1],
                   c=colors[lbl], label=names[lbl], s=60, alpha=0.85,
                   edgecolors="white", linewidths=0.5)

    # Annotate with roadblock if provided
    if roadblock_ids is not None:
        for i, (rb, token) in enumerate(zip(roadblock_ids, tokens)):
            ax.annotate(rb[:4], (Z[i, 0], Z[i, 1]), fontsize=5, alpha=0.5)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  t-SNE saved: {out_path}")


# ── Combined evaluation runner ────────────────────────────────────────────────

def run_evaluation(
    reps: torch.Tensor,
    labels: torch.Tensor,
    tokens: List[str],
    out_dir: Path,
    tag: str,
    d_star: Optional[torch.Tensor] = None,
    cv_folds: int = 5,
    tsne_perplexity: float = 5.0,
    roadblock_ids: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Run all evaluation metrics and save plots.

    Returns dict with keys: accuracy, auroc, rho_hard, rho_normal,
                             intra_inter_ratio.
    """
    from .direction import compute_projection_ratios

    results: Dict[str, float] = {}

    # Linear separability
    acc, auroc = linear_separability(reps, labels, cv_folds=cv_folds)
    results["accuracy"] = acc
    results["auroc"]    = auroc

    # Intra/inter ratio
    results["intra_inter"] = intra_inter_ratio(reps, labels)

    # Projection energy ratio
    if d_star is not None:
        hard_mask   = (labels == 1).bool()
        normal_mask = (labels == 0).bool()
        rho_h, rho_n = compute_projection_ratios(
            reps[hard_mask], reps[normal_mask], d_star
        )
        results["rho_hard"]   = rho_h
        results["rho_normal"] = rho_n
    else:
        results["rho_hard"] = results["rho_normal"] = float("nan")

    # t-SNE
    plot_tsne(
        reps, labels, tokens,
        out_path=out_dir / f"tsne_{tag}.png",
        title=f"t-SNE ({tag}) — hard vs normal frames",
        perplexity=tsne_perplexity,
        roadblock_ids=roadblock_ids,
    )

    return results


def print_results(results: Dict[str, float], tag: str = ""):
    prefix = f"[{tag}] " if tag else ""
    print(f"\n{prefix}── Evaluation Results ──────────────────────────────")
    print(f"  Accuracy (linear)  : {results.get('accuracy', float('nan')):.4f}")
    print(f"  AUROC              : {results.get('auroc', float('nan')):.4f}")
    print(f"  Intra/inter ratio  : {results.get('intra_inter', float('nan')):.4f}")
    print(f"  ρ_hard  (d*)       : {results.get('rho_hard', float('nan')):.4f}")
    print(f"  ρ_normal (d*)      : {results.get('rho_normal', float('nan')):.4f}")
    print()
