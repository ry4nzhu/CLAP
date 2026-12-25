"""
trainer.py — Training loop for the contrastive Prompt A experiment.

Memory strategy
───────────────
SupCon over a batch requires comparing all frame representations simultaneously.
A naive full-batch forward would keep O(B × LLM_activations) in the computation
graph, which can exceed GPU memory for B > 8.

We use a memory-efficient per-anchor gradient accumulation scheme:

  Phase 1 (no_grad):  Forward all B frames → detached_reps = List[[d_llm]]
  Phase 2 (per-anchor): For each hard-frame anchor i:
      • Re-forward frame i WITH grad (only PromptA in graph)
      • Compute SupCon contribution L_i using rep_i (grad) + detached_reps
      • loss_i.backward()   ← accumulates ∂L_i/∂P_A into P_A.grad
  Optimizer step.

The resulting gradient is ∂L/∂P_A = Σ_i ∂L_i/∂P_A, which is the correct
gradient for the full SupCon objective (each term in the sum = one anchor's
contribution to the full loss).

For small datasets (≤ 50 frames),
the full-batch mode is also available via the `full_batch` flag.
"""
from __future__ import annotations
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.optim as optim
import torch.nn.functional as F

from .config import Config
from .dataset import FrameDataset
from .model import RepresentationExtractor
from .loss import SupConLoss, supcon_loss_single_anchor
from .sampler import BalancedBatchSampler, FullDatasetSampler


class Trainer:
    """
    Manages Prompt A training and periodic evaluation.

    Args:
        extractor  : RepresentationExtractor (backbone frozen, prompt_a trainable).
        dataset    : FrameDataset of FrameRecord objects.
        cfg        : Top-level Config.
        out_dir    : Directory for checkpoints and logs.
        full_batch : If True, always use all frames as one batch (small dataset mode).
    """

    def __init__(
        self,
        extractor: RepresentationExtractor,
        dataset: FrameDataset,
        cfg: Config,
        out_dir: Path,
        full_batch: bool = False,
        grad_cache: bool = False,
    ):
        self.extractor  = extractor
        self.dataset    = dataset
        self.cfg        = cfg
        self.out_dir    = out_dir
        self.device     = cfg.device
        self.full_batch = full_batch
        self.grad_cache = grad_cache

        # Only Prompt A is trained
        self.optimizer = optim.Adam(
            extractor.prompt_a.parameters(), lr=cfg.train.lr
        )
        if cfg.train.lr_scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.train.epochs
            )
        else:
            self.scheduler = None

        self.supcon = SupConLoss(temperature=cfg.train.temperature)

        # Build sampler
        # Full-batch (exact SupCon gradient) for datasets of ≤ 50 frames.
        # Per-anchor mode is not gradient-equivalent: it backpropagates only
        # through the anchor (hard) representation with all others detached.
        # It is used for larger datasets only, to bound memory.
        if full_batch or len(dataset) <= 50 or len(dataset.hard_indices) < 2:
            self.sampler = FullDatasetSampler(len(dataset), seed=cfg.seed)
            self.full_batch = True
        else:
            self.sampler = BalancedBatchSampler(
                hard_indices=dataset.hard_indices,
                normal_indices=dataset.normal_indices,
                batch_size=cfg.train.batch_size,
                hard_ratio=cfg.train.hard_ratio,
                seed=cfg.seed,
            )

        self.loss_history: List[float] = []
        out_dir.mkdir(parents=True, exist_ok=True)

    # ── Representation extraction helpers ─────────────────────────────────────

    @torch.no_grad()
    def _extract_detached(self, batch_indices: List[int]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Forward all frames in the batch WITHOUT gradient.
        Returns (detached_reps, labels_tensor).
        """
        reps, lbls = [], []
        for idx in batch_indices:
            img_path, label, _ = self.dataset[idx]
            rep = self.extractor(img_path, self.device)
            reps.append(rep.detach())
            lbls.append(label)
            torch.cuda.empty_cache()
        labels = torch.tensor(lbls, dtype=torch.long, device=self.device)
        return reps, labels

    def _extract_single_with_grad(self, idx: int) -> torch.Tensor:
        """Forward one frame WITH gradient (PromptA in graph)."""
        img_path, _, _ = self.dataset[idx]
        with torch.enable_grad():
            return self.extractor(img_path, self.device)

    # ── Per-anchor gradient accumulation (memory-efficient) ───────────────────

    def _train_step_per_anchor(
        self, batch_indices: List[int]
    ) -> float:
        """
        Memory-efficient training step: accumulate gradients anchor-by-anchor.
        Peak memory: ONE frame's LLM activations at a time.
        """
        self.optimizer.zero_grad()

        # Phase 1: collect detached representations for all frames
        detached_reps, labels = self._extract_detached(batch_indices)

        hard_indices_in_batch = [
            i for i, lbl in enumerate(labels.tolist()) if lbl == 1
        ]
        if not hard_indices_in_batch:
            return 0.0

        # Check if any positive pairs exist
        if len(hard_indices_in_batch) < 2:
            return 0.0

        # Phase 2: per-anchor forward with grad + backward
        total_loss = 0.0
        n_anchors  = 0
        for anchor_pos in hard_indices_in_batch:
            dataset_idx = batch_indices[anchor_pos]
            rep_i = self._extract_single_with_grad(dataset_idx)

            loss_i = supcon_loss_single_anchor(
                rep_i=rep_i,
                anchor_idx=anchor_pos,
                all_reps_detached=detached_reps,
                labels=labels,
                temperature=self.cfg.train.temperature,
            )

            if loss_i.requires_grad:
                loss_i.backward()
                total_loss += loss_i.item()
                n_anchors  += 1

            torch.cuda.empty_cache()

        if n_anchors == 0:
            self.optimizer.zero_grad()
            return 0.0

        self.optimizer.step()
        return total_loss / n_anchors

    # ── Full-batch mode (for small datasets, exact gradient) ──────────────────

    def _train_step_grad_cache(self, batch_indices: List[int]) -> float:
        """
        Exact full-batch SupCon gradient with one frame's activations in memory
        (gradient caching): pass 1 computes every rep without a graph and the
        loss's gradient w.r.t. each rep; pass 2 re-forwards each frame with
        grad and backpropagates its cached rep gradient.  The forward is
        deterministic, so the summed gradient equals the full-batch one.
        """
        self.optimizer.zero_grad()
        reps, labels = self._extract_detached(batch_indices)
        reps_t = torch.stack(reps).detach().requires_grad_(True)
        with torch.enable_grad():
            loss = self.supcon(reps_t, labels)
            if not loss.requires_grad:
                return 0.0
            (g,) = torch.autograd.grad(loss, reps_t)
        for j, idx in enumerate(batch_indices):
            rep = self._extract_single_with_grad(idx)
            rep.backward(g[j].to(rep.dtype))
            del rep
            torch.cuda.empty_cache()
        self.optimizer.step()
        return loss.item()

    def _train_step_full_batch(self, batch_indices: List[int]) -> float:
        """
        Full-batch forward: keep all representations in the computation graph.
        Uses ~O(B × LLM_activations) GPU memory.  Safe for small datasets.
        """
        if self.grad_cache:
            return self._train_step_grad_cache(batch_indices)
        self.optimizer.zero_grad()

        reps, lbls = [], []
        for idx in batch_indices:
            img_path, label, _ = self.dataset[idx]
            with torch.enable_grad():
                rep = self.extractor(img_path, self.device)
            reps.append(rep)
            lbls.append(label)
            torch.cuda.empty_cache()

        labels = torch.tensor(lbls, dtype=torch.long, device=self.device)
        reps_t = torch.stack(reps)   # [B, d_llm]

        loss = self.supcon(reps_t, labels)
        if not loss.requires_grad:
            return 0.0

        loss.backward()
        self.optimizer.step()
        return loss.item()

    # ── Epoch ─────────────────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> float:
        """Run one full epoch. Returns mean loss over batches."""
        self.extractor.train()
        epoch_losses = []

        for batch_indices in self.sampler:
            if self.full_batch:
                loss = self._train_step_full_batch(batch_indices)
            else:
                loss = self._train_step_per_anchor(batch_indices)
            epoch_losses.append(loss)

        mean_loss = float(sum(epoch_losses) / max(len(epoch_losses), 1))
        self.loss_history.append(mean_loss)

        if self.scheduler is not None:
            self.scheduler.step()

        return mean_loss

    # ── Checkpoint I/O ────────────────────────────────────────────────────────

    def save_checkpoint(self, epoch: int):
        path = self.out_dir / f"prompt_a_epoch{epoch:04d}.pt"
        torch.save(
            {
                "epoch":         epoch,
                "prompt_a":      self.extractor.prompt_a.state_dict(),
                "optimizer":     self.optimizer.state_dict(),
                "loss_history":  self.loss_history,
            },
            path,
        )
        print(f"  Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.extractor.prompt_a.load_state_dict(ckpt["prompt_a"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.loss_history = ckpt.get("loss_history", [])
        print(f"  Loaded checkpoint: {path}  (epoch {ckpt['epoch']})")
        return ckpt["epoch"]

    # ── Extract all representations for evaluation ────────────────────────────

    @torch.no_grad()
    def extract_all_representations(self) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """
        Forward every frame in the dataset using current Prompt A.

        Returns:
            reps   : [N, d_llm]
            labels : [N]
            tokens : list of token strings
        """
        self.extractor.eval()
        reps, lbls, toks = [], [], []
        for i in range(len(self.dataset)):
            img_path, label, token = self.dataset[i]
            rep = self.extractor(img_path, self.device)
            reps.append(rep.cpu())
            lbls.append(label)
            toks.append(token)
            torch.cuda.empty_cache()
        return (
            torch.stack(reps),
            torch.tensor(lbls, dtype=torch.long),
            toks,
        )

    # ── Loss curve plot ───────────────────────────────────────────────────────

    def plot_loss_curve(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.loss_history, "b-", lw=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("SupCon Loss")
        ax.set_title("Training Loss Curve — Prompt A Contrastive Learning")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = self.out_dir / "loss_curve.png"
        fig.savefig(str(path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Loss curve saved: {path}")
