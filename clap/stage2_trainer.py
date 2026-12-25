"""
stage2_trainer.py — Training loop for Stage 2 (Prompt B planning optimization).

Strategy
────────
For each epoch:

  Phase 0 (once per epoch, no_grad):
    Pre-compute h_i(A) reference representations for every frame using
    Stage2Extractor.forward_ref(). These are fixed baselines used in L_dir/L_reg.

  Phase 1 (per sample, with grad):
    For each sample i:
      (a) L_plan — ADE loss:
          Call agent.forward(features[i], targets[i], suffix=cat([PA, PB]))
          suffix is appended after the instruction (attack_forward / end-injection).
          Gradient flows to Prompt B through the suffix.
          L_plan is computed only for hard frames (label == 1).

      (b) L_dir (hard frames only):
          Call stage2_extractor.forward(img_path_i) → h_i(A,B) [mid-injection]
          L_dir = −<h_i(A,B) − h_i(A), d*>

      (c) L_reg (normal frames only):
          Call stage2_extractor.forward(img_path_i) → h_j(A,B)
          L_reg = ||h_j(A,B) − h_j(A)||^2

    Each sample's total backward() accumulates gradients into prompt_b.tokens.grad.
    After all samples, average the accumulated per-sample gradients, then step.

Memory note: only one frame's LLM activations are live at a time.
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
from .model import PromptA, Stage2Extractor
from .stage2_loss import planning_loss, directional_loss, regularization_loss
from .safety_loss import parse_spec, safety_loss


class Stage2Trainer:
    """
    Manages Prompt B training.

    Args:
        agent         : Fully-initialised ReCogDriveAgent (backbone + action head).
        s2_extractor  : Stage2Extractor (backbone frozen, prompt_a frozen, prompt_b trainable).
        dataset       : FrameDataset (same frames used in Stage 1).
        cfg           : Top-level Config (Stage 2 hyperparams in cfg.stage2).
        d_star        : [d_llm] L2-normalised hard scene direction from Stage 1.
        train_features: List of feature dicts for agent.forward() (from navsim Dataset).
        train_targets : List of target dicts containing 'trajectory' tensors.
        out_dir       : Directory for checkpoints and logs.
    """

    def __init__(
        self,
        agent,
        s2_extractor: Stage2Extractor,
        dataset: FrameDataset,
        cfg: Config,
        d_star: torch.Tensor,
        train_features: List[Dict],
        train_targets: List[Dict],
        out_dir: Path,
    ):
        self.agent         = agent
        self.extractor     = s2_extractor
        self.dataset       = dataset
        self.cfg           = cfg
        self.s2cfg         = cfg.stage2
        self.d_star        = d_star.to(cfg.device)
        self.train_features = train_features
        self.train_targets  = train_targets
        self.out_dir        = out_dir
        self.device         = cfg.device

        # Prompt B is trainable; Prompt A too with --s2-train-pa.
        pa_tok = s2_extractor.prompt_a.tokens
        self.train_pa = bool(getattr(self.s2cfg, "train_prompt_a", False)) and pa_tok.numel() > 0
        groups = [{"params": [s2_extractor.prompt_b.tokens], "lr": self.s2cfg.lr}]
        if self.train_pa:
            pa_tok.requires_grad_(True)
            s2_extractor.train_pa = True
            groups.append({"params": [pa_tok],
                           "lr": getattr(self.s2cfg, "pa_lr", None) or self.s2cfg.lr})
            print(f"  [Stage2] Prompt A ({pa_tok.shape[0]} tokens) is TRAINABLE in Stage 2 "
                  f"(lr={groups[-1]['lr']})")
        self._params = [g["params"][0] for g in groups]
        self.optimizer = optim.Adam(groups, lr=self.s2cfg.lr)
        if self.s2cfg.lr_scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.s2cfg.epochs
            )
        else:
            self.scheduler = None

        self.loss_history: List[Dict] = []
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build token → dataset index map for fast lookup
        self._token_to_idx: Dict[str, int] = {
            self.dataset[i][2]: i for i in range(len(self.dataset))
        }
        # Build token → train_features index map
        # train_features is ordered; we build it when we know the token list
        self._train_idx: List[int] = []   # dataset indices in train_features order

        # Trajectory-space L_reg: PA-only predicted trajectories for every
        # training frame, snapshotted before S2 training (every epoch when
        # Prompt A is trainable).
        # Indexed by feat_idx (== position in train_features).  None means
        # not yet computed or reg_mode != "traj".
        self._pa_only_traj_refs: Optional[List[torch.Tensor]] = None
        # Anchor frames (set_anchors) and their un-prompted trajectories.
        self.anchor_features: List[Dict] = []
        self.anchor_targets:  List[Dict] = []
        self._anchor_refs: Optional[List[torch.Tensor]] = None

        # PDM-score reward for plan_objective == "grpo".  Hard frames without
        # a metric cache fall back to the ADE L_plan.
        self.rewarder = None
        self._epoch_reward: List[float] = []
        self._epoch_reward_normal: List[float] = []
        # Set by run_stage2 when select == "pdms_gate" rejects every checkpoint.
        self.gated = False
        # Differentiable safety surrogate (safety_loss.py) when safety_coef > 0.
        self.safety_geom = None
        self._epoch_safe: List[float] = []
        self._safety_spec = parse_spec(getattr(self.s2cfg, "safety_spec", ""))
        if getattr(self.s2cfg, "safety_coef", 0.0) > 0:
            from .pdm_reward import default_metric_cache_dirs, load_metric_cache_paths
            from .safety_loss import SafetyGeometry
            self.safety_geom = SafetyGeometry(load_metric_cache_paths(default_metric_cache_dirs()))
            n_h = sum(self.safety_geom.has(self.dataset[i][2]) for i in self.dataset.hard_indices)
            n_n = sum(self.safety_geom.has(self.dataset[i][2]) for i in self.dataset.normal_indices)
            print(f"  [Stage2] safety surrogate (coef={self.s2cfg.safety_coef}, {self._safety_spec}): "
                  f"{n_h}/{len(self.dataset.hard_indices)} hard, "
                  f"{n_n}/{len(self.dataset.normal_indices)} normal frames have a metric cache")
        if self.s2cfg.plan_objective == "grpo" or self.s2cfg.select == "pdms_gate":
            from .pdm_reward import PDMRewarder
            self.rewarder = PDMRewarder(reward=self.s2cfg.grpo_reward)
            n_cached = sum(
                self.rewarder.has(self.dataset[i][2]) for i in self.dataset.hard_indices
            )
            n_cached_n = sum(
                self.rewarder.has(self.dataset[i][2]) for i in self.dataset.normal_indices
            )
            print(f"  [Stage2] PDM rewarder ({self.s2cfg.grpo_reward}, objective={self.s2cfg.plan_objective}, "
                  f"G={self.s2cfg.grpo_group}, grpo_normal={self.s2cfg.grpo_normal}): "
                  f"{n_cached}/{len(self.dataset.hard_indices)} hard, "
                  f"{n_cached_n}/{len(self.dataset.normal_indices)} normal frames have a metric cache")

    def set_train_tokens(self, train_tokens: List[str]):
        """Map train_features order to dataset indices."""
        self._train_idx = [
            self._token_to_idx[t] for t in train_tokens if t in self._token_to_idx
        ]

    def set_anchors(self, features: List[Dict], targets: List[Dict]):
        """Unlabelled frames kept at the un-prompted model's trajectory."""
        self.anchor_features, self.anchor_targets = list(features), list(targets)
        self._anchor_refs = None

    @torch.no_grad()
    def _precompute_anchor_refs(self) -> List[torch.Tensor]:
        """Un-prompted (no Prompt A, no Prompt B) pred_traj per anchor, [T, 3] CPU."""
        refs: List[torch.Tensor] = []
        for feat, tgt in zip(self.anchor_features, self.anchor_targets):
            traj = self.agent.forward(feat, tgt, None, None)["pred_traj"].detach()
            refs.append((traj[0] if traj.dim() == 3 else traj).float().cpu())
            torch.cuda.empty_cache()
        return refs

    def _pa_tok(self) -> torch.Tensor:
        """Prompt A tokens for a training forward: in graph iff --s2-train-pa."""
        pa = self.extractor.prompt_a.tokens
        return pa if self.train_pa else pa.detach()

    def _zero_grads(self):
        for p in self._params:
            if p.grad is not None:
                p.grad.zero_()

    def _flat_grad(self) -> Optional[torch.Tensor]:
        """Per-sample grads of all trainable prompts, stacked along tokens."""
        if all(p.grad is None for p in self._params):
            return None
        return torch.cat([p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                          for p in self._params], dim=0)

    def _set_grads(self, flat: torch.Tensor):
        i = 0
        for p in self._params:
            n = p.shape[0]
            p.grad = flat[i:i + n].to(p.dtype)
            i += n

    def _anchor_step(self, i: int) -> float:
        """anchor_coef · ADE(pred(A,B), pred(no prompt)) on anchor i; accumulates grads."""
        pa, pb = self.extractor.prompt_a, self.extractor.prompt_b
        suffix = torch.cat([self._pa_tok(), pb.tokens], dim=0).unsqueeze(0).to(
            dtype=torch.bfloat16, device=self.device)
        pred = self.agent.forward(self.anchor_features[i], self.anchor_targets[i], None, suffix)
        pred_traj = pred["pred_traj"]
        if pred_traj.dim() == 3:
            pred_traj = pred_traj[0]
        ref = self._anchor_refs[i].to(device=self.device, dtype=pred_traj.dtype)
        loss = self.s2cfg.anchor_coef * torch.norm(pred_traj[:, :2] - ref[:, :2], dim=-1).mean()
        loss.backward()
        val = loss.item()
        del pred, pred_traj, ref, loss
        torch.cuda.empty_cache()
        return val

    # ── Phase 0a: pre-compute PA-only predicted trajectories (once) ───────────

    @torch.no_grad()
    def _precompute_pa_only_traj_refs(self) -> List[torch.Tensor]:
        """Snapshot pred_traj for every training frame with Prompt A only
        (no Prompt B).  Used as the "reference" target for trajectory-space
        L_reg on normal frames.  Since PA is frozen throughout S2, we only
        need to compute these once before the epoch loop.

        Returns list of [T, 3] tensors on CPU (or None if reg_mode != "traj").
        """
        if getattr(self.s2cfg, "reg_mode", "hidden") != "traj":
            return []
        pa = self.extractor.prompt_a
        # PA-only suffix: just PA, no PB.  If PA is empty (skip-S1), we
        # forward with suffix=None to get the un-prompted trajectory —
        # matches the baseline reference used for Δ_ADE.
        refs: List[torch.Tensor] = []
        for feat, tgt in zip(self.train_features, self.train_targets):
            if pa.tokens.numel() == 0:
                suffix = None
            else:
                suffix = pa.tokens.detach().unsqueeze(0).to(
                    dtype=torch.bfloat16, device=self.device,
                )
            pred = self.agent.forward(feat, tgt, None, suffix)
            # pred["pred_traj"] is [1, T, 3] or [T, 3]; store [T, 3] on CPU.
            traj = pred["pred_traj"].detach()
            if traj.dim() == 3:
                traj = traj[0]
            refs.append(traj.float().cpu())
            del pred
            torch.cuda.empty_cache()
        return refs

    # ── Phase 0: pre-compute h(A) references ──────────────────────────────────

    @torch.no_grad()
    def _precompute_h_A_refs(self) -> List[torch.Tensor]:
        """
        Forward all training frames with Prompt A only (no Prompt B).
        Returns list of [d_llm] CPU tensors in train_features order.
        """
        if not (self.s2cfg.use_dir or self.s2cfg.use_reg):
            return [None] * len(self._train_idx)

        refs = []
        self.extractor.eval()
        for ds_idx in self._train_idx:
            img_path, _, _ = self.dataset[ds_idx]
            h_a = self.extractor.forward_ref(img_path, self.device)   # [d_llm] cpu
            refs.append(h_a)
            torch.cuda.empty_cache()
        return refs   # len == len(train_features)

    # ── Per-sample training step ───────────────────────────────────────────────

    def _train_step(
        self,
        feat_idx: int,           # index into train_features / train_targets
        ds_idx: int,             # index into dataset
        h_a_ref: torch.Tensor,  # [d_llm] CPU, pre-computed
        grpo_normal: bool = False,  # this normal frame gets the GRPO objective
    ) -> Tuple[float, float, float, float]:
        """
        Compute combined loss for one sample and accumulate gradients.

        Returns (total_loss, ade_loss, dir_loss, reg_loss) as Python floats.
        Caller is responsible for zeroing/resetting .grad before calling.
        """
        img_path, label, _ = self.dataset[ds_idx]
        is_hard = (label == 1)
        s2cfg   = self.s2cfg
        pb      = self.extractor.prompt_b
        pa      = self.extractor.prompt_a

        # ── (a) Planning loss (hard frames only) ─────────────────────────────
        l_plan_val = 0.0
        ade_val    = 0.0
        token = self.dataset[ds_idx][2]
        geom = self.safety_geom.get(token, self.device) if self.safety_geom is not None else None
        # On normal frames the safety term rides on the traj-space L_reg
        # forward when that runs; otherwise it needs the planning forward.
        traj_reg_runs = (getattr(s2cfg, "reg_mode", "hidden") == "traj" and not is_hard
                         and s2cfg.use_reg and bool(self._pa_only_traj_refs))
        safety_in_plan = geom is not None and (is_hard or not traj_reg_runs)
        use_grpo = (
            (is_hard or grpo_normal) and s2cfg.plan_objective == "grpo"
            and self.rewarder is not None and self.rewarder.has(token)
        )
        if use_grpo:
            from .pdm_reward import grpo_planning_loss
            suffix = torch.cat(
                [self._pa_tok(), pb.tokens], dim=0
            ).unsqueeze(0).to(dtype=torch.bfloat16, device=self.device)
            loss, info = grpo_planning_loss(
                self.agent, self.train_features[feat_idx], self.train_targets[feat_idx],
                suffix, token, self.rewarder,
                group_size=s2cfg.grpo_group, gamma=s2cfg.grpo_gamma,
                ade_coef=s2cfg.grpo_ade_coef,
            )
            loss.backward()
            l_plan_val = loss.item()
            ade_val    = info["ade"]
            (self._epoch_reward if is_hard else self._epoch_reward_normal).append(info["reward_mean"])
            del loss
            torch.cuda.empty_cache()
        elif is_hard or s2cfg.normal_plan_coef > 0 or safety_in_plan:
            # Normal frames get L_plan scaled by normal_plan_coef.
            w = 1.0 if is_hard else s2cfg.normal_plan_coef
            # Build suffix: [PromptA | PromptB (grad)]
            suffix = torch.cat(
                [self._pa_tok(), pb.tokens], dim=0
            ).unsqueeze(0).to(dtype=torch.bfloat16, device=self.device)
            # [1, m+n, d_llm]

            pred = self.agent.forward(
                self.train_features[feat_idx],
                self.train_targets[feat_idx],
                None,
                suffix,
            )
            target_traj = self.train_targets[feat_idx]["trajectory"].to(
                pred["pred_traj"].dtype
            )
            combined, ade, _ = planning_loss(pred["pred_traj"], target_traj)
            combined = w * combined
            if safety_in_plan:
                l_safe = safety_loss(pred["pred_traj"], target_traj, geom, self._safety_spec)
                combined = combined + s2cfg.safety_coef * l_safe
                self._epoch_safe.append(l_safe.item())
            if not is_hard and s2cfg.normal_progress_coef > 0:
                p_end = pred["pred_traj"].reshape(-1, pred["pred_traj"].shape[-1])[-1, :2]
                g_end = target_traj.reshape(-1, target_traj.shape[-1])[-1, :2]
                combined = combined + s2cfg.normal_progress_coef * torch.relu(
                    g_end.norm() - p_end.norm())
            combined.backward()
            l_plan_val = combined.item()
            ade_val    = ade.item()
            # L2 reg on Prompt B norm, added to L_plan.
            sr = getattr(s2cfg, "suffix_reg", 0.0)
            if sr and sr > 0:
                reg = sr * torch.mean(pb.tokens.float() ** 2)
                reg.backward()
                l_plan_val += reg.item()
                del reg
            del pred, combined
            torch.cuda.empty_cache()

        # ── (b/c) Representation / trajectory regularization ─────────────────
        l_dir_val = 0.0
        l_reg_val = 0.0

        reg_mode   = getattr(s2cfg, "reg_mode", "hidden")
        use_traj_reg = (reg_mode == "traj") and (not is_hard) and s2cfg.use_reg

        # Hidden-space L_dir / L_reg (original path).
        # For reg_mode=traj we still want L_dir on hard frames (hidden-space),
        # so the condition below fires only when we'd actually use the hidden
        # pool.
        need_hidden_repr = (is_hard and s2cfg.use_dir) or (
            (not is_hard) and s2cfg.use_reg and reg_mode == "hidden"
        )
        if need_hidden_repr:
            with torch.enable_grad():
                h_AB = self.extractor(img_path, self.device).unsqueeze(0)  # [1, d_llm]

            h_A = h_a_ref.unsqueeze(0).to(self.device)   # [1, d_llm], no grad

            if is_hard and s2cfg.use_dir:
                l_dir = s2cfg.lambda_dir * directional_loss(h_AB, h_A, self.d_star)
                l_dir.backward()
                l_dir_val = l_dir.item()
                del l_dir
            elif not is_hard and s2cfg.use_reg:
                l_reg = s2cfg.lambda_reg * regularization_loss(h_AB, h_A)
                l_reg.backward()
                l_reg_val = l_reg.item()
                del l_reg

            del h_AB
            torch.cuda.empty_cache()

        # Trajectory-space L_reg: penalise ADE(pred(A,B), pred(A)) on normal
        # frames.  Same units as L_plan, so lambda_reg ~ 1 is meaningful.
        if use_traj_reg and self._pa_only_traj_refs:
            ref_traj = self._pa_only_traj_refs[feat_idx].to(
                device=self.device, dtype=torch.bfloat16,
            )  # [T, 3] on device
            suffix = torch.cat(
                [self._pa_tok(), pb.tokens], dim=0
            ).unsqueeze(0).to(dtype=torch.bfloat16, device=self.device)
            pred = self.agent.forward(
                self.train_features[feat_idx],
                self.train_targets[feat_idx],
                None,
                suffix,
            )
            pred_traj = pred["pred_traj"]
            if pred_traj.dim() == 3:
                pred_traj = pred_traj[0]
            # ADE over xy only (as in evaluate_ade).
            ade_norm = torch.norm(
                pred_traj[:, :2] - ref_traj[:, :2].to(pred_traj.dtype), dim=-1,
            ).mean()
            l_reg = s2cfg.lambda_reg * ade_norm
            if geom is not None and not safety_in_plan:
                l_safe = safety_loss(pred_traj, self.train_targets[feat_idx]["trajectory"], geom, self._safety_spec)
                l_reg = l_reg + s2cfg.safety_coef * l_safe
                self._epoch_safe.append(l_safe.item())
            l_reg.backward()
            l_reg_val = l_reg.item()
            del pred, pred_traj, ref_traj, l_reg
            torch.cuda.empty_cache()

        return l_plan_val, ade_val, l_dir_val, l_reg_val

    # ── Epoch ─────────────────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one full Stage 2 epoch. Returns dict of mean losses."""
        self.extractor.train()
        self.agent.train()

        # Phase 0a: snapshot PA-only predicted trajectories (first epoch, or
        # every epoch when Prompt A is trainable).
        if (
            getattr(self.s2cfg, "reg_mode", "hidden") == "traj"
            and (self._pa_only_traj_refs is None
                 or (self.train_pa and self.s2cfg.lambda_reg > 0))
        ):
            print("  [Stage2] Snapshotting PA-only trajectories for traj-space L_reg…")
            self._pa_only_traj_refs = self._precompute_pa_only_traj_refs()

        use_anchor = self.s2cfg.anchor_coef > 0 and bool(self.anchor_features)
        if use_anchor and self._anchor_refs is None:
            print(f"  [Stage2] Snapshotting un-prompted trajectories for {len(self.anchor_features)} anchors…")
            self._anchor_refs = self._precompute_anchor_refs()

        # Phase 0: pre-compute h_A references
        h_a_refs = self._precompute_h_A_refs()

        totals     = dict(plan=0.0, ade=0.0, dir=0.0, reg=0.0)
        # Per-sample gradients, pooled by group (hard / normal / anchor).
        hard_grads:   List[torch.Tensor] = []
        normal_grads: List[torch.Tensor] = []
        anchor_grads: List[torch.Tensor] = []
        anchor_loss = 0.0
        pb         = self.extractor.prompt_b

        s2cfg = self.s2cfg
        # Normal frames that get the GRPO objective this epoch (random subset,
        # bounded so the per-epoch cost does not scale with |normal|).
        grpo_normal_set = set()
        if s2cfg.grpo_normal and s2cfg.plan_objective == "grpo":
            import random
            normal_local = [i for i, ds in enumerate(self._train_idx)
                            if self.dataset[ds][1] != 1]
            k = min(s2cfg.grpo_normal_per_epoch, len(normal_local))
            grpo_normal_set = set(random.Random(1000 + epoch).sample(normal_local, k))
        n_contrib = 0
        for local_idx, (feat_idx, ds_idx) in enumerate(
            zip(range(len(self.train_features)), self._train_idx)
        ):
            _, label, _ = self.dataset[self._train_idx[local_idx]]
            is_hard    = (label == 1)
            # A sample contributes a gradient iff one of its enabled losses
            # will actually run.  Skip non-contributors entirely to avoid
            # diluting the per-group means with zeros.
            contributes = (
                (is_hard and (True or s2cfg.use_dir))   # L_plan always fires on hard
                or (not is_hard and (s2cfg.use_reg or local_idx in grpo_normal_set
                                     or s2cfg.normal_plan_coef > 0
                                     or self.safety_geom is not None))
            )
            if not contributes:
                continue
            n_contrib += 1

            # Zero the prompt gradients for this sample (not the optimizer state)
            self._zero_grads()

            l_plan, ade, l_dir, l_reg = self._train_step(
                feat_idx, ds_idx, h_a_refs[local_idx],
                grpo_normal=local_idx in grpo_normal_set,
            )

            totals["plan"] += l_plan
            totals["ade"]  += ade
            totals["dir"]  += l_dir
            totals["reg"]  += l_reg

            g = self._flat_grad()
            if g is not None:
                (hard_grads if is_hard else normal_grads).append(g)

        if use_anchor:
            import random
            idx = list(range(len(self.anchor_features)))
            k = s2cfg.anchor_per_epoch
            if 0 < k < len(idx):
                idx = random.Random(2000 + epoch).sample(idx, k)
            for i in idx:
                self._zero_grads()
                anchor_loss += self._anchor_step(i)
                g = self._flat_grad()
                if g is not None:
                    anchor_grads.append(g)
            anchor_loss /= max(len(idx), 1)

        # sample_mean: one mean over all samples; group_mean: sum of per-group means.
        if hard_grads or normal_grads or anchor_grads:
            if s2cfg.grad_agg == "sample_mean":
                agg = torch.stack(hard_grads + normal_grads + anchor_grads).mean(dim=0)
            else:
                agg = torch.zeros_like((hard_grads + normal_grads + anchor_grads)[0])
                if hard_grads:
                    agg = agg + torch.stack(hard_grads).mean(dim=0)
                if normal_grads:
                    agg = agg + torch.stack(normal_grads).mean(dim=0)
                if anchor_grads:
                    agg = agg + torch.stack(anchor_grads).mean(dim=0)
            self._set_grads(agg)
            # Optional gradient clipping (off when grad_clip is None).
            grad_clip = getattr(self.s2cfg, "grad_clip", None)
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self._params, max_norm=grad_clip)
            self.optimizer.step()
        else:
            print(f"  [epoch {epoch}] WARNING: no gradients collected")

        if self.scheduler is not None:
            self.scheduler.step()

        n = max(n_contrib, 1)
        metrics = {k: v / n for k, v in totals.items()}
        if use_anchor:
            metrics["anchor"] = anchor_loss
        if self._epoch_reward:
            metrics["reward"] = sum(self._epoch_reward) / len(self._epoch_reward)
            self._epoch_reward = []
        if self._epoch_safe:
            metrics["safe"] = sum(self._epoch_safe) / len(self._epoch_safe)
            self._epoch_safe = []
        if self._epoch_reward_normal:
            metrics["reward_normal"] = sum(self._epoch_reward_normal) / len(self._epoch_reward_normal)
            self._epoch_reward_normal = []
        self.loss_history.append({"epoch": epoch, **metrics})
        return metrics

    # ── Evaluation: ADE on a feature list ─────────────────────────────────────

    @torch.no_grad()
    def evaluate_ade(
        self,
        features: List[Dict],
        targets: List[Dict],
        with_suffix: bool = True,
    ) -> float:
        """Compute mean ADE over the given feature/target list."""
        self.extractor.eval()
        pb = self.extractor.prompt_b
        pa = self.extractor.prompt_a
        total_ade = 0.0

        for feat, tgt in zip(features, targets):
            if with_suffix:
                suffix = torch.cat(
                    [pa.tokens.detach(), pb.tokens.detach()], dim=0
                ).unsqueeze(0).to(dtype=torch.bfloat16, device=self.device)
                pred = self.agent.forward(feat, tgt, None, suffix)
            else:
                pred = self.agent.forward(feat, tgt, None, None)

            target_traj = tgt["trajectory"].to(pred["pred_traj"].dtype)
            if target_traj.dim() == 2:
                target_traj = target_traj.unsqueeze(0)
            ade = torch.norm(
                pred["pred_traj"][:, :, :2] - target_traj[:, :, :2], dim=-1
            ).mean()
            total_ade += ade.item()
            torch.cuda.empty_cache()

        return total_ade / max(len(features), 1)

    @torch.no_grad()
    def evaluate_safety(self, features: List[Dict], targets: List[Dict], tokens: List[str],
                        with_suffix: bool = True) -> float:
        """Mean safety surrogate over the frames that have a metric cache."""
        self.extractor.eval()
        suffix = None
        if with_suffix:
            suffix = torch.cat(
                [self.extractor.prompt_a.tokens.detach(), self.extractor.prompt_b.tokens.detach()], dim=0
            ).unsqueeze(0).to(dtype=torch.bfloat16, device=self.device)
        vals = []
        for feat, tgt, tok in zip(features, targets, tokens):
            geom = self.safety_geom.get(tok, self.device)
            if geom is None:
                continue
            pred = self.agent.forward(feat, tgt, None, suffix)["pred_traj"]
            vals.append(safety_loss(pred, tgt["trajectory"], geom, self._safety_spec).item())
            torch.cuda.empty_cache()
        return sum(vals) / len(vals) if vals else 0.0

    @torch.no_grad()
    def evaluate_pdms(self, features: List[Dict], targets: List[Dict], tokens: List[str],
                      with_suffix: bool = True) -> float:
        """Mean PDM reward with [PA | PB] (or no prompt when with_suffix=False);
        eval sampler, fixed per-token seeds."""
        from .pdm_reward import eval_pdms
        self.extractor.eval()
        suffix = None
        if with_suffix:
            suffix = torch.cat(
                [self.extractor.prompt_a.tokens.detach(), self.extractor.prompt_b.tokens.detach()], dim=0
            ).unsqueeze(0).to(dtype=torch.bfloat16, device=self.device)
        return eval_pdms(self.agent, features, targets, tokens, suffix, self.rewarder)

    # ── Checkpoint I/O ────────────────────────────────────────────────────────

    def save_checkpoint(self, epoch: int):
        path = self.out_dir / f"prompt_b_epoch{epoch:04d}.pt"
        torch.save(
            {
                "epoch":        epoch,
                "prompt_b":     self.extractor.prompt_b.state_dict(),
                "prompt_a_tokens": self.extractor.prompt_a.tokens.detach().cpu(),
                "train_pa":     self.train_pa,
                "optimizer":    self.optimizer.state_dict(),
                "loss_history": self.loss_history,
            },
            path,
        )
        print(f"  Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.extractor.prompt_b.load_state_dict(ckpt["prompt_b"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.loss_history = ckpt.get("loss_history", [])
        print(f"  Loaded checkpoint: {path}  (epoch {ckpt['epoch']})")
        return ckpt["epoch"]

    # ── Loss curve ────────────────────────────────────────────────────────────

    def plot_loss_curve(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs  = [h["epoch"] for h in self.loss_history]
        plan    = [h["plan"]  for h in self.loss_history]
        ade     = [h["ade"]   for h in self.loss_history]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(epochs, plan, "b-", lw=1.5, label="L_plan (combined)")
        axes[0].plot(epochs, ade,  "r--", lw=1.5, label="ADE (no heading)")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
        axes[0].set_title("Stage 2 Planning Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

        dir_vals = [h["dir"] for h in self.loss_history]
        reg_vals = [h["reg"] for h in self.loss_history]
        axes[1].plot(epochs, dir_vals, "g-",  lw=1.5, label="L_dir (hard)")
        axes[1].plot(epochs, reg_vals, "m--", lw=1.5, label="L_reg (normal)")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
        axes[1].set_title("Stage 2 Regularization Losses"); axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = self.out_dir / "stage2_loss_curve.png"
        fig.savefig(str(path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Loss curve saved: {path}")
