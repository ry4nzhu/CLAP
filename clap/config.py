"""
config.py — All hyperparameters for the contrastive learning experiment.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


# ── Default paths ─────────────────────────────────────────────────────────────
_DEFAULT_VLM_PATH = (
    "checkpoints/"
    "ReCogDrive_VLM_2B/ReCogDrive_VLM_2B"
)
_DEFAULT_CHECKPOINT = (
    "checkpoints/"
    "Diffusion_Planner_2B/Diffusion_Planner_2B/Diffusion_Planner_For_2B.ckpt"
)
_DEFAULT_DATA_ROOT = "navsim_workspace/dataset"


@dataclass
class PromptConfig:
    """Soft Prompt A configuration."""
    length: int = 10          # m: number of soft tokens
    init_std: float = 0.01    # Gaussian initialisation σ


@dataclass
class TrainConfig:
    """Training loop configuration."""
    epochs: int = 50
    lr: float = 1e-3
    lr_scheduler: str = "cosine"     # "cosine" or "none"
    temperature: float = 0.07        # τ for SupCon loss
    batch_size: int = 32             # total frames per logical batch
    hard_ratio: float = 0.40         # fraction of hard frames per batch
    representation_layer: int = 0    # 0 = first transformer block output
    pooling: str = "mean"            # "mean" or "cls" over visual positions
    grad_accum_steps: int = 1        # gradient accumulation (for larger datasets)
    log_every: int = 5               # print loss every N epochs
    save_every: int = 10             # save checkpoint every N epochs


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    tsne_perplexity: float = 5.0     # perplexity for t-SNE (small for small datasets)
    tsne_n_iter: int = 1000
    cv_folds: int = 5                # folds for linear separability cross-validation
    rho_topk: int = 1                # top-k directions of d* used for rho computation


@dataclass
class DataConfig:
    """Dataset configuration."""
    roadblock_id: str = "19523"
    data_split: str = "trainval"
    data_root: str = _DEFAULT_DATA_ROOT
    # Path to a JSON file: {"hard": [token, ...], "normal": [token, ...]}
    # If None, uses the built-in example labels in dataset.py.
    label_file: Optional[str] = None


@dataclass
class Stage2Config:
    """Stage 2: Prompt B planning optimization configuration."""
    # Prompt B
    prompt_b_length: int    = 10
    prompt_b_init_std: float = 0.01

    # Loss weights
    lambda_dir: float = 0.1
    lambda_reg: float = 0.1

    # Ablation flags
    use_dir: bool = True   # False → skip L_dir entirely
    use_reg: bool = True   # False → skip L_reg entirely

    # Training
    epochs: int       = 100
    lr: float         = 1e-3
    lr_scheduler: str = "cosine"
    log_every: int    = 10
    save_every: int   = 20

    # Representation layer for L_dir / L_reg
    representation_layer: int = 0

    # Optional gradient clipping for Prompt B (None = no clipping).
    grad_clip: Optional[float] = None
    # Joint fine-tuning: also train the Stage 1 Prompt A in Stage 2.
    # pa_lr=None uses the Prompt B lr.
    train_prompt_a: bool = False
    pa_lr: Optional[float] = None
    # Optional L2 reg on Prompt B norm.  ``0.0`` disables.
    suffix_reg: float = 0.0

    # Regularization mode for L_reg on NORMAL frames:
    #   "hidden" — penalise ||h_j(A,B) - h_j(A)||^2 at the pooled layer
    #   "traj"   — penalise ADE(pred_traj(A,B), pred_traj(A)) in trajectory
    #              space, same units as L_plan
    reg_mode: str = "hidden"

    # Planning objective on HARD frames:
    #   "ade"  — L_plan (ADE + 0.5·heading vs GT)
    #   "grpo" — policy gradient on the NAVSIM PDM score (pdm_reward.py),
    #            plus grpo_ade_coef · ADE as an anchor.  Prompt B is restored
    #            by val-hard PDMS instead of val-hard ADE.
    # How per-sample Prompt B gradients are combined each epoch:
    #   "group_mean"  — mean over hard + mean over normal
    #   "sample_mean" — mean over all contributing samples
    grad_agg: str = "group_mean"

    plan_objective: str = "ade"
    grpo_group: int = 8
    grpo_gamma: float = 0.6            # per-denoising-step discount (ReCogDrive default)
    grpo_ade_coef: float = 0.1
    grpo_reward: str = "pdms"          # "pdms" or "safety" (NC·DAC·TTC)
    # Also apply the GRPO objective to normal frames (a random subset of
    # grpo_normal_per_epoch per epoch), so Prompt B is rewarded for keeping
    # normal frames safe rather than only for not moving their hidden states.
    grpo_normal: bool = False
    grpo_normal_per_epoch: int = 8
    # Weight of the ADE L_plan (vs GT) on normal frames.  0 = L_plan on
    # hard frames only.  Normal frames are labeled training data,
    # so replaying their GT keeps Prompt B from degrading them.
    normal_plan_coef: float = 0.0
    # One-sided progress term on normal frames (requires normal_plan_coef > 0):
    # coef · relu(‖gt_T‖ − ‖pred_T‖), the shortfall of the predicted 4 s
    # displacement vs GT.  Hard frames are left free to slow down.
    normal_progress_coef: float = 0.0
    # Anchor frames (label cache field anchor_trainval_tokens): unlabelled
    # trainval frames whose Prompt A+B trajectory is pulled toward the
    # un-prompted model's own trajectory (ADE, xy), so no GT is needed.  They
    # form a third gradient group (group_mean) with weight anchor_coef;
    # anchor_per_epoch > 0 samples that many anchors per epoch.
    anchor_coef: float = 0.0
    anchor_per_epoch: int = 0
    # Weight of the differentiable safety surrogate (safety_loss.py: collision,
    # TTC and drivable-area violation depth beyond the GT trajectory's) on
    # every training frame, hard and normal.  The same weight adds the mean
    # validation surrogate to the Prompt B restore metric.
    safety_coef: float = 0.0
    # Overrides of safety_loss.DEFAULT_SPEC, e.g. "ttc_mode=grad,w_ttc=1".
    safety_spec: str = ""

    # Prompt B selection:
    #   "val"       — best val ADE (val-hard ADE / PDMS when available)
    #   "pdms_gate" — best mean PDMS over train-hard + val frames, with the
    #                 un-prompted model as a candidate: if no checkpoint beats
    #                 it, no prompt is deployed (Stage2Trainer.gated = True).
    select: str = "val"
    select_every: int = 5


@dataclass
class Config:
    """Top-level experiment configuration."""
    prompt: PromptConfig = field(default_factory=PromptConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    data: DataConfig = field(default_factory=DataConfig)
    stage2: Stage2Config = field(default_factory=Stage2Config)

    vlm_path: str = _DEFAULT_VLM_PATH
    checkpoint_path: str = _DEFAULT_CHECKPOINT
    device: str = "cuda"
    output_dir: str = "clap/results"
    seed: int = 42
