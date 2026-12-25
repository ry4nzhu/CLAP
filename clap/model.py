"""
model.py — Soft Prompt A and Representation Extractor.

PromptA
    Learnable sequence of m soft tokens in LLM embedding space.
    Only this module has requires_grad=True during training.

RepresentationExtractor
    Wraps a frozen ``BackboneBase`` (``ReCogDriveBackbone`` or
    ``DriveVLABackbone``) and injects PromptA tokens either *after* the
    last visual token (ReCogDrive) or *before* the full sequence
    (DriveVLA) — selected by ``backbone.prompt_injection_mode``.
    Returns L2-normalised mean-pooled representations from a chosen LLM
    layer, pooled over the PromptA positions (gradients flow cleanly
    back to ``prompt_a.tokens``).

Injection layout (append_after_visual):
    [padding] [<img> tokens] [visual tokens × N] [</img>] [Prompt A × m] [instruction]

Injection layout (prepend):
    [Prompt A × m] [padding] [visual tokens × N] [instruction]
"""
from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptA(nn.Module):
    """
    Learnable soft-prompt tokens: shape [m, d_llm].
    Initialised with small Gaussian noise (std=init_std) so that the prompt
    starts as a near-zero perturbation of the embedding space.
    """

    def __init__(self, length: int, d_llm: int, init_std: float = 0.01):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(length, d_llm) * init_std)

    @property
    def length(self) -> int:
        return self.tokens.shape[0]

    @property
    def d_llm(self) -> int:
        return self.tokens.shape[1]


class RepresentationExtractor(nn.Module):
    """
    Forward pass with PromptA injection.

    The backbone (VLM weights) is entirely frozen. Only PromptA participates
    in the computation graph during training.

    Args:
        backbone      : A ``BackboneBase`` instance (ReCogDrive or DriveVLA).
        prompt_a      : PromptA module.
        extract_layer : Which LLM transformer block's output to use for
                        representation. 0 = first block (recommended).
        pooling       : "mean" or "cls" over Prompt A token positions.
    """

    def __init__(
        self,
        backbone,
        prompt_a: PromptA,
        extract_layer: int = 0,
        pooling: str = "mean",
        pool_mode: str = "auto",
    ):
        super().__init__()
        self.backbone      = backbone
        self.prompt_a      = prompt_a
        self.extract_layer = extract_layer
        self.pooling       = pooling
        # ``pool_mode`` selects which TOKEN POSITIONS to pool over (separate
        # from ``pooling`` which is the within-position aggregator):
        #   "auto"     — backbone-default: PA positions for "append_after_visual",
        #                last visual position for "prepend".
        #   "vis_all"  — mean over every <image_pad> position in the input.
        #   "vis_last" — mean over the LAST <image_pad> position only.
        self.pool_mode     = pool_mode

        # Freeze all VLM weights (backbone adapters already do this, but we
        # re-apply defensively so construction order can't leak grads).
        for p in backbone.model.parameters():
            p.requires_grad_(False)

    # ── Backbone-delegated injection position ────────────────────────────────

    def _injection_position(self, prepared: dict) -> int:
        """Resolve where Prompt A is spliced into the LLM input."""
        mode = self.backbone.prompt_injection_mode
        if mode == "append_after_visual":
            return int(prepared["visual_token_positions"][-1].item()) + 1
        if mode == "prepend":
            return 0
        raise ValueError(f"Unknown prompt_injection_mode: {mode!r}")

    def _pooling_positions(
        self,
        prepared: dict,
        prompt_pos: torch.Tensor,
        prompt_shift: int,
    ) -> torch.Tensor:
        """
        Resolve which hidden-state positions to pool for the representation.

        - ``append_after_visual`` (ReCogDrive): pool over the learnable prompt
          positions themselves — Prompt A/B sits AFTER the visual tokens, so
          causal attention lets the prompt attend to every visual token.

        - ``prepend`` (DriveVLA): pool over the LAST visual-token position
          (shifted by the prompt length).  In a causal LM, prompt tokens
          placed at position 0 cannot see any visual content — their hidden
          states are image-independent, so pooling there yields identical
          representations for all frames (collapsed t-SNE).  Mean-pooling
          over all ~4k visual-token positions over-averages and tends to
          collapse to a single direction too.  The last visual token is the
          symmetric analog of "Prompt A positions in append mode": it
          attends causally to every visual token AND to Prompt A, so its
          hidden state is both highly frame-specific and gradient-connected
          to the prompt.
        """
        # Backbone-agnostic overrides (set via ``pool_mode`` constructor arg).
        # These pool over <image_pad> positions in the original input, which
        # the AlpaMayoBackbone records under ``image_pad_positions``.  In
        # ``append_after_visual`` mode (PA at end), visual positions are
        # unchanged by the splice; in ``prepend`` mode they shift by
        # ``prompt_shift``.
        if self.pool_mode in ("vis_all", "vis_last"):
            vis_pad = prepared.get("image_pad_positions")
            if vis_pad is None or vis_pad.numel() == 0:
                # Fall back to default behaviour if the backbone didn't
                # publish image_pad_positions.
                pass
            else:
                vis_pad = vis_pad.to(prompt_pos.device)
                if self.backbone.prompt_injection_mode == "prepend":
                    vis_pad = vis_pad + prompt_shift
                if self.pool_mode == "vis_last":
                    return vis_pad[-1:]
                return vis_pad

        # ``inst_last`` — pool at the last position of the SPLICED sequence.
        # With the [visual] [PA] [PB] [instruction] layout the last instruction token
        # causally attends to every visual + PA + PB token before it, so
        # pooling there gives a non-zero L_reg / L_dir signal under
        # Qwen3-VL's causal attention.  Pool position depends on the
        # *spliced* sequence length, NOT the original input length.
        if self.pool_mode == "inst_last":
            ids = prepared.get("input_ids")
            if ids is not None:
                spliced_len = int(ids.shape[1]) + int(prompt_shift)
                return torch.tensor(
                    [spliced_len - 1], device=prompt_pos.device, dtype=torch.long,
                )

        # ``inst_all`` — pool over EVERY instruction token after the splice.
        # Same rationale as inst_last but with many more positions, which
        # multiplies the L_reg / L_dir magnitude by ~|instruction| and gives
        # the regularization terms real gradient authority.  Instruction
        # range in the spliced sequence is
        # ``[last_image_pad + 1 + prompt_shift, spliced_len - 1]``.
        if self.pool_mode == "inst_all":
            ids     = prepared.get("input_ids")
            vis_pad = prepared.get("image_pad_positions")
            if ids is not None and vis_pad is not None and vis_pad.numel() > 0:
                splice_pos  = int(vis_pad[-1].item()) + 1
                spliced_len = int(ids.shape[1]) + int(prompt_shift)
                start       = splice_pos + int(prompt_shift)
                end         = spliced_len  # exclusive
                if end > start:
                    return torch.arange(
                        start, end, device=prompt_pos.device, dtype=torch.long,
                    )
            # Fall back to inst_last if instruction region is empty.
            if ids is not None:
                spliced_len = int(ids.shape[1]) + int(prompt_shift)
                return torch.tensor(
                    [spliced_len - 1], device=prompt_pos.device, dtype=torch.long,
                )

        mode = self.backbone.prompt_injection_mode
        if mode == "append_after_visual":
            # Special case: empty Prompt A (Stage-1-skipped path) means
            # ``prompt_pos`` is empty.  Fall back to the seq-last position
            # (i.e. the position that *would* be Prompt A) so pooling still
            # yields one row instead of crashing.
            if prompt_pos.numel() == 0:
                seq_len_prep = (
                    prepared.get("input_ids").shape[1]
                    if "input_ids" in prepared else None
                )
                if seq_len_prep is not None:
                    return torch.tensor(
                        [seq_len_prep + prompt_shift - 1],
                        device=prompt_pos.device,
                        dtype=torch.long,
                    )
            return prompt_pos
        if mode == "prepend":
            visual_pos = prepared.get("visual_token_positions")
            if visual_pos is None or visual_pos.numel() == 0:
                # Degenerate fallback: pool over prompt positions (the caller
                # will see image-independent reps — still better than crash).
                return prompt_pos
            # Last visual token only: single position with full causal view.
            last_vis = visual_pos[-1:].to(prompt_pos.device)
            return last_vis + prompt_shift
        raise ValueError(f"Unknown prompt_injection_mode: {mode!r}")

    # ── Core forward ──────────────────────────────────────────────────────────

    def forward(self, img_path: str, device: Optional[str] = None) -> torch.Tensor:
        """
        Run one image through the model with PromptA injected.

        Returns:
            rep : float32 L2-normalised representation, shape [d_llm].
                  Connected to PromptA's computation graph (for grad).
        """
        if device is None:
            device = str(self.prompt_a.tokens.device)

        # ── 1. Tokenise image + query (backbone-specific) ─────────────────
        prepared = self.backbone.prepare_input(img_path, device)
        attention_mask = prepared["attention_mask"]

        # ── 2. Build input_embeds with visual features injected ───────────
        input_embeds = self.backbone.inject_visual_features(prepared, device)
        #    [1, L, d_llm]

        # ── 3. Splice in Prompt A at the backbone-appropriate position ────
        inject_pos = self._injection_position(prepared)
        m = self.prompt_a.length
        prompt_embeds = self.prompt_a.tokens.unsqueeze(0).to(
            dtype=input_embeds.dtype, device=device
        )   # [1, m, d_llm]

        new_embeds = torch.cat(
            [
                input_embeds[:, :inject_pos, :],
                prompt_embeds,
                input_embeds[:, inject_pos:, :],
            ],
            dim=1,
        )   # [1, L+m, d_llm]

        new_attn = torch.cat(
            [
                attention_mask[:, :inject_pos],
                torch.ones(1, m, dtype=attention_mask.dtype, device=device),
                attention_mask[:, inject_pos:],
            ],
            dim=1,
        )   # [1, L+m]

        # ── 4. Run LLM up to ``extract_layer`` (early-exit hook) ──────────
        hidden = self.backbone.forward_lm_to_layer(
            new_embeds, new_attn, self.extract_layer
        )   # [1, L+m, d_llm] — but some backbones (e.g. recogdrive's
            # Qwen2 layer hook) return [L+m, d_llm].  Normalize to 3D.
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)

        # ── 5. Pool (see _pooling_positions for mode-specific rationale) ─
        prompt_pos = torch.arange(inject_pos, inject_pos + m, device=hidden.device)
        pool_pos   = self._pooling_positions(prepared, prompt_pos, prompt_shift=m)
        pool_hidden = hidden[0, pool_pos, :].float()   # [P, d_llm]

        if self.pooling == "mean":
            rep = pool_hidden.mean(dim=0)          # [d_llm]
        else:  # "cls" — use first pooled position as the aggregate
            rep = pool_hidden[0]

        return F.normalize(rep, dim=-1)            # [d_llm]

    # ── Batch convenience (no grad) for evaluation ────────────────────────────

    @torch.no_grad()
    def extract_batch(
        self, img_paths: list, device: Optional[str] = None
    ) -> torch.Tensor:
        """Forward multiple images without gradient. Returns [N, d_llm]."""
        reps = [self(p, device) for p in img_paths]
        return torch.stack(reps)


class Stage2Extractor(RepresentationExtractor):
    """
    Extends RepresentationExtractor for Stage 2 by injecting both Prompt A
    (frozen) and Prompt B (trainable) in the LLM input sequence:

        [..., visual tokens, Prompt A × m, Prompt B × n, instruction]   (append)
        [Prompt A × m, Prompt B × n, ..., visual tokens, instruction]   (prepend)

    forward() extracts representations from Prompt B token positions so that
    gradients flow to prompt_b.tokens (Prompt B is the only trainable param).

    forward_ref() injects only Prompt A (same as Stage 1) and extracts from
    Prompt A positions — used to compute the reference h_i(A) baseline.
    """

    def __init__(
        self,
        backbone,
        prompt_a: PromptA,
        prompt_b: PromptA,          # PromptA class serves for B too (same shape)
        extract_layer: int = 0,
        pooling: str = "mean",
        pool_mode: str = "auto",
    ):
        super().__init__(backbone, prompt_a, extract_layer, pooling, pool_mode)
        self.prompt_b = prompt_b
        self.train_pa = False   # set by Stage2Trainer for --s2-train-pa

        # Prompt A is frozen in Stage 2 unless train_pa is set
        for p in self.prompt_a.parameters():
            p.requires_grad_(False)

    # ── h(A, B): representation with both prompts (grad → Prompt B) ───────────

    def forward(self, img_path: str, device: Optional[str] = None) -> torch.Tensor:
        """
        Inject [Prompt A (frozen) | Prompt B (trainable)] and extract from
        Prompt B positions. Returns L2-normalised [d_llm] tensor connected to
        prompt_b.tokens.
        """
        if device is None:
            device = str(self.prompt_b.tokens.device)

        prepared = self.backbone.prepare_input(img_path, device)
        attention_mask = prepared["attention_mask"]
        input_embeds = self.backbone.inject_visual_features(prepared, device)

        inject_pos = self._injection_position(prepared)
        m = self.prompt_a.length
        n = self.prompt_b.length

        # Prompt A is detached unless train_pa; Prompt B stays in graph.
        pA_t = self.prompt_a.tokens if self.train_pa else self.prompt_a.tokens.detach()
        pA = pA_t.unsqueeze(0).to(
            dtype=input_embeds.dtype, device=device
        )   # [1, m, d_llm]
        pB = self.prompt_b.tokens.unsqueeze(0).to(
            dtype=input_embeds.dtype, device=device
        )   # [1, n, d_llm]

        new_embeds = torch.cat(
            [input_embeds[:, :inject_pos], pA, pB, input_embeds[:, inject_pos:]], dim=1
        )   # [1, L+m+n, d_llm]

        new_attn = torch.cat(
            [
                attention_mask[:, :inject_pos],
                torch.ones(1, m + n, dtype=attention_mask.dtype, device=device),
                attention_mask[:, inject_pos:],
            ],
            dim=1,
        )

        hidden = self.backbone.forward_lm_to_layer(
            new_embeds, new_attn, self.extract_layer
        )   # [1, L+m+n, d_llm]

        # Prompt B positions: [inject_pos+m, inject_pos+m+n).
        # In prepend mode, causal attention prevents Prompt B (position 0+)
        # from seeing any visual content, so pool over visual positions (shifted
        # by m+n for the prompts spliced in before them).  Gradients still flow
        # to Prompt B because visual tokens attend back to it causally.
        b_start = inject_pos + m
        b_end   = inject_pos + m + n
        b_pos   = torch.arange(b_start, b_end, device=hidden.device)
        pool_pos = self._pooling_positions(prepared, b_pos, prompt_shift=m + n)
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)
        pool_hidden = hidden[0, pool_pos, :].float()   # [P, d_llm]

        rep = pool_hidden.mean(dim=0) if self.pooling == "mean" else pool_hidden[0]
        return F.normalize(rep, dim=-1)

    # ── h(A): reference representation with Prompt A only (no grad needed) ────

    @torch.no_grad()
    def forward_ref(self, img_path: str, device: Optional[str] = None) -> torch.Tensor:
        """
        Inject only Prompt A (same as Stage 1) and extract from Prompt A
        positions. Used to compute the per-frame h_i(A) reference baseline
        for L_dir and L_reg.  Returns [d_llm] float32 tensor (CPU).
        """
        # Delegate to parent's forward, which injects only Prompt A and
        # pools over Prompt A positions.
        rep = RepresentationExtractor.forward(self, img_path, device)
        return rep.cpu()
