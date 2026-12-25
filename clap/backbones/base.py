"""
base.py — Abstract backbone interface for CLAP.

CLAP (Stage 1 + Stage 2 + baseline) was originally hard-coded to
ReCogDrive (InternVL-2.5 + Qwen2).  This module defines a minimal
``BackboneBase`` interface that a VLM backbone must implement for CLAP
to run on it, and centralizes every ReCogDrive-specific assumption that
used to be scattered across model.py / train.py / stages.py.

A concrete backbone packages the agent + representation-extraction
pipeline for one VLM (e.g. ReCogDrive or DriveVLA).  All CLAP code
accesses the VLM only through these methods — never by reaching into
``backbone.model.language_model.config.hidden_size`` etc.

Contract
--------
The interface has two halves:

  (1) Stage-1 representation pipeline
        prepare_input            → tokenize image+query
        inject_visual_features   → build input_embeds from input_ids
        get_lm_layer / forward_lm_to_layer
                                 → run LLM up to a chosen layer
        prompt_injection_mode    → "append_after_visual" or "prepend"

  (2) Stage-2 / baseline planning pipeline
        prepare_planning_feature → build (feature, target) for one token
        compute_planning_ade     → differentiable ADE given a suffix
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn


PromptInjectionMode = Literal["append_after_visual", "prepend"]


class BackboneBase(ABC):
    """Minimal interface a VLM backbone must expose for CLAP."""

    # ── Core model handles ────────────────────────────────────────────────────

    @property
    @abstractmethod
    def model(self) -> nn.Module:
        """The frozen VLM module (used for ``.parameters()`` etc.)."""

    @property
    @abstractmethod
    def tokenizer(self) -> Any:
        """HuggingFace-compatible tokenizer."""

    @property
    @abstractmethod
    def d_llm(self) -> int:
        """LLM hidden dim (1536 for ReCogDrive/Qwen2, 4096 for DriveVLA/Emu3)."""

    @property
    @abstractmethod
    def model_dtype(self) -> torch.dtype:
        """Model parameter dtype (typically torch.bfloat16)."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Device string (e.g. 'cuda:0')."""

    @property
    @abstractmethod
    def prompt_injection_mode(self) -> PromptInjectionMode:
        """
        Where Prompt A / Prompt B should be inserted in the LLM input:
          * "append_after_visual" — right after the last visual token
            (ReCogDrive — preserves the InternVL2.5 layout).
          * "prepend"             — at position 0 (DriveVLA — required by
            the Emu3 Action-Expert attention mask).
        """

    # ── Stage-1 representation pipeline ───────────────────────────────────────

    @abstractmethod
    def prepare_input(self, img_path: str, device: str) -> Dict[str, Any]:
        """
        Tokenize one front-camera image plus the CLAP query.

        Returns a dict with at least:
            input_ids             : LongTensor [1, L]
            attention_mask        : LongTensor [1, L]
            visual_token_positions: LongTensor [V] — positions of visual
                                    tokens in the sequence.  For ReCogDrive
                                    these are <IMG_CONTEXT> positions; for
                                    DriveVLA these are VQ-code positions.
            extras                : backbone-specific objects (e.g.
                                    pixel_values) that ``inject_visual_features``
                                    may consume.
        """

    @abstractmethod
    def inject_visual_features(
        self, prepared: Dict[str, Any], device: str
    ) -> torch.Tensor:
        """
        Build the ``input_embeds`` tensor that the LLM will consume.

        For ReCogDrive: embeds ``input_ids`` via the token embedding table,
        then overwrites the <IMG_CONTEXT> positions with ViT features from
        ``prepared["pixel_values"]``.

        For DriveVLA: simply embeds ``input_ids`` — VQ codes live in the
        vocabulary so no additional injection is required.

        Returns a tensor of shape [1, L, d_llm] with backbone's dtype.
        """

    @abstractmethod
    def forward_lm_to_layer(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        extract_layer: int,
    ) -> torch.Tensor:
        """
        Run the LLM forward pass up to (and including) ``extract_layer`` and
        return its output hidden states.  Implementations should use a
        forward hook + early exit so that layers past ``extract_layer`` are
        not computed.  The returned tensor MUST remain in the autograd graph
        (so gradients flow back to the injected Prompt A / Prompt B
        embeddings).

        Returns tensor of shape [1, L, d_llm].
        """

    # ── Stage-2 / baseline planning pipeline ──────────────────────────────────

    @abstractmethod
    def build_features_targets(
        self, tokens, data_root: str, data_split: str
    ) -> Tuple[list, list, list]:
        """
        Build per-token ``(feature, target)`` pairs for the planning loss.

        Returns (features, targets, ordered_tokens) where ``ordered_tokens``
        is the subset of input tokens that were successfully loaded (same
        order as ``features`` / ``targets``).

        The shapes of the returned dicts are backbone-specific; they are
        consumed only by ``compute_planning_ade`` of the same backbone.
        """

    @abstractmethod
    def compute_planning_ade(
        self,
        feature: Dict[str, Any],
        target: Dict[str, Any],
        suffix_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the planning head with an optional learnable suffix and return
        a differentiable scalar ADE plus the predicted trajectory tensor.

        Args:
            feature         : one entry from ``build_features_targets`` features.
            target          : corresponding target dict with at least
                              ``trajectory`` (absolute xy-yaw tensor) or
                              ``gt_abs`` (numpy).
            suffix_embeds   : learnable embedding tensor of shape
                              [1, k, d_llm], or None for the base case.

        Returns:
            ade      : 0-D tensor (scalar L2-ADE), connected to ``suffix_embeds``.
            pred_xy  : [T, 2] tensor of predicted xy positions (for metrics).
        """

    # ── Optional hook — called once before any training begins ────────────────

    def prepare_for_training(self) -> None:
        """Called once after construction.  Override for ops like monkey-patching
        a forward method or freeing auxiliary encoders."""
        return None
