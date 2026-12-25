"""
drivevla.py — DriveVLA-W0 (Emu3-Pi0) backbone for CLAP.

  * ``prepare_input`` / ``inject_visual_features`` /
    ``forward_lm_to_layer`` for Stage 1 representation extraction.
  * ``sample_actions`` is patched to take a soft prompt, spliced in right
    after the last visual token.
  * ``compute_planning_ade`` runs the patched ``sample_actions`` and the
    differentiable relative→absolute pose integration for ADE.

Layout of the generated VLM input ids for one token (Emu3 format):
    [BOS][prev cmd text][<|visual token …|> × V_prev][BOA][prev_act][EOA]
    [prev_future × 2][EOA][cur cmd text][<|visual token …|> × V_cur][BOA]
This module treats the union of VQ-token positions as
``visual_token_positions`` for CLAP pooling / injection logic.
"""
from __future__ import annotations

import json
import os
import random
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .base import BackboneBase, PromptInjectionMode


# ─────────────────────────────────────────────────────────────────────────────
#  Default DriveVLA-W0 asset paths, under $DRIVEVLA_ROOT.
# ─────────────────────────────────────────────────────────────────────────────
_DRIVEVLA_REPO_ROOT = Path(
    os.environ.get(
        "MY_OPEN_EMMA_ROOT",
        ".",
    )
)
_DRIVEVLA_ROOT = Path(os.environ.get("DRIVEVLA_ROOT", str(_DRIVEVLA_REPO_ROOT / "DriveVLA-W0")))

DEFAULT_EMU_HUB               = str(_DRIVEVLA_ROOT / "hf_drivevla" /
                                    "Emu3_Flow_Matching_Action_Expert_PDMS_87.2")
DEFAULT_VLM_MODEL_PATH        = str(_DRIVEVLA_ROOT / "pretrained_models" /
                                    "Emu3-Stage1")
DEFAULT_VISION_TOKENIZER_PATH = str(_DRIVEVLA_ROOT / "pretrained_models" /
                                    "Emu3-VisionTokenizer")
DEFAULT_ACTION_TOKENIZER_PATH = str(_DRIVEVLA_ROOT / "configs" / "fast")
DEFAULT_NORM_STATS_PATH       = str(
    _DRIVEVLA_ROOT / "configs" / "normalizer_navsim_trainval" / "norm_stats.json"
)


# ─────────────────────────────────────────────────────────────────────────────
#  Constants.
# ─────────────────────────────────────────────────────────────────────────────
VISUAL_TOKEN_PATTERN   = "<|visual token {token_id:0>6d}|>"
COMMAND_TEXT           = ["go left", "go straight", "go right", "unknown"]
CURRENT_FRAME_OFFSET   = -1
PREV_1S_FRAME_OFFSET   = -3
FUTURE_STEPS           = 8
ACTION_DIM             = 3
IMAGE_SIZE             = (256, 144)
IMAGE_MIN_PIXELS       = 256 * 144


# ─────────────────────────────────────────────────────────────────────────────
#  Utility helpers.
# ─────────────────────────────────────────────────────────────────────────────

def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _get_torch_dtype(name: str) -> torch.dtype:
    return {
        "float16":  torch.float16,
        "bfloat16": torch.bfloat16,
        "float32":  torch.float32,
    }[name]


def _ensure_pil_image(img):
    from PIL import Image
    if isinstance(img, Image.Image):
        return img.convert("RGB").resize(IMAGE_SIZE)
    if isinstance(img, np.ndarray):
        return Image.fromarray(img.astype(np.uint8)).convert("RGB").resize(IMAGE_SIZE)
    return Image.open(img).convert("RGB").resize(IMAGE_SIZE)


def _encode_image_to_vq_tokens(img, vision_model, vision_processor, device):
    pix = vision_processor(
        _ensure_pil_image(img), return_tensors="pt",
    )["pixel_values"].to(device)
    with torch.no_grad():
        codes = vision_model.encode(pix)
    if codes.ndim == 4:
        codes = codes.squeeze(0)
    return codes.detach().cpu().to(torch.long)


def _to_videostr(video_tokens):
    parts = []
    for frame in video_tokens:
        parts.append("".join(
            VISUAL_TOKEN_PATTERN.format(token_id=int(t))
            for t in frame.flatten()
        ))
    return "".join(parts)


def _format_video_prompt(tokenizer, video_tokens):
    f, h, w = video_tokens.shape
    return (
        tokenizer.boi_token + f"{f}*{h}*{w}" + tokenizer.img_token
        + _to_videostr(video_tokens)
        + tokenizer.eof_token + tokenizer.eoi_token
    )


# ── SE(2) / action helpers ────────────────────────────────────────────────────

def _se2_to_matrix(pose):
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], dtype=np.float64)


def _matrix_to_se2(m):
    return np.array(
        [m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])], dtype=np.float32,
    )


def _relative_step(a, b):
    return _matrix_to_se2(np.linalg.inv(_se2_to_matrix(a)) @ _se2_to_matrix(b))


def _compute_history_relative_steps(agent_input):
    poses = np.stack(
        [s.ego_pose for s in agent_input.ego_statuses], axis=0,
    )
    if poses.shape[0] < 6:
        raise ValueError(f"Need >=6 history poses, got {poses.shape[0]}")
    return np.stack(
        [_relative_step(poses[i], poses[i + 1]) for i in range(poses.shape[0] - 1)],
        axis=0,
    ).astype(np.float32)


def _normalize_actions(actions, low, high):
    return np.clip(
        2.0 * (actions - low) / (high - low + 1e-8) - 1.0, -1.0, 1.0,
    ).astype(np.float32)


def _denormalize_actions_np(actions, low, high):
    return 0.5 * (actions + 1.0) * (high - low) + low


def _denormalize_actions_tensor(actions, low, high):
    return 0.5 * (actions + 1.0) * (high - low) + low


# ── VLM input construction ────────────────────────────────────────────────────

def _wrap_action_sequence(tokenizer, action_ids):
    boa = tokenizer.encode(tokenizer.boa_token)[0]
    eoa = tokenizer.encode(tokenizer.eoa_token)[0]
    return torch.tensor([boa] + action_ids + [eoa], dtype=torch.long)


def _encode_action_ids(action_tokenizer, norm_actions, last_vocab_idx):
    return [last_vocab_idx - aid for aid in action_tokenizer(norm_actions)[0]]


def _build_vlm_inputs(
    tokenizer, action_tokenizer, agent_input,
    vision_model, vision_processor,
    action_low, action_high, device,
    text_notice: Optional[str] = None,
):
    """Tokenize a NavSim AgentInput for Emu3. Returns (input_ids, attn, pre_action, cmd).

    If ``text_notice`` is given, the notice string is inserted **at the head
    of the prev-frame section, right after BOS** — i.e. the prompt becomes
    ``[BOS] + " " + text_notice + " " + COMMAND_TEXT[prev_cmd] + prev_img_prompt
    + ... + COMMAND_TEXT[cur_cmd] + cur_img_prompt + [BOA]``.

    Why this placement: Emu3's action head decodes from the final BOA position
    and uses RoPE attention, so its learned behaviour depends on *relative*
    offsets between cur_img_prompt → cur_act_ids → BOA. Splicing text inside
    the cur section (between cur_cmd and cur_img_prompt) shifts BOA's relative
    distance to cur_img_prompt and breaks the action expert. Putting the
    notice at the head of the prev section preserves every relative offset
    inside the cur section while still letting attention soft-aggregate the
    notice across the long-range context.
    """
    cur_idx  = len(agent_input.ego_statuses) + CURRENT_FRAME_OFFSET
    prev_idx = len(agent_input.ego_statuses) + PREV_1S_FRAME_OFFSET

    cur_cmd  = np.asarray(
        agent_input.ego_statuses[cur_idx].driving_command, dtype=np.float32,
    )
    prev_cmd = np.asarray(
        agent_input.ego_statuses[prev_idx].driving_command, dtype=np.float32,
    )

    cur_vq  = _encode_image_to_vq_tokens(
        agent_input.cameras[cur_idx].cam_f0.image,
        vision_model, vision_processor, device,
    )
    prev_vq = _encode_image_to_vq_tokens(
        agent_input.cameras[prev_idx].cam_f0.image,
        vision_model, vision_processor, device,
    )

    cur_img_prompt  = _format_video_prompt(tokenizer, cur_vq)
    prev_img_prompt = _format_video_prompt(tokenizer, prev_vq)

    rel_steps   = _compute_history_relative_steps(agent_input)
    cur_pre     = _normalize_actions(rel_steps[2:5], action_low, action_high)
    prev_pre    = _normalize_actions(rel_steps[0:3], action_low, action_high)
    prev_future = _normalize_actions(rel_steps[3:5], action_low, action_high)

    last_vocab = tokenizer.pad_token_id - 1
    cur_act_ids  = _encode_action_ids(action_tokenizer, cur_pre,     last_vocab)
    prev_act_ids = _encode_action_ids(action_tokenizer, prev_pre,    last_vocab)
    prev_fut_ids = _encode_action_ids(action_tokenizer, prev_future, last_vocab)

    cur_tok = tokenizer(
        COMMAND_TEXT[int(np.argmax(cur_cmd))] + cur_img_prompt,
        padding=False, return_token_type_ids=False, return_tensors="pt",
    )
    prev_prefix = tokenizer.bos_token
    if text_notice and text_notice.strip():
        prev_prefix = prev_prefix + " " + " ".join(text_notice.strip().split()) + " "
    prev_tok = tokenizer(
        prev_prefix
        + COMMAND_TEXT[int(np.argmax(prev_cmd))] + prev_img_prompt,
        padding=False, return_token_type_ids=False, return_tensors="pt",
    )

    cur_ids = torch.cat([
        cur_tok["input_ids"][0],
        torch.tensor(cur_act_ids, dtype=torch.long),
        torch.tensor([tokenizer.encode(tokenizer.boa_token)[0]], dtype=torch.long),
    ])
    cur_mask = torch.cat([
        cur_tok["attention_mask"][0],
        torch.ones(len(cur_act_ids) + 1, dtype=torch.long),
    ])

    prev_ids = torch.cat([
        prev_tok["input_ids"][0],
        torch.tensor(prev_act_ids, dtype=torch.long),
        _wrap_action_sequence(tokenizer, prev_fut_ids),
    ])
    prev_mask = torch.cat([
        prev_tok["attention_mask"][0],
        torch.ones(len(prev_act_ids) + len(prev_fut_ids) + 2, dtype=torch.long),
    ])

    full_ids  = torch.cat([prev_ids, cur_ids])
    full_mask = torch.cat([prev_mask, cur_mask])

    padded = tokenizer.pad(
        {"input_ids": full_ids, "attention_mask": full_mask},
        padding="max_length", return_tensors="pt",
    )
    return (
        padded["input_ids"],
        padded["attention_mask"],
        torch.from_numpy(cur_pre)[None],
        torch.from_numpy(cur_cmd)[None],
    )


# ── Trajectory conversion ─────────────────────────────────────────────────────

def _convert_relative_to_absolute(rel):
    """Numpy: relative (dx,dy,dyaw) → absolute (x,y,yaw)."""
    out = np.zeros_like(rel, dtype=np.float32)
    x = y = yaw = 0.0
    for i, (dx, dy, dyaw) in enumerate(rel):
        gx = np.cos(yaw) * dx - np.sin(yaw) * dy
        gy = np.sin(yaw) * dx + np.cos(yaw) * dy
        x += gx
        y += gy
        yaw = (yaw + dyaw + np.pi) % (2 * np.pi) - np.pi
        out[i] = [x, y, yaw]
    return out


def _differentiable_rel_to_abs(rel: torch.Tensor) -> torch.Tensor:
    """Tensor version of ``_convert_relative_to_absolute`` (differentiable)."""
    T = rel.shape[0]
    poses = []
    x   = torch.zeros(1, device=rel.device, dtype=rel.dtype)
    y   = torch.zeros(1, device=rel.device, dtype=rel.dtype)
    yaw = torch.zeros(1, device=rel.device, dtype=rel.dtype)
    for t in range(T):
        dx, dy, dyaw = rel[t, 0], rel[t, 1], rel[t, 2]
        gx = torch.cos(yaw) * dx - torch.sin(yaw) * dy
        gy = torch.sin(yaw) * dx + torch.cos(yaw) * dy
        x   = x + gx
        y   = y + gy
        yaw = yaw + dyaw
        poses.append(torch.cat([x, y, yaw]))
    return torch.stack(poses, dim=0)


# ─────────────────────────────────────────────────────────────────────────────
#  Monkey-patch: Emu3Pi0.sample_actions with suffix_embeds support.
# ─────────────────────────────────────────────────────────────────────────────

def patch_emu3pi0_sample_actions(model, visual_token_id_set=None):
    """
    Monkey-patch Emu3Pi0.sample_actions to support learnable suffix embeddings
    using a memory-efficient KV-cache approach.

    Splice behaviour:
      * If ``visual_token_id_set`` is provided (the backbone's VQ vocab), the
        suffix is inserted **right after the last visual token** in each
        sample — matching the "append_after_visual" convention used by
        Stage 1 / Stage 2 representation extraction (``prompt_injection_mode``
        on ``DriveVLABackbone``).  This keeps one injection position across
        the full CLAP pipeline so PA/PB see the same attention context in
        training and in the planning forward.
      * If no visual-id set is supplied, the suffix is **prepended**.
    """
    from transformers.modeling_attn_mask_utils import (
        _prepare_4d_causal_attention_mask,
    )

    # Cache a tensor version of the vocab set so we avoid rebuilding it
    # on every forward.  Populated lazily on first use (device-dependent).
    _vis_ids_cache: Dict[str, torch.Tensor] = {}

    def _last_visual_positions(input_ids: torch.Tensor) -> torch.Tensor:
        """Return a [B] LongTensor with the last visual-token index per row."""
        dev_key = str(input_ids.device)
        vis_ids = _vis_ids_cache.get(dev_key)
        if vis_ids is None:
            vis_ids = torch.tensor(
                sorted(visual_token_id_set),
                device=input_ids.device, dtype=input_ids.dtype,
            )
            _vis_ids_cache[dev_key] = vis_ids
        is_vis = torch.isin(input_ids, vis_ids)                      # [B, L]
        if not bool(is_vis.any()):
            return torch.full(
                (input_ids.shape[0],), -1,
                device=input_ids.device, dtype=torch.long,
            )
        # last_index = L - 1 - argmax(flip(mask)) when a match exists
        L = input_ids.shape[1]
        flipped = is_vis.flip(1).long()
        return L - 1 - torch.argmax(flipped, dim=1)                  # [B]

    def patched_sample_actions(
        self,
        input_ids,
        pre_action,
        cmd,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        num_inference_steps=None,
        action_frames=None,
        action_dim=None,
        suffix_embeds=None,
    ):
        from emu3.mllm.modeling_emu3 import apply_rotary_pos_emb  # type: ignore

        _num_inference_steps = (
            num_inference_steps if num_inference_steps is not None
            else self.action_sample_steps
        )
        _action_frames = (
            action_frames if action_frames is not None else self.action_frames
        )
        _action_dim = (
            action_dim if action_dim is not None
            else getattr(
                self.action_config, "action_dim",
                getattr(self.config, "action_dim", 3),
            )
        )

        batch_size = (
            input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        )
        device = (
            input_ids.device if input_ids is not None else inputs_embeds.device
        )

        if inputs_embeds is None:
            vlm_initial_hidden_states = self.vlm.model.embed_tokens(input_ids)
        else:
            vlm_initial_hidden_states = inputs_embeds

        # Layer at which the suffix enters the VLM (0 = input embeddings).
        # For L > 0 the suffix slots hold zeros and are masked out of every
        # attention (VLM and action expert) in layers < L; at the input of
        # layer L their hidden states are replaced by the suffix.
        inject_layer = getattr(self, "_clap_inject_layer", 0) if suffix_embeds is not None else 0
        attention_mask_pre = None
        if suffix_embeds is not None:
            k = suffix_embeds.shape[1]
            suffix = suffix_embeds.to(
                dtype=vlm_initial_hidden_states.dtype, device=device,
            )
            if suffix.shape[0] != batch_size:
                suffix = suffix.expand(batch_size, -1, -1)
            deep_suffix = suffix
            if inject_layer > 0:
                suffix = torch.zeros_like(suffix)
                if attention_mask is None:
                    attention_mask = torch.ones(
                        batch_size, vlm_initial_hidden_states.shape[1],
                        dtype=torch.long, device=device,
                    )

            # Decide splice position: prefer "after last visual token" (matches
            # Stage 1 / Stage 2 representation extraction); fall back to prepend
            # if we don't know where visual tokens live.
            splice_pos = 0
            if visual_token_id_set and input_ids is not None:
                last_vis = _last_visual_positions(input_ids)          # [B]
                if batch_size > 1 and not bool(
                    torch.all(last_vis == last_vis[0])
                ):
                    raise RuntimeError(
                        "patched_sample_actions: batched inputs with different "
                        "last-visual positions are not supported — pass "
                        "batch_size=1 or pad inputs to identical visual layout."
                    )
                lv = int(last_vis[0].item())
                if lv >= 0:
                    splice_pos = lv + 1

            if splice_pos == 0:
                vlm_initial_hidden_states = torch.cat(
                    [suffix, vlm_initial_hidden_states], dim=1,
                )
            else:
                vlm_initial_hidden_states = torch.cat(
                    [
                        vlm_initial_hidden_states[:, :splice_pos, :],
                        suffix,
                        vlm_initial_hidden_states[:, splice_pos:, :],
                    ],
                    dim=1,
                )

            pad_id = getattr(self.config, "pad_token_id", 0)
            pad_ids = torch.full(
                (batch_size, k), pad_id, dtype=torch.long, device=device,
            )
            if splice_pos == 0:
                input_ids = torch.cat([pad_ids, input_ids], dim=1)
            else:
                input_ids = torch.cat(
                    [input_ids[:, :splice_pos], pad_ids, input_ids[:, splice_pos:]],
                    dim=1,
                )

            if attention_mask is not None:
                def _with_suffix(fill):
                    m = torch.full(
                        (batch_size, k), fill, dtype=attention_mask.dtype, device=device,
                    )
                    return torch.cat(
                        [attention_mask[:, :splice_pos], m, attention_mask[:, splice_pos:]],
                        dim=1,
                    )
                if inject_layer > 0:
                    attention_mask_pre = _with_suffix(0)
                attention_mask = _with_suffix(1)
            position_ids = None

        vlm_seq_len = vlm_initial_hidden_states.shape[1]
        vlm_position_ids = position_ids
        if (suffix_embeds is not None and splice_pos > 0
                and getattr(self, "_clap_keep_positions", False)):
            # Original tokens keep their un-prompted positions; the suffix
            # shares the last visual token's position, so inserting it does
            # not shift the instruction / BOA tokens the action expert reads.
            orig = torch.arange(vlm_seq_len - k, device=device, dtype=torch.long)
            vlm_position_ids = torch.cat(
                [orig[:splice_pos],
                 torch.full((k,), splice_pos - 1, device=device, dtype=torch.long),
                 orig[splice_pos:]],
            ).unsqueeze(0).expand(batch_size, -1)
        if vlm_position_ids is None:
            vlm_position_ids = (
                torch.arange(vlm_seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        vlm_k_rope_cache = []
        vlm_v_cache      = []
        current_vlm_h    = vlm_initial_hidden_states
        _num_heads       = self.vlm.model.layers[0].self_attn.num_heads
        _head_dim        = self.vlm.model.layers[0].self_attn.head_dim
        _num_kv_heads    = self.vlm.model.layers[0].self_attn.num_key_value_heads

        vlm_attn_mask_4d = _prepare_4d_causal_attention_mask(
            attention_mask, (batch_size, vlm_seq_len),
            vlm_initial_hidden_states, 0,
        )
        vlm_attn_mask_4d_pre = vlm_attn_mask_4d
        if attention_mask_pre is not None:
            vlm_attn_mask_4d_pre = _prepare_4d_causal_attention_mask(
                attention_mask_pre, (batch_size, vlm_seq_len),
                vlm_initial_hidden_states, 0,
            )

        for layer_idx_vlm, vlm_layer in enumerate(self.vlm.model.layers):
            if attention_mask_pre is not None and layer_idx_vlm == inject_layer:
                current_vlm_h = torch.cat(
                    [
                        current_vlm_h[:, :splice_pos],
                        deep_suffix.to(current_vlm_h.dtype),
                        current_vlm_h[:, splice_pos + k:],
                    ],
                    dim=1,
                )
            normed_h = vlm_layer.input_layernorm(current_vlm_h)
            k_vlm = (
                vlm_layer.self_attn.k_proj(normed_h)
                .view(batch_size, vlm_seq_len, _num_kv_heads, _head_dim)
                .transpose(1, 2)
            )
            v_vlm = (
                vlm_layer.self_attn.v_proj(normed_h)
                .view(batch_size, vlm_seq_len, _num_kv_heads, _head_dim)
                .transpose(1, 2)
            )
            q_vlm = (
                vlm_layer.self_attn.q_proj(normed_h)
                .view(batch_size, vlm_seq_len, _num_heads, _head_dim)
                .transpose(1, 2)
            )
            cos, sin = vlm_layer.self_attn.rotary_emb(v_vlm, seq_len=vlm_seq_len)
            _, k_vlm_rope = apply_rotary_pos_emb(
                q_vlm, k_vlm, cos, sin, vlm_position_ids, unsqueeze_dim=1,
            )
            vlm_k_rope_cache.append(k_vlm_rope)
            vlm_v_cache.append(v_vlm)

            layer_out = vlm_layer(
                current_vlm_h,
                attention_mask=(vlm_attn_mask_4d_pre if layer_idx_vlm < inject_layer
                                else vlm_attn_mask_4d),
                position_ids=vlm_position_ids,
            )
            current_vlm_h = layer_out[0]

        z = torch.randn(
            batch_size, _action_frames, _action_dim,
            device=device, dtype=vlm_initial_hidden_states.dtype,
        )
        state_input           = torch.cat([pre_action.view(batch_size, -1), cmd], dim=1)
        state_token_embedding = self.state_projector(state_input).unsqueeze(1)
        action_seq_len        = 1 + _action_frames

        combined_mask_4d = self.create_causal_style_attention_mask(
            vlm_seq_len, action_seq_len, attention_mask,
            input_ids, batch_size, device,
            vlm_initial_hidden_states.dtype,
        )
        action_attn_mask = combined_mask_4d[:, :, vlm_seq_len:, :]
        action_attn_mask_pre = action_attn_mask
        if attention_mask_pre is not None:
            action_attn_mask_pre = self.create_causal_style_attention_mask(
                vlm_seq_len, action_seq_len, attention_mask_pre,
                input_ids, batch_size, device,
                vlm_initial_hidden_states.dtype,
            )[:, :, vlm_seq_len:, :]

        dt        = -1.0 / _num_inference_steps
        dt_tensor = torch.tensor(
            dt, dtype=vlm_initial_hidden_states.dtype, device=device,
        )
        current_time = torch.tensor(
            1.0, dtype=vlm_initial_hidden_states.dtype, device=device,
        )

        while current_time >= -dt / 2:
            t_tensor         = current_time.expand(batch_size).to(z.dtype)
            tau_emb          = self.tau_emb(t_tensor).to(z.dtype)
            tau_emb_expanded = tau_emb.unsqueeze(1).expand(-1, _action_frames, -1)

            action_h_no_state = self.action_projector(z, tau_emb_expanded)
            current_action_h  = torch.cat(
                [state_token_embedding.clone(), action_h_no_state], dim=1,
            )
            for layer_idx in range(len(self.shared_layers)):
                current_action_h = self.shared_layers[layer_idx].forward_with_cache(
                    current_action_h,
                    action_attention_mask=(action_attn_mask_pre if layer_idx < inject_layer
                                           else action_attn_mask),
                    vlm_seq_len=vlm_seq_len,
                    action_seq_len=action_seq_len,
                    batch_size=batch_size,
                    vlm_k_rope_cached=vlm_k_rope_cache[layer_idx],
                    vlm_v_cached=vlm_v_cache[layer_idx],
                )
            final_action_h = self.action_expert.norm(current_action_h)
            velo_t_pred    = self.action_decoder(
                final_action_h[:, 1:, :], tau_emb_expanded,
            )
            z = z + dt * velo_t_pred
            current_time += dt_tensor

        return z

    model.sample_actions = types.MethodType(patched_sample_actions, model)


# ─────────────────────────────────────────────────────────────────────────────
#  DriveVLABackbone — BackboneBase implementation.
# ─────────────────────────────────────────────────────────────────────────────


class _DriveVLAAgentFacade:
    """
    Duck-typed shim exposing the subset of ``ReCogDriveAgent`` that CLAP's
    legacy planning paths call (``eval_ade``, ``run_baseline``,
    ``stage2_trainer``).  Routes every ``forward(feat, tgt, None, suffix)``
    invocation through ``backbone.compute_planning_ade`` and returns a
    pred-dict with the same keys as ReCogDrive (``pred_traj`` shape
    ``[1, T, 3]`` — x, y, heading — matching ``compute_combined_loss``).
    """

    def __init__(self, backbone: "DriveVLABackbone"):
        self._backbone = backbone

    def forward(self, feature, target, _unused_reg=None, suffix_embeds=None,
                text_notice=None, **_):
        ade, pred_xyh = self._backbone.compute_planning_ade(
            feature, target, suffix_embeds,
        )
        # pred_xyh : [T, 3]  →  [1, T, 3] to match ReCogDrive's batch layout
        return {
            "pred_traj": pred_xyh.unsqueeze(0),
            "ade":       ade,
        }

    def train(self):
        return None

    def eval(self):
        return None

    def parameters(self):
        return self._backbone.model.parameters()


class DriveVLABackbone(BackboneBase):
    """DriveVLA (Emu3-Pi0) backbone wrapper for CLAP."""

    def __init__(
        self,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        num_inference_steps: int = 10,
        emu_hub: Optional[str] = None,
        vlm_model_path: Optional[str] = None,
        vision_tokenizer_path: Optional[str] = None,
        action_tokenizer_path: Optional[str] = None,
        norm_stats_path: Optional[str] = None,
        # Accepted for parity with ReCogDriveBackbone; ignored for DriveVLA:
        vlm_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        load_agent: bool = True,   # DriveVLA always loads its own model
    ):
        self._device              = device
        self._dtype_name          = dtype
        self._dtype               = _get_torch_dtype(dtype)
        self._num_inference_steps = num_inference_steps

        # ── DriveVLA path setup ──────────────────────────────────────────
        # Ensure the DriveVLA / Emu3 Python packages are importable.
        for p in [
            str(_DRIVEVLA_ROOT),
            str(_DRIVEVLA_ROOT / "reference" / "Emu3"),
            str(_DRIVEVLA_REPO_ROOT),
        ]:
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            from inference.vla.config import setup_paths_early  # type: ignore
            setup_paths_early()
        except Exception:
            # Optional DriveVLA-W0 helper; if DriveVLA-W0 is missing, the
            # emu3 import below raises a clearer error.
            pass

        from emu3.mllm import Emu3Pi0, Emu3Pi0Config, Emu3Tokenizer  # type: ignore
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        emu_hub_p        = Path(emu_hub                or DEFAULT_EMU_HUB)
        vlm_model_p      = Path(vlm_model_path         or DEFAULT_VLM_MODEL_PATH)
        vision_tokp      = Path(vision_tokenizer_path  or DEFAULT_VISION_TOKENIZER_PATH)
        action_tokp      = Path(action_tokenizer_path  or DEFAULT_ACTION_TOKENIZER_PATH)
        norm_stats_p     = Path(norm_stats_path        or DEFAULT_NORM_STATS_PATH)

        # ── Norm stats ────────────────────────────────────────────────────
        norm_cfg = json.load(open(norm_stats_p))
        self._action_low_np  = np.asarray(
            norm_cfg["norm_stats"]["libero"]["q01"], dtype=np.float32,
        )
        self._action_high_np = np.asarray(
            norm_cfg["norm_stats"]["libero"]["q99"], dtype=np.float32,
        )
        self._action_low  = torch.tensor(self._action_low_np,  dtype=self._dtype, device=device)
        self._action_high = torch.tensor(self._action_high_np, dtype=self._dtype, device=device)

        # ── Tokenizers ────────────────────────────────────────────────────
        self._tokenizer = Emu3Tokenizer.from_pretrained(
            str(vlm_model_p), model_max_length=1400,
            padding_side="right", use_fast=False,
        )
        self._action_tokenizer = AutoProcessor.from_pretrained(
            str(action_tokp), trust_remote_code=True,
        )

        # ── Vision encoder ────────────────────────────────────────────────
        self._vision_model = AutoModel.from_pretrained(
            str(vision_tokp), trust_remote_code=True,
        ).eval().to(device)
        self._vision_processor = AutoImageProcessor.from_pretrained(
            str(vision_tokp), trust_remote_code=True,
        )
        self._vision_processor.min_pixels = IMAGE_MIN_PIXELS

        # ── Main model ────────────────────────────────────────────────────
        cfg = Emu3Pi0Config.from_pretrained(emu_hub_p / "config.json")
        self._model = Emu3Pi0.from_pretrained(
            str(emu_hub_p), config=cfg,
            pretrain_vlm_path=str(vlm_model_p),
            attn_implementation="sdpa",
            torch_dtype=self._dtype,
            trust_remote_code=True,
            device_map=device,
        ).eval()

        # Id of the <|visual token XXXXXX|> entries used to mark CLAP's
        # visual_token_positions.  On Emu3 every VQ token begins with a
        # fixed prefix; we detect them via the vocabulary.  Computed *before*
        # patching sample_actions so the patch can splice the CLAP suffix at
        # the "append_after_visual" position (consistent with Stage 1/2
        # representation extraction — see prompt_injection_mode below).
        self._visual_token_id_set = self._collect_visual_token_ids()

        patch_emu3pi0_sample_actions(
            self._model, visual_token_id_set=self._visual_token_id_set
        )

        for p in self._model.parameters():
            p.requires_grad_(False)

        # Duck-typed ReCogDriveAgent shim for legacy planning paths.
        self._agent = _DriveVLAAgentFacade(self)

        print(
            f"[DriveVLABackbone] Loaded on {device}, dtype={dtype}, "
            f"hidden_size={self.d_llm}, visual_tokens={len(self._visual_token_id_set)}"
        )

    # ── Legacy `.agent` accessor — routes through compute_planning_ade ────────
    @property
    def agent(self):
        return self._agent

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _collect_visual_token_ids(self) -> set:
        """Return the vocabulary IDs corresponding to ``<|visual token …|>``.

        Emu3's tokenizer stores visual codes as added special tokens; the
        raw ``get_vocab()`` may return byte-level BPE keys that don't match
        the plain string prefix.  We first try ``added_tokens_decoder``
        (cleanest for special tokens), then fall back to vocab scanning,
        then to direct probing with ``convert_tokens_to_ids``.
        """
        ids: set = set()

        # Method 1 — added_tokens_decoder (HF tokenizer special token table).
        added = getattr(self._tokenizer, "added_tokens_decoder", None)
        if added:
            for tid, tok in added.items():
                name = tok.content if hasattr(tok, "content") else str(tok)
                if name.startswith("<|visual token"):
                    ids.add(int(tid))
            if ids:
                return ids

        # Method 2 — get_vocab() scan, decoding any byte-level keys.
        vocab = getattr(self._tokenizer, "get_vocab", None)
        if vocab is not None:
            for tok, tid in vocab().items():
                if isinstance(tok, bytes):
                    try:
                        tok = tok.decode("utf-8", errors="strict")
                    except UnicodeDecodeError:
                        continue
                if tok.startswith("<|visual token"):
                    ids.add(int(tid))
            if ids:
                return ids

        # Method 3 — direct probe (Emu3 VQ codebook is consecutive in vocab).
        tokenizer = self._tokenizer
        unk = getattr(tokenizer, "unk_token_id", None)
        for i in range(131072):
            tok_str = VISUAL_TOKEN_PATTERN.format(token_id=i)
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if tid is None or (unk is not None and tid == unk):
                if i > 0:
                    break
                continue
            ids.add(int(tid))
        return ids

    # ── BackboneBase properties ───────────────────────────────────────────────

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def d_llm(self) -> int:
        return int(self._model.config.hidden_size)

    @property
    def model_dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> str:
        return self._device

    @property
    def prompt_injection_mode(self) -> PromptInjectionMode:
        # Inject Prompt A (+ Prompt B) right after the last visual (VQ) token
        # in BOTH the representation path (Stage 1 / Stage 2 extractor) AND
        # the planning path (``sample_actions`` via monkey-patch — see
        # ``patch_emu3pi0_sample_actions``).  The Emu3 Action Expert's
        # causal-style mask admits every VLM position before the second BOA
        # token, so a post-visual splice sits squarely within the visible
        # region while preserving Stage 1's attention-context assumption
        # (PA can attend to every visual token).  Keeping the two paths in
        # sync is required for the contrastively-learned PA to transfer to
        # the planner — a mismatch degrades CLAP + baseline ADE.
        return "append_after_visual"

    # ── Stage-1 representation pipeline ───────────────────────────────────────

    def _build_inputs_for_token(
        self, agent_input, text_notice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Tokenise an AgentInput for Stage-1 / Stage-2 representation extraction."""
        input_ids, attn_mask, pre_action, cmd = _build_vlm_inputs(
            self._tokenizer,
            self._action_tokenizer,
            agent_input,
            self._vision_model,
            self._vision_processor,
            self._action_low_np,
            self._action_high_np,
            self._device,
            text_notice=text_notice,
        )
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
            attn_mask = attn_mask.unsqueeze(0)
        return {
            "input_ids":      input_ids.to(self._device),
            "attention_mask": attn_mask.to(self._device),
            "pre_action":     pre_action.to(device=self._device, dtype=self._dtype),
            "cmd":            cmd.to(device=self._device, dtype=self._dtype),
        }

    def prepare_input(self, img_path: str, device: str) -> Dict[str, Any]:
        """
        Tokenise one front-camera image.  ``img_path`` is ignored for DriveVLA —
        the frame's AgentInput is reconstructed from the NavSim scene via the
        data-utils cache attached in ``build_features_targets``.  For the
        Stage-1 standalone path (no features pre-built), a scene loader is
        invoked on-demand — see ``_resolve_agent_input_from_path``.
        """
        agent_input = self._resolve_agent_input_from_path(img_path)
        feats = self._build_inputs_for_token(agent_input)

        input_ids   = feats["input_ids"]
        vis_ids_set = self._visual_token_id_set

        # Identify visual-token positions (VQ codes).
        if vis_ids_set:
            vis_mask = torch.zeros_like(input_ids[0], dtype=torch.bool)
            flat_ids = input_ids[0].tolist()
            for i, tid in enumerate(flat_ids):
                if tid in vis_ids_set:
                    vis_mask[i] = True
            visual_positions = vis_mask.nonzero(as_tuple=True)[0]
        else:
            # Fallback: no visual-position info (prepend pooling still works).
            visual_positions = torch.empty(0, dtype=torch.long, device=device)

        feats["visual_token_positions"] = visual_positions.to(device)
        return feats

    def inject_visual_features(
        self, prepared: Dict[str, Any], device: str,
    ) -> torch.Tensor:
        """Embed input_ids.  VQ codes live in vocab, so no further injection."""
        embed_fn = self._model.vlm.model.embed_tokens
        input_embeds = embed_fn(prepared["input_ids"]).clone()
        return input_embeds

    def forward_lm_to_layer(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        extract_layer: int,
    ) -> torch.Tensor:
        """Run the Emu3 VLM up to ``extract_layer`` and return its hidden states."""
        captured: Dict[str, torch.Tensor] = {}

        class _StopAtLayer(Exception):
            pass

        def _capture(module, inp, output):
            # Emu3 decoder layer returns a tuple whose [0] is hidden_states.
            captured["hidden"] = output[0] if isinstance(output, tuple) else output
            raise _StopAtLayer()

        layer_mod = self._model.vlm.model.layers[extract_layer]
        hook = layer_mod.register_forward_hook(_capture)
        try:
            self._model.vlm.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
            )
        except _StopAtLayer:
            pass
        finally:
            hook.remove()

        return captured["hidden"]

    # ── Stage-2 / baseline planning pipeline ──────────────────────────────────

    _scene_loader = None
    _token_to_agent_input: Dict[str, Any] = {}

    def _resolve_agent_input_from_path(self, img_path: str):
        """
        Best-effort reverse lookup: given an image path returned by the
        NavSim Dataset, fetch the corresponding AgentInput from our cache.

        The cache is populated by ``build_features_targets``.  If a path is
        not in the cache, we fall back to loading a minimal scene from disk
        using the token embedded in the file name (``{token}_cam0.jpg``).
        """
        if img_path in self._token_to_agent_input:
            return self._token_to_agent_input[img_path]
        raise RuntimeError(
            f"DriveVLA: no cached AgentInput for image path {img_path}. "
            "Stage 1 standalone flow is not yet supported on DriveVLA — "
            "run Stage 1 through comprehensive_eval.py so build_features_targets "
            "populates the cache first."
        )

    def build_features_targets(
        self, tokens: List[str], data_root: str, data_split: str,
        text_notice: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        """
        Load AgentInput + scene for each token, pre-compute VLM inputs, and
        populate the img_path → AgentInput cache used by ``prepare_input``.
        """
        from navsim.common.dataloader import SceneLoader, SceneFilter
        from navsim.common.dataclasses import SensorConfig
        from clap.dataset import resolve_image_paths

        # DriveVLA needs 6 history frames to form 5 relative steps, and loads
        # the front camera at frames 3 and 5 (cur_idx and prev_idx), as
        # _build_vlm_inputs expects (cameras[prev_idx] would be None otherwise).
        sensor_config = SensorConfig(
            cam_f0=[3, 5], cam_l0=False, cam_l1=False, cam_l2=False,
            cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False,
            lidar_pc=False,
        )
        root = Path(data_root)
        sl = SceneLoader(
            sensor_blobs_path=root / "sensor_blobs" / data_split,
            data_path=root / "navsim_logs" / data_split,
            scene_filter=SceneFilter(
                tokens=tokens, num_history_frames=6, num_future_frames=10,
                frame_interval=1, has_route=True,
            ),
            sensor_config=sensor_config,
            load_image_path=False,
        )

        # Resolve Stage-1-facing image paths (single frame loader with
        # load_image_path=True). We cache AgentInput under these strings so
        # that ``prepare_input(img_path)`` — which receives paths from
        # dataset.FrameRecord — finds our fully-loaded AgentInput.
        path_map = resolve_image_paths(tokens, data_root, data_split)

        features: List[Dict[str, Any]] = []
        targets:  List[Dict[str, Any]] = []
        ordered:  List[str] = []

        for tok in tokens:
            try:
                agent_input = sl.get_agent_input_from_token(tok)
                scene       = sl.get_scene_from_token(tok)
            except Exception as exc:
                print(f"  [DriveVLA] skip {tok}: {exc}")
                continue

            feat = self._build_inputs_for_token(agent_input, text_notice=text_notice)

            gt_traj = scene.get_future_trajectory()
            gt_abs  = np.array(gt_traj.poses[:FUTURE_STEPS], dtype=np.float32)
            gt_abs_tensor = torch.tensor(
                gt_abs, dtype=torch.float32, device=self._device,
            )
            tgt = {
                "gt_abs":     gt_abs,
                "trajectory": gt_abs_tensor.unsqueeze(0),
            }

            # Cache under both token and the Stage-1-facing image path.
            self._token_to_agent_input[tok] = agent_input
            img_path_str = path_map.get(tok)
            if img_path_str:
                self._token_to_agent_input[img_path_str] = agent_input

            features.append(feat)
            targets.append(tgt)
            ordered.append(tok)

        return features, targets, ordered

    def compute_planning_ade(
        self,
        feature: Dict[str, Any],
        target:  Dict[str, Any],
        suffix_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Emu3 sample_actions with (optional) suffix, compute differentiable ADE."""
        _set_seed(42)

        pred_norm = self._model.sample_actions(
            input_ids=feature["input_ids"],
            attention_mask=feature["attention_mask"],
            pre_action=feature["pre_action"],
            cmd=feature["cmd"],
            num_inference_steps=self._num_inference_steps,
            action_frames=FUTURE_STEPS,
            action_dim=ACTION_DIM,
            suffix_embeds=suffix_embeds,
        )
        # pred_norm : [1, 8, 3]

        pred_denorm = _denormalize_actions_tensor(
            pred_norm.squeeze(0), self._action_low, self._action_high,
        )
        abs_pred = _differentiable_rel_to_abs(pred_denorm)

        if isinstance(target.get("gt_abs"), np.ndarray):
            gt_xy = torch.tensor(
                target["gt_abs"][:, :2],
                dtype=torch.float32, device=pred_norm.device,
            )
        else:
            gt_xy = target["trajectory"].squeeze(0)[:, :2].to(
                dtype=torch.float32, device=pred_norm.device,
            )

        ade = torch.norm(abs_pred[:, :2] - gt_xy, dim=-1).mean()
        return ade, abs_pred
