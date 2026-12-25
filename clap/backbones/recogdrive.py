"""
recogdrive.py — ReCogDrive (InternVL-2.5 + Qwen2) adapter for the CLAP
``BackboneBase`` interface.

This adapter is a thin wrapper around the pre-existing
``navsim.agents.recogdrive.recogdrive_backbone.RecogDriveBackbone`` and
``navsim.agents.recogdrive.recogdrive_agent.ReCogDriveAgent``.  The
behaviour of every call is identical to the unrefactored CLAP code;
this module only moves the code into one place so the rest of CLAP can
call through a stable interface.

Two construction modes:
  * ``load_agent=False`` — Stage-1-only: instantiate the VLM backbone
    (cheap, no diffusion planner).  ``compute_planning_ade`` raises.
  * ``load_agent=True``  — Full pipeline: instantiate the
    ``ReCogDriveAgent`` (includes diffusion planner) and patch its
    forward method to accept ``inputs_embeds``.  ``self.backbone`` is
    set to ``agent.backbone``.

CLAP entry points that run only Stage 1 (``train.py``) use the former;
scripts that also run Stage 2 / baseline (``stage2_train.py``,
``comprehensive_eval.py``) use the latter.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .base import BackboneBase, PromptInjectionMode


# ── Constants (mirror navsim.agents.recogdrive.recogdrive_backbone) ───────────
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN   = "<img>"
IMG_END_TOKEN     = "</img>"


# Default model paths (identical to comprehensive_eval.py defaults)
_DEFAULT_VLM_PATH = (
    "checkpoints/ReCogDrive_VLM_2B/ReCogDrive_VLM_2B"
)
_DEFAULT_CHECKPOINT = (
    "checkpoints/Diffusion_Planner_2B/"
    "Diffusion_Planner_2B/Diffusion_Planner_For_2B.ckpt"
)


class ReCogDriveBackbone(BackboneBase):
    """ReCogDrive (InternVL-2.5 + Qwen2 + DiT) backbone for CLAP."""

    def __init__(
        self,
        vlm_path: str = _DEFAULT_VLM_PATH,
        checkpoint_path: str = _DEFAULT_CHECKPOINT,
        device: str = "cuda:0",
        load_agent: bool = True,
        vlm_size: str = "small",
        vlm_type: str = "internvl",
        cam_type: str = "single",
        dit_type: str = "small",
        sampling_method: str = "ddim",
    ):
        self._device      = device
        self._vlm_path    = vlm_path
        self._checkpoint  = checkpoint_path
        self._load_agent  = load_agent

        # Rain-augmentation: when set, tokens ending with ``__rain`` in
        # build_features_targets are interpreted as "the base token's
        # scene + a rain-edited cam_f0 current frame".  See
        # ``set_rain_edit_dir`` and ``_apply_rain_substitution`` (mirrors
        # the alpamayo backbone's hooks).  Split-aware:
        #   trainval rain edits at <root>/roadblock_<rb>/rain/resized/
        #   test rain edits     at <root>/test/roadblock_<rb>/rain/resized/
        self._rain_edit_root: Optional[Path] = None
        self._rain_edit_rb_id: Optional[str] = None

        if load_agent:
            # Instantiate the full ReCogDrive agent (VLM + diffusion planner).
            from navsim.agents.recogdrive.recogdrive_agent import ReCogDriveAgent
            from nuplan.planning.simulation.trajectory.trajectory_sampling import (
                TrajectorySampling,
            )

            self.agent = ReCogDriveAgent(
                trajectory_sampling=TrajectorySampling(
                    time_horizon=4.0, interval_length=0.5,
                ),
                vlm_path=vlm_path,
                checkpoint_path=checkpoint_path,
                cam_type=cam_type,
                vlm_type=vlm_type,
                dit_type=dit_type,
                sampling_method=sampling_method,
                cache_mode=False,
                cache_hidden_state=False,
                vlm_size=vlm_size,
            )
            self.agent.initialize()
            self._backbone = self.agent.backbone

            # Freeze everything: only the suffix (Prompt A / B) is trained.
            for p in self.agent.parameters():
                p.requires_grad_(False)
            self.agent.eval()
        else:
            # Stage-1-only: raw VLM backbone, no planner.
            from navsim.agents.recogdrive.recogdrive_backbone import (
                RecogDriveBackbone as _NavsimBackbone,
            )

            self.agent = None
            self._backbone = _NavsimBackbone(
                model_type=vlm_type,
                checkpoint_path=vlm_path,
                device=device,
            )
            for p in self._backbone.model.parameters():
                p.requires_grad_(False)

    # ── Deferred: monkey-patch the InternVL forward to accept inputs_embeds.
    #    Called automatically the first time it is needed (see
    #    ``forward_lm_to_layer``) or explicitly via prepare_for_training().
    _patched: bool = False

    def prepare_for_training(self) -> None:
        """Monkey-patch the InternVL forward and return."""
        self._ensure_patched()

    def _ensure_patched(self) -> None:
        if self._patched or self.agent is None:
            # Note: the Stage-1-only path doesn't need the inputs_embeds
            # patch because forward_lm_to_layer calls the language_model
            # directly with inputs_embeds (which works natively).
            self._patched = True
            return

        # Make ``helper.py`` at project root importable — it lives in repo root.
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from helper import patch_internvl_forward  # type: ignore

        patch_internvl_forward(self.agent.backbone.model)
        self._patched = True

    # ── BackboneBase properties ───────────────────────────────────────────────

    @property
    def model(self) -> nn.Module:
        return self._backbone.model

    @property
    def tokenizer(self) -> Any:
        return self._backbone.tokenizer

    @property
    def d_llm(self) -> int:
        return self._backbone.model.language_model.config.hidden_size

    @property
    def model_dtype(self) -> torch.dtype:
        return self._backbone.model.language_model.dtype

    @property
    def device(self) -> str:
        return self._device

    @property
    def prompt_injection_mode(self) -> PromptInjectionMode:
        return "append_after_visual"

    # ── Stage-1 representation pipeline ───────────────────────────────────────

    def prepare_input(self, img_path: str, device: str) -> Dict[str, Any]:
        """Tokenise the CLAP query + front-camera image for InternVL."""
        # Make navsim's internvl utils importable.
        utils_path = str(
            Path(__file__).resolve().parents[2]
            / "navsim" / "agents" / "recogdrive" / "utils"
        )
        if utils_path not in sys.path:
            sys.path.insert(0, utils_path)
        from internvl_preprocess import load_image  # type: ignore
        from conversation import get_conv_template  # type: ignore
        from navsim.agents.recogdrive.recogdrive_backbone import system_message

        from clap.nuscenes_benchmark import is_nuscenes_token, recogdrive_agent_input
        if is_nuscenes_token(img_path):  # dataset.py passes nuScenes tokens through
            img_path = str(recogdrive_agent_input(img_path).cameras[-1].cam_f0.image)

        pixel_values = load_image(img_path).to(device).to(torch.bfloat16)
        num_patches  = pixel_values.shape[0]
        num_img_tok  = self._backbone.num_image_token

        question = (
            "<image>\n"
            "As an autonomous driving system, analyze the front camera view "
            "and identify any unusual or safety-critical elements in the scene."
        )
        image_tokens = (
            IMG_START_TOKEN
            + IMG_CONTEXT_TOKEN * num_img_tok * num_patches
            + IMG_END_TOKEN
        )
        template = get_conv_template("internvl2_5")
        template.system_message = system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt().replace("<image>", image_tokens, 1)

        tokenizer = self.tokenizer
        tokenizer.padding_side = "left"
        enc = tokenizer([query], return_tensors="pt")
        input_ids      = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        img_ctx_mask  = (input_ids[0] == self._backbone.img_context_token_id)
        visual_positions = img_ctx_mask.nonzero(as_tuple=True)[0]
        if len(visual_positions) == 0:
            raise RuntimeError(
                f"No <IMG_CONTEXT> tokens found in tokenised sequence. "
                f"img_context_token_id={self._backbone.img_context_token_id}"
            )

        return {
            "input_ids":              input_ids,
            "attention_mask":         attention_mask,
            "visual_token_positions": visual_positions,
            "pixel_values":           pixel_values,
            "num_patches":            num_patches,
        }

    def inject_visual_features(
        self, prepared: Dict[str, Any], device: str
    ) -> torch.Tensor:
        """Embed input_ids and overwrite <IMG_CONTEXT> slots with ViT features."""
        model       = self._backbone.model
        input_ids   = prepared["input_ids"]
        visual_pos  = prepared["visual_token_positions"]
        pixel_values = prepared["pixel_values"]

        embed_fn     = model.language_model.get_input_embeddings()
        input_embeds = embed_fn(input_ids).clone()   # [1, L, d_llm]

        with torch.no_grad():
            vit_embeds = model.extract_feature(pixel_values)
            vit_flat   = vit_embeds.reshape(-1, vit_embeds.shape[-1])

        input_embeds[0, visual_pos] = vit_flat[: len(visual_pos)].to(
            input_embeds.dtype
        )
        return input_embeds

    def forward_lm_to_layer(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        extract_layer: int,
    ) -> torch.Tensor:
        """Run Qwen2 up to ``extract_layer`` and return its hidden states."""
        captured: Dict[str, torch.Tensor] = {}

        class _StopAtLayer(Exception):
            pass

        def _capture(module, inp, output):
            captured["hidden"] = output[0]   # [1, L, d_llm], in-graph
            raise _StopAtLayer()

        layer_mod = self._backbone.model.language_model.model.layers[extract_layer]
        hook = layer_mod.register_forward_hook(_capture)
        try:
            self._backbone.model.language_model.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
            )
        except _StopAtLayer:
            pass   # expected — forward stopped after the target layer
        finally:
            hook.remove()

        return captured["hidden"]

    # ── Stage-2 / baseline planning pipeline ──────────────────────────────────

    # ── Rain-augmentation hooks (mirror alpamayo) ─────────────────────────────
    RAIN_SUFFIX = "__rain"

    def set_rain_edit_dir(
        self,
        rb_id: str,
        root: str = "navsim_rain_edits",
    ) -> None:
        """Enable runtime cam_f0 substitution for ``__rain`` tokens.
        Stores the parent ``root`` and ``rb_id`` for split-aware lookup
        identical to ``AlpaMayoBackbone.set_rain_edit_dir``.
        """
        root_path = Path(root)
        train_dir = root_path / f"roadblock_{rb_id}" / "rain" / "resized"
        test_dir  = root_path / "test" / f"roadblock_{rb_id}" / "rain" / "resized"
        if not train_dir.is_dir() and not test_dir.is_dir():
            raise FileNotFoundError(
                f"no rain edits for rb {rb_id} under {root_path} "
                f"(checked {train_dir} and {test_dir})"
            )
        self._rain_edit_root  = root_path
        self._rain_edit_rb_id = rb_id
        print(f"[ReCogDriveBackbone] rain-augmentation enabled for rb {rb_id} "
              f"(root={root_path})")
        print(f"  trainval rain dir: {train_dir}  exists={train_dir.is_dir()}")
        print(f"  test     rain dir: {test_dir}   exists={test_dir.is_dir()}")

    def clear_rain_edit_dir(self) -> None:
        self._rain_edit_root  = None
        self._rain_edit_rb_id = None

    def _rain_dir_for_split(self, data_split: str) -> Optional[Path]:
        if self._rain_edit_root is None or self._rain_edit_rb_id is None:
            return None
        rb = self._rain_edit_rb_id
        if data_split == "trainval":
            return self._rain_edit_root / f"roadblock_{rb}" / "rain" / "resized"
        elif data_split == "test":
            return self._rain_edit_root / "test" / f"roadblock_{rb}" / "rain" / "resized"
        else:
            raise ValueError(f"unknown data_split for rain dir: {data_split}")

    def _split_rain_token(self, tok: str):
        if tok.endswith(self.RAIN_SUFFIX):
            return tok[: -len(self.RAIN_SUFFIX)], True
        return tok, False

    def _apply_rain_substitution(
        self, agent_input, base_token: str, data_split: str,
    ) -> None:
        """Mutate ``agent_input`` in place: replace cam_f0 of the CURRENT
        frame (last entry in ``cameras``) with the rain-edited image.

        Recogdrive's SceneLoader uses ``load_image_path=True`` so
        ``cam_obj.image`` is a ``Path`` (the JPG on disk) — the navsim
        feature builder will load + decode it later. In that case we
        just swap the path to point at the rain JPG. If the cam image
        was eagerly loaded into a numpy array (load_image_path=False),
        we decode the rain JPG into the same shape.
        """
        rain_dir = self._rain_dir_for_split(data_split)
        if rain_dir is None:
            raise RuntimeError("rain substitution requested but rain_edit_root is not set")
        rain_path = rain_dir / f"{base_token}_rain.jpg"
        if not rain_path.exists():
            raise FileNotFoundError(f"rain edit missing ({data_split}): {rain_path}")

        cam_obj = agent_input.cameras[-1].cam_f0
        orig = cam_obj.image
        if orig is None:
            raise RuntimeError(
                f"cam_f0 image is None for base token {base_token} — "
                f"cannot rain-substitute"
            )
        # Path mode: just rebind cam_obj.image to the rain JPG path.
        if isinstance(orig, (str, Path)):
            cam_obj.image = rain_path
            return
        # Numpy/PIL mode: decode the rain JPG to match orig shape.
        from PIL import Image as PILImage
        if isinstance(orig, np.ndarray):
            orig_h, orig_w = orig.shape[:2]
        else:
            orig_w, orig_h = orig.size
        rain_pil = PILImage.open(rain_path).convert("RGB")
        if rain_pil.size != (orig_w, orig_h):
            rain_pil = rain_pil.resize((orig_w, orig_h),
                                       resample=PILImage.BILINEAR)
        cam_obj.image = np.array(rain_pil)

    def build_features_targets(
        self, tokens: List[str], data_root: str, data_split: str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        """Load navsim Dataset features/targets for ``tokens`` via the agent.
        When rain-augmentation has been enabled (``set_rain_edit_dir``) and
        the token list contains ``__rain`` suffixes, route through the
        rainaug variant which substitutes cam_f0 before the navsim
        feature builders see it.
        """
        if self.agent is None:
            raise RuntimeError(
                "ReCogDriveBackbone was built with load_agent=False; "
                "Stage 2 / baseline features are not available."
            )
        if self._rain_edit_root is not None and any(
            t.endswith(self.RAIN_SUFFIX) for t in tokens
        ):
            from clap.data_utils import _build_features_rainaug
            return _build_features_rainaug(
                self.agent, tokens, data_root, data_split,
                rain_substitute=lambda ai, base, sp: self._apply_rain_substitution(ai, base, sp),
                split_rain_token=self._split_rain_token,
            )
        from clap.nuscenes_benchmark import is_nuscenes_token
        if tokens and all(is_nuscenes_token(t) for t in tokens):
            return self._build_features_targets_nuscenes(tokens)
        from clap.data_utils import _build_features
        return _build_features(self.agent, tokens, data_root, data_split)

    def _build_features_targets_nuscenes(self, tokens: List[str]):
        """nuScenes keyframes (clap/nuscenes_benchmark.py):
        the agent's feature builder on a NAVSIM-AgentInput look-alike, with
        the 8-point 0.5 s GT as the trajectory target; batched like the
        navsim DataLoader (batch_size=1)."""
        from clap.nuscenes_benchmark import (
            future_trajectory, recogdrive_agent_input,
        )
        builders = self.agent.get_feature_builders()
        feats, tgts, ordered = [], [], []
        print(f"  [ReCogDrive] building features for {len(tokens)} nuScenes tokens…", flush=True)
        for tok in tokens:
            ai = recogdrive_agent_input(tok)
            feat = {}
            for b in builders:
                feat.update(b.compute_features(ai))
            feats.append({k: v.unsqueeze(0).cuda() if isinstance(v, torch.Tensor) else v
                          for k, v in feat.items()})
            tgts.append({"trajectory": torch.tensor(future_trajectory(tok)).unsqueeze(0).cuda()})
            ordered.append(tok)
        return feats, tgts, ordered

    def compute_planning_ade(
        self,
        feature: Dict[str, Any],
        target:  Dict[str, Any],
        suffix_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run ``agent.forward(feat, tgt, None, suffix)`` and compute L2-ADE
        vs the ground-truth trajectory.  Returns (ade_scalar, pred_xy).
        """
        if self.agent is None:
            raise RuntimeError(
                "ReCogDriveBackbone was built with load_agent=False; "
                "compute_planning_ade is not available."
            )
        self._ensure_patched()

        pred = self.agent.forward(feature, target, None, suffix_embeds)
        target_traj = target["trajectory"].to(pred["pred_traj"].dtype)
        if target_traj.dim() == 2:
            target_traj = target_traj.unsqueeze(0)

        pred_xy = pred["pred_traj"][:, :, :2]
        ade = torch.norm(pred_xy - target_traj[:, :, :2], dim=-1).mean()
        return ade, pred_xy.squeeze(0)
