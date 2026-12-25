"""
clap.backbones — pluggable VLM backbones for CLAP.

A ``BackboneBase`` implementation packages an agent + representation
extractor for one VLM (ReCogDrive, DriveVLA, …).  Entry scripts pick a
backbone via ``build_backbone(name, **kwargs)``.
"""
from __future__ import annotations

from typing import Any, Dict

from .base import BackboneBase, PromptInjectionMode


def build_backbone(name: str, **kwargs: Any) -> BackboneBase:
    """
    Factory: construct a backbone by name.

    Recognised names:
        "recogdrive" — InternVL-2.5 + Qwen2 (current default)
        "drivevla"   — Emu3-Pi0 VQ backbone (from origin/drivevla-integration)
        "alpamayo"   — Alpamayo 1.5 (Qwen3-VL backbone + Action Expert).
                       Requires the clap-unified env (Python 3.12 with both
                       nuplan and alpamayo1_5 installed).

    Unknown kwargs are forwarded to the concrete backbone's constructor.
    """
    key = name.lower().strip()
    if key == "recogdrive":
        from .recogdrive import ReCogDriveBackbone

        return ReCogDriveBackbone(**kwargs)
    if key == "drivevla":
        from .drivevla import DriveVLABackbone

        return DriveVLABackbone(**kwargs)
    if key == "alpamayo":
        from .alpamayo import AlpaMayoBackbone

        return AlpaMayoBackbone(**kwargs)
    raise ValueError(
        f"Unknown backbone '{name}'. Supported: "
        "'recogdrive', 'drivevla', 'alpamayo'."
    )


__all__ = ["BackboneBase", "PromptInjectionMode", "build_backbone"]
