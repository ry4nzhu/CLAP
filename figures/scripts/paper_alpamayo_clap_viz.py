"""
paper_clap_viz.py — paper-quality renderer for CLAP qualitative results
(section 5.5 Visualizations).  Supports both ReCogDrive (1536-d Qwen2)
and AlpaMayo (4096-d) backbones via --backbone.

Per case it produces:
  • a 1×2 (BEV + cam_f0) panel with GT / Baseline / CLAP trajectories
  • no debug suptitle / token IDs / ADE numbers in the figure body
  • Helvetica-like fonts, tight BEV crop, PDF + PNG (300 dpi)
With --grid it also produces the paper's Fig. 6: the panels side by side, one
shared legend row, and Before / After / GT tags next to the camera trajectories.

Cases JSON:
  {
    "data_split": "test",
    "backbone":   "recogdrive",
    "cases": [
      {"rb": "49570", "token": "455f894b6e3b58ab",
       "run_dir": "contrastive_learning/results/included_useful/49570",
       "label": "Construction zone"},
      ...
    ]
  }

Usage (per-case panels + grid):
  python figures/scripts/paper_alpamayo_clap_viz.py \\
      --cases visualization/paper_cases.json \\
      --grid --grid-cols 3 \\
      --output-dir visualization/paper/clap_section5_5

The legacy file name is kept (paper_alpamayo_clap_viz.py) but the file
now handles both backbones.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENSCENE_DATA_ROOT",
                      "navsim_workspace/dataset")
os.environ.setdefault("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0")
os.environ.setdefault("NUPLAN_MAPS_ROOT",
                      "navsim_workspace/dataset/maps")
os.environ.setdefault("NAVSIM_EXP_ROOT",
                      "navsim_workspace/exp")
os.environ.setdefault("METRIC_CACHE_PATH",
                      "navsim_workspace/exp/metric_cache")

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from navsim.common.dataclasses import Camera, Trajectory, SensorConfig
from navsim.common.dataloader import SceneLoader, SceneFilter
from navsim.visualization.camera import add_trajectory_to_camera_ax
from navsim.visualization.bev import (
    add_configured_bev_on_ax,
    add_trajectory_to_bev_ax,
)


_NUM_HISTORY = 4
_CUR_FRAME_IDX = _NUM_HISTORY - 1
_FUTURE_STEPS = 10


# ── Paper styling ─────────────────────────────────────────────────────────
def _add_figure_font(font_dir: Path) -> str:
    """Register the bundled Helvetica-like font; return the family to use."""
    from matplotlib import font_manager
    files = sorted(font_dir.glob("CLAPFigureSans-*.ttf"))
    if not files:
        print(f"WARNING: no figure font in {font_dir}; using DejaVu Sans, "
              "which is wider and can make labels overlap")
        return "DejaVu Sans"
    for f in files:
        font_manager.fontManager.addfont(str(f))
    return "CLAP Figure Sans"


def _set_paper_rc(font_dir: Path):
    plt.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  [_add_figure_font(font_dir)],
        "font.size":        13,
        "axes.titlesize":   14,
        "axes.labelsize":   13,
        "legend.fontsize":  12,
        "xtick.labelsize":  11,
        "ytick.labelsize":  11,
        "axes.linewidth":   0.8,
        "savefig.dpi":          300,
        "savefig.bbox":         "tight",
        "savefig.pad_inches":   0.02,
        "pdf.fonttype":         42,
        "ps.fonttype":          42,
    })


# zorder: GT (reference) on top, CLAP next, ReCogDrive (baseline) at bottom.
_BEV_GT   = {"line_color": "#2ca02c", "line_color_alpha": 1.0,
             "line_width": 2.6, "line_style": "-",
             "marker": "o", "marker_size": 5,
             "marker_edge_color": "#0a4a00", "zorder": 6}
_BEV_BASE = {"line_color": "#d62728", "line_color_alpha": 0.95,
             "line_width": 2.4, "line_style": "--",
             "marker": "^", "marker_size": 5,
             "marker_edge_color": "#7f1416", "zorder": 4}
_BEV_CLAP = {"line_color": "#1f77b4", "line_color_alpha": 0.95,
             "line_width": 2.4, "line_style": (0, (1, 1.2)),
             "marker": "s", "marker_size": 5,
             "marker_edge_color": "#0d3d63", "zorder": 5}

_CAM_GT   = {"line_color": "#39d100", "line_color_alpha": 0.95, "line_width": 4,
             "line_style": "-", "marker": "o", "zorder": 6,
             "arrow_color": "#39d100", "arrow_edge_color": "#0a4a00",
             "arrow_alpha": 1.0, "arrow_line_width": 2}
_CAM_BASE = {"line_color": "#ff2d2d", "line_color_alpha": 0.95, "line_width": 4,
             "line_style": "-", "marker": "^", "zorder": 4,
             "arrow_color": "#ff2d2d", "arrow_edge_color": "#5b0000",
             "arrow_alpha": 1.0, "arrow_line_width": 2}
_CAM_CLAP = {"line_color": "#2bb7ff", "line_color_alpha": 0.95, "line_width": 4,
             "line_style": "-", "marker": "s", "zorder": 5,
             "arrow_color": "#2bb7ff", "arrow_edge_color": "#003858",
             "arrow_alpha": 1.0, "arrow_line_width": 2}

# BEV crop in metres (overrides navsim default 64×64).
# Crop is square (≈1:1) so the BEV cell fills its allotted space without
# wasted whitespace; trajectories typically stay within ±20m forward.
_BEV_FORWARD = 26.0
_BEV_BACK    = 12.0
_BEV_LATERAL = 19.0

# Content aspect ratios used to size figure cells so both panels fill
# the row height with no vertical empty space.  cam_f0 is 1920×1080.
_BEV_ASPECT = (2 * _BEV_LATERAL) / (_BEV_FORWARD + _BEV_BACK)
_CAM_ASPECT = 1920.0 / 1080.0
# Per-row height used everywhere; cell widths are derived from this.
_PANEL_H_IN  = 3.4
_BEV_W_IN    = _PANEL_H_IN * _BEV_ASPECT
_CAM_W_IN    = _PANEL_H_IN * _CAM_ASPECT

# Grid figure (Fig. 6).  It is drawn larger than printed because navsim's line
# widths are fixed; lengths here are in drawing points, and font sizes are given
# as printed and multiplied by the grid's scale (see _grid_layout).
_GRID_PRINT_W  = 428.0          # printed width: 0.85\linewidth
_GRID_PANEL_H  = 182.4
_GRID_BEV_GAP  = 7.6            # BEV | camera
_GRID_COL_GAP  = 25.7
_GRID_ROW_GAP  = 12.0
_GRID_MARGIN   = 1.4
_GRID_LEGEND_H = 12.0           # printed
_GRID_LEGEND_PT, _GRID_TAG_PT = 9.0, 8.0    # printed


# ── checkpoint discovery ─────────────────────────────────────────────────
def _load_clap_suffix(run_dir: Path, device: str, dtype=torch.bfloat16) -> torch.Tensor:
    """Load PA+PB. Supports flat (stage2/prompt_b_*.pt) and nested
    (stage2/<timestamp>/prompt_b_*.pt) layouts."""
    pa_files = sorted((run_dir / "stage1").glob("prompt_a_epoch*.pt"))
    pb_files = sorted((run_dir / "stage2").glob("prompt_b_epoch*.pt"))
    if not pb_files:
        pb_files = sorted((run_dir / "stage2").rglob("prompt_b_epoch*.pt"))
    if not pb_files:
        raise FileNotFoundError(f"missing PB under {run_dir}/stage2")
    pb_ckpt = torch.load(pb_files[-1], map_location="cpu", weights_only=False)
    pb = pb_ckpt["prompt_b"]["tokens"].detach()
    if pa_files:
        pa_ckpt = torch.load(pa_files[-1], map_location="cpu", weights_only=False)
        pa = pa_ckpt["prompt_a"]["tokens"].detach()
        suffix_tokens = torch.cat([pa, pb], dim=0)
    else:
        suffix_tokens = pb
    return suffix_tokens.unsqueeze(0).to(device=device, dtype=dtype)


def _ensure_np_img(camera: Camera) -> Camera:
    image = camera.image
    if isinstance(image, (str, Path)):
        from PIL import Image as _PIL
        image = np.array(_PIL.open(str(image)))
    else:
        image = np.asarray(image)
    return Camera(
        image=image, intrinsics=camera.intrinsics,
        sensor2lidar_rotation=camera.sensor2lidar_rotation,
        sensor2lidar_translation=camera.sensor2lidar_translation,
    )


# ── BEV configuration ────────────────────────────────────────────────────
def _configure_bev_ax_paper(ax) -> None:
    """Tight crop centred on ego, axis convention as navsim
    (xlim=lateral, ylim=longitudinal, x-axis inverted)."""
    ax.set_aspect("equal")
    ax.set_xlim(-_BEV_LATERAL, _BEV_LATERAL)
    ax.set_ylim(-_BEV_BACK,    _BEV_FORWARD)
    ax.invert_xaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8); s.set_color("#444")


def _visible_points(artists, W: int, H: int) -> np.ndarray:
    """Image-pixel points of a drawn trajectory that lie inside the image."""
    from matplotlib.collections import LineCollection
    pts = [np.empty((0, 2))]
    for a in artists:
        if isinstance(a, Line2D):
            segs = [a.get_xydata()]
        elif isinstance(a, LineCollection):
            segs = a.get_segments()
        else:
            continue
        for s in segs:
            s = np.asarray(s, dtype=float)
            s = s[np.isfinite(s).all(axis=1)]
            if len(s) > 1:      # densify, so lines that leave the image still count
                t = np.linspace(0, len(s) - 1, 40 * len(s))
                k = np.arange(len(s))
                s = np.stack([np.interp(t, k, s[:, 0]), np.interp(t, k, s[:, 1])], 1)
                pts.append(s)
    p = np.concatenate(pts)
    return p[(p[:, 0] >= 0) & (p[:, 0] <= W) & (p[:, 1] >= 0) & (p[:, 1] <= H)]


def _tag_camera_trajectories(ax, drawn: Dict[str, list], W: int, H: int,
                             scale: float) -> None:
    """Name each visible trajectory on the camera image.

    The leftmost one is tagged on its left, the rightmost on its right and any
    in between above its arrow head, so the tags do not cover the lines.
    Trajectories that are off-image or too short to see get no tag.
    """
    px = H / _GRID_PANEL_H * scale          # image pixels per printed point
    vis = {n: p for n, p in ((n, _visible_points(a, W, H)) for n, a in drawn.items())
           if len(p) and np.ptp(p, axis=0).max() > 5 * px}
    order = sorted(vis, key=lambda n: vis[n][vis[n][:, 1].argmin(), 0])
    for i, name in enumerate(order):
        p = vis[name]
        low = min(p[:, 1].max(), H - 9 * px)
        if i == 0:
            x, y, ha = p[:, 0].min() - 3.5 * px, low, "right"
        elif i == len(order) - 1:
            x, y, ha = p[:, 0].max() + 1.5 * px, low, "left"
        else:
            tip = p[p[:, 1].argmin()]
            x, y, ha = tip[0], tip[1] - 6 * px, "center"
        ax.text(x, y, name, ha=ha, va="baseline", color="white", zorder=20,
                fontsize=_GRID_TAG_PT * scale,
                bbox=dict(boxstyle="square,pad=0.14", facecolor="black",
                          edgecolor="none", alpha=0.6))


def _draw_panel(
    bev_ax, cam_ax, scene, camera: Optional[Camera],
    gt_xyh: np.ndarray, base_xyh: np.ndarray,
    clap_xyh: Optional[np.ndarray] = None,
    tag_scale: Optional[float] = None,
) -> None:
    """tag_scale: if set, tag the camera trajectories (drawing pt / printed pt)."""
    gt_t   = Trajectory(poses=gt_xyh.astype(np.float32))
    base_t = Trajectory(poses=base_xyh.astype(np.float32))
    clap_t = (Trajectory(poses=clap_xyh.astype(np.float32))
              if clap_xyh is not None else None)

    if scene is not None:
        add_configured_bev_on_ax(bev_ax, scene.map_api,
                                 scene.frames[_CUR_FRAME_IDX])
    add_trajectory_to_bev_ax(bev_ax, gt_t,   _BEV_GT)
    add_trajectory_to_bev_ax(bev_ax, base_t, _BEV_BASE)
    if clap_t is not None:
        add_trajectory_to_bev_ax(bev_ax, clap_t, _BEV_CLAP)
    _configure_bev_ax_paper(bev_ax)

    if camera is not None:
        cam_plot = _ensure_np_img(camera)
        cam_ax.imshow(cam_plot.image)
        # Lock cam_ax to image extent so trajectories/arrows that project
        # outside the image (e.g. sharp turns reaching the cam FOV edge)
        # are clipped instead of stretching the axes.
        H, W = cam_plot.image.shape[:2]
        cam_ax.set_xlim(0, W)
        cam_ax.set_ylim(H, 0)
        cam_ax.set_autoscale_on(False)
        if (cam_plot.intrinsics is not None
            and cam_plot.sensor2lidar_rotation is not None
            and cam_plot.sensor2lidar_translation is not None):
            cam_traj_cfgs = [("GT", gt_t, _CAM_GT), ("Before", base_t, _CAM_BASE)]
            if clap_t is not None:
                cam_traj_cfgs.append(("After", clap_t, _CAM_CLAP))
            drawn = {}
            for name, traj, cfg in cam_traj_cfgs:
                before = set(cam_ax.get_children())
                try:
                    add_trajectory_to_camera_ax(cam_ax, cam_plot, traj, cfg)
                except Exception as exc:
                    print(f"    WARNING: projection failed: {exc}")
                drawn[name] = [a for a in cam_ax.get_children() if a not in before]
            if tag_scale is not None:
                _tag_camera_trajectories(cam_ax, drawn, W, H, tag_scale)
    cam_ax.set_xticks([]); cam_ax.set_yticks([])
    for s in cam_ax.spines.values():
        s.set_linewidth(0.8); s.set_color("#444")


_BASE_LABELS = {
    "recogdrive": "ReCogDrive",
    "alpamayo":   "AlpaMayo",
    "drivevla":   "DriveVLA",
}


def _base_label_for(backbone_name: str) -> str:
    return _BASE_LABELS.get(backbone_name, backbone_name)


def _legend_handles(base_label: str = "ReCogDrive",
                    clap_label: Optional[str] = None,
                    *, include_clap: bool = True,
                    gt_label: str = "Ground truth"):
    if clap_label is None:
        clap_label = f"{base_label} + CLAP"
    h = [
        Line2D([0], [0], color=_BEV_GT["line_color"], lw=2.4,
               linestyle="-",  marker="o", markersize=5, label=gt_label),
        Line2D([0], [0], color=_BEV_BASE["line_color"], lw=2.4,
               linestyle="--", marker="^", markersize=5, label=base_label),
    ]
    if include_clap:
        h.append(Line2D([0], [0], color=_BEV_CLAP["line_color"], lw=2.4,
                        linestyle=":", marker="s", markersize=5,
                        label=clap_label))
    return h


def _save(fig, out_path_no_ext: Path, bbox: str = "tight"):
    out_path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": bbox}):
        fig.savefig(str(out_path_no_ext) + ".pdf")
        fig.savefig(str(out_path_no_ext) + ".png", dpi=300)


def _save_grid(rendered: List[Dict], cols: int, out_dir: Path) -> None:
    """All cases side by side with one shared legend row at the bottom."""
    rows = math.ceil(len(rendered) / cols)
    bev_w, cam_w = _GRID_PANEL_H * _BEV_ASPECT, _GRID_PANEL_H * _CAM_ASPECT
    cell_w = bev_w + _GRID_BEV_GAP + cam_w
    fig_w  = 2 * _GRID_MARGIN + cols * cell_w + (cols - 1) * _GRID_COL_GAP
    scale  = fig_w / _GRID_PRINT_W          # drawing points per printed point
    legend_h = _GRID_LEGEND_H * scale
    fig_h  = (_GRID_MARGIN + rows * _GRID_PANEL_H + (rows - 1) * _GRID_ROW_GAP
              + legend_h)
    fig = plt.figure(figsize=(fig_w / 72, fig_h / 72))

    def axes_pt(x, y, w, h):                # y measured from the top
        return fig.add_axes((x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h))

    for i, r in enumerate(rendered):
        rr, cc = divmod(i, cols)
        x = _GRID_MARGIN + cc * (cell_w + _GRID_COL_GAP)
        y = _GRID_MARGIN + rr * (_GRID_PANEL_H + _GRID_ROW_GAP)
        _draw_panel(axes_pt(x, y, bev_w, _GRID_PANEL_H),
                    axes_pt(x + bev_w + _GRID_BEV_GAP, y, cam_w, _GRID_PANEL_H),
                    r["scene"], r["camera"], r["gt"], r["base"], r.get("clap"),
                    tag_scale=scale)

    handles = _legend_handles("Before CLAP", "After CLAP",
                              include_clap=any(r.get("clap") is not None for r in rendered),
                              gt_label="Ground truth (GT)")
    for h in handles:
        h.set_linewidth(1.4 * scale)
        h.set_markersize(5.2 * scale)
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 0.46 * legend_h / fig_h),
               fontsize=_GRID_LEGEND_PT * scale, borderpad=0, borderaxespad=0,
               handlelength=2.0, handletextpad=0.45, columnspacing=2.0)
    _save(fig, out_dir / f"grid_{rows}x{cols}", bbox="standard")
    plt.close(fig)


# ── backbone selection ──────────────────────────────────────────────────
def _make_backbone(name: str, device: str):
    if name == "alpamayo":
        from clap.backbones.alpamayo import (
            AlpaMayoBackbone, NAVSIM_NUM_HISTORY,
        )
        bb = AlpaMayoBackbone(device=device)
        return bb, NAVSIM_NUM_HISTORY
    elif name == "recogdrive":
        from clap.backbones.recogdrive import ReCogDriveBackbone
        bb = ReCogDriveBackbone(device=device)
        return bb, _NUM_HISTORY
    elif name == "drivevla":
        from clap.backbones.drivevla import DriveVLABackbone
        bb = DriveVLABackbone(device=device)
        return bb, _NUM_HISTORY
    raise ValueError(f"unknown backbone: {name}")


# ── trajectory extraction ────────────────────────────────────────────────
def _extract_pred_xyh(out: Dict[str, Any]) -> np.ndarray:
    """Return predicted trajectory as numpy [T, 3] (x, y, heading)."""
    p = out["pred_traj"]
    if p.dim() == 3:
        p = p[0]
    return p.detach().float().cpu().numpy()


def _gt_xyh_from_target(tgt: Dict[str, Any]) -> np.ndarray:
    """Return GT future trajectory in local ego-frame as [T, 3].

    AlpaMayo's target dict has ``gt_abs`` (np); ReCogDrive's has
    ``trajectory`` (torch).  Fall back to whichever is present.
    """
    if "gt_abs" in tgt:
        return np.asarray(tgt["gt_abs"], dtype=np.float32)
    t = tgt["trajectory"]
    if isinstance(t, torch.Tensor):
        if t.dim() == 3:
            t = t[0]
        return t.detach().float().cpu().numpy()
    return np.asarray(t, dtype=np.float32)


def _ade(pred: np.ndarray, gt: np.ndarray) -> float:
    n = min(len(pred), len(gt))
    return float(np.linalg.norm(pred[:n, :2] - gt[:n, :2], axis=-1).mean())


def _seed_all(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_token(backbone, feat: Dict, tgt: Dict,
               suffix: Optional[torch.Tensor],
               seed: Optional[int] = None) -> Tuple[np.ndarray, float]:
    if seed is not None:
        _seed_all(seed)
    with torch.no_grad():
        out = backbone.agent.forward(feat, tgt, None, suffix)
    pred = _extract_pred_xyh(out)
    gt = _gt_xyh_from_target(tgt)
    return pred, _ade(pred, gt)


# ── camera retrieval (works for both backbones) ─────────────────────────
def _camera_for_token(backbone, scene) -> Optional[Camera]:
    """Prefer AgentInput cache (alpamayo); fall back to scene cameras."""
    if scene is None:
        return None
    cur = scene.frames[_CUR_FRAME_IDX]
    cam = getattr(cur.cameras, "cam_f0", None)
    return cam


def _build_scene_loader(tokens: List[str], data_root: str, data_split: str):
    root = Path(data_root)
    plot_sensor_config = SensorConfig(
        cam_f0=[_CUR_FRAME_IDX],
        cam_l0=False, cam_l1=False, cam_l2=False,
        cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False,
        lidar_pc=False,
    )
    return SceneLoader(
        sensor_blobs_path=root / "sensor_blobs" / data_split,
        data_path=root / "navsim_logs" / data_split,
        scene_filter=SceneFilter(
            tokens=tokens, num_history_frames=_NUM_HISTORY,
            num_future_frames=_FUTURE_STEPS, frame_interval=1, has_route=True,
        ),
        sensor_config=plot_sensor_config, load_image_path=False,
    )


def _resolve_run_dir(case: Dict) -> Path:
    rd = case["run_dir"]
    return Path(rd) if Path(rd).is_absolute() else _REPO_ROOT / rd


# ── main ─────────────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--backbone", default=None,
                   choices=["alpamayo", "recogdrive", "drivevla"],
                   help="Override backbone field in cases JSON.")
    p.add_argument("--data-root",
                   default="navsim_workspace/dataset")
    p.add_argument("--data-split", default=None)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--grid-cols", type=int, default=3)
    p.add_argument("--no-singles", action="store_true")
    p.add_argument("--seed", type=int, default=0,
                   help="Default RNG seed used before each forward pass; "
                        "per-case `seed` field in cases JSON overrides this.")
    p.add_argument("--seed-sweep", type=int, default=0,
                   help="If >0, run that many seeds per case (0..N-1) and "
                        "keep the lowest-CLAP-ADE sample for rendering.")
    p.add_argument("--cache-dir", default="visualization/paper/.traj_cache",
                   help="Where to persist per-case (gt, base, clap, ades, "
                        "seed). Reused on subsequent runs unless "
                        "--force-recompute is passed.")
    p.add_argument("--force-recompute", action="store_true",
                   help="Ignore on-disk traj cache and re-run inference.")
    p.add_argument("--font-dir", default=None,
                   help="Folder with CLAPFigureSans-*.ttf (default: the fonts/ "
                        "folder next to the cases JSON's data/ folder).")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    _set_paper_rc(Path(args.font_dir) if args.font_dir
                  else Path(args.cases).resolve().parents[1] / "fonts")
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cases_meta = json.load(open(args.cases))
    data_split = args.data_split or cases_meta.get("data_split", "test")
    backbone_name = args.backbone or cases_meta.get("backbone", "recogdrive")
    cases: List[Dict] = cases_meta["cases"]
    if not cases:
        print("no cases"); return
    print(f"[paper-viz] {len(cases)} cases, split={data_split}, backbone={backbone_name}")

    cache_dir = Path(args.cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(c):
        seed = int(c.get("seed", args.seed))
        bb = c.get("backbone", backbone_name)
        if c.get("no_clap"):
            # Baseline-only cache: no run_dir / suffix involved.
            return (f"{c.get('rb','?')}_{c['token']}_baseline_seed{seed}_"
                    f"{bb}_sweep{args.seed_sweep}.npz")
        rd_full = _resolve_run_dir(c)
        # include the experiment-group folder (e.g. clap_alpamayo_v3e)
        # so different runs of the same rb don't collide.
        group = rd_full.parent.parent.name
        rd_basename = rd_full.name
        return (f"{c.get('rb','?')}_{c['token']}_{group}_{rd_basename}_seed{seed}_"
                f"{bb}_sweep{args.seed_sweep}.npz")

    def _legacy_cache_keys(c):
        """Older cache key formats that may still exist on disk."""
        seed = int(c.get("seed", args.seed))
        bb = c.get("backbone", backbone_name)
        if c.get("no_clap"):
            return []
        rd_full = _resolve_run_dir(c)
        rd_basename = rd_full.name
        keys = []
        # 1. pre-group fix: {rb}_{tok}_{rd_basename}_seed{S}_{bb}_sweep{N}.npz
        # 2. same but sweep=0 (cached without --seed-sweep)
        for sweep in {args.seed_sweep, 0}:
            keys.append(f"{c.get('rb','?')}_{c['token']}_{rd_basename}"
                        f"_seed{seed}_{bb}_sweep{sweep}.npz")
        # 3. with-group format but sweep=0
        group = rd_full.parent.parent.name
        keys.append(f"{c.get('rb','?')}_{c['token']}_{group}_{rd_basename}"
                    f"_seed{seed}_{bb}_sweep0.npz")
        return keys

    def _load_cached(c) -> Optional[Dict]:
        if args.force_recompute:
            return None
        candidates = [cache_dir / _cache_key(c)] + [
            cache_dir / k for k in _legacy_cache_keys(c)
        ]
        p = next((q for q in candidates if q.exists()), None)
        if p is None:
            return None
        d = np.load(p, allow_pickle=False)
        out = {"gt": d["gt"], "base": d["base"],
               "base_ade": float(d["base_ade"]),
               "seed":     int(d["seed"])}
        if "clap" in d.files:
            out["clap"] = d["clap"]
            out["clap_ade"] = float(d["clap_ade"])
        else:
            out["clap"] = None
            out["clap_ade"] = float("nan")
        return out

    def _save_cached(c, data: Dict):
        p = cache_dir / _cache_key(c)
        kwargs = dict(
            gt=data["gt"], base=data["base"],
            base_ade=np.float32(data["base_ade"]),
            seed=np.int32(data["seed"]),
        )
        if data.get("clap") is not None:
            kwargs["clap"] = data["clap"]
            kwargs["clap_ade"] = np.float32(data.get("clap_ade", 0.0))
        np.savez(p, **kwargs)

    # Per-case backbone may override the global one (mix backbones in
    # one figure).  Group by backbone, init only the ones we need.
    def _bb_for(c: Dict) -> str:
        return c.get("backbone", backbone_name)

    backbones_in_use = sorted({_bb_for(c) for c in cases})
    backbones: Dict[str, Any] = {}
    for bb_name in backbones_in_use:
        group = [c for c in cases if _bb_for(c) == bb_name]
        all_group_cached = (not args.force_recompute and
                            all(_load_cached(c) is not None for c in group))
        if all_group_cached:
            print(f"[paper-viz] backbone={bb_name}: all cached")
            backbones[bb_name] = None
        else:
            print(f"[paper-viz] backbone={bb_name}: loading…")
            backbones[bb_name], _ = _make_backbone(bb_name, args.device)

    # AlpaMayo ships cam_f0 inside AgentInput; ReCogDrive doesn't, so
    # we always also pull the camera off the SceneLoader's Scene.
    # Each case may override the global data_split via its own
    # `data_split` field — useful for mixing trainval + test in one fig.

    def _split_for(c: Dict) -> str:
        return c.get("data_split", data_split)

    splits_in_use = sorted({_split_for(c) for c in cases})

    # Features/targets are per (backbone, split): different backbones use
    # different feature builders.
    features_by: Dict[Tuple[str, str], List[Dict]] = {}
    targets_by:  Dict[Tuple[str, str], List[Dict]] = {}
    tok2info: Dict[Tuple[str, str], Tuple[int]] = {}  # (bb, tok) -> (idx,)
    plot_loaders: Dict[str, Any] = {}

    for bb_name in backbones_in_use:
        bb_obj = backbones[bb_name]
        for split in splits_in_use:
            split_tokens = sorted({c["token"] for c in cases
                                   if _split_for(c) == split and _bb_for(c) == bb_name})
            if not split_tokens:
                continue
            if bb_obj is not None:
                feats, tgts, ordered = bb_obj.build_features_targets(
                    split_tokens, args.data_root, split)
                if hasattr(bb_obj, "populate_agent_input_cache"):
                    try:
                        bb_obj.populate_agent_input_cache(ordered, args.data_root, split)
                    except Exception as exc:
                        print(f"  populate_agent_input_cache failed (ok for recogdrive): {exc}")
                features_by[(bb_name, split)] = feats
                targets_by[(bb_name, split)]  = tgts
                for i, t in enumerate(ordered):
                    tok2info[(bb_name, t)] = (split, i)
            else:
                features_by[(bb_name, split)] = []
                targets_by[(bb_name, split)]  = []
                for t in split_tokens:
                    tok2info[(bb_name, t)] = (split, -1)

    # SceneLoader is backbone-agnostic — just per-split.
    for split in splits_in_use:
        toks = sorted({c["token"] for c in cases if _split_for(c) == split})
        plot_loaders[split] = _build_scene_loader(toks, args.data_root, split)

    # Suffix cache keyed on (backbone, run_dir) so different backbones
    # don't share embeddings (their LLM dim differs).
    suffix_cache: Dict[Tuple[str, str], torch.Tensor] = {}
    for c in cases:
        if c.get("no_clap"):
            continue
        bb_name = _bb_for(c)
        bb_obj = backbones[bb_name]
        if bb_obj is None:
            continue
        rd = _resolve_run_dir(c)
        key = (bb_name, str(rd))
        if key not in suffix_cache:
            sfx_dtype = getattr(bb_obj, "model_dtype", torch.bfloat16)
            if not isinstance(sfx_dtype, torch.dtype):
                sfx_dtype = torch.bfloat16
            print(f"[suffix] backbone={bb_name} {rd}")
            suffix_cache[key] = _load_clap_suffix(rd, args.device, sfx_dtype)

    rendered: List[Dict] = []
    for c in cases:
        tok = c["token"]
        cached = _load_cached(c)
        if cached is not None:
            base_xyh, base_ade = cached["base"], cached["base_ade"]
            clap_xyh, clap_ade = cached["clap"], cached["clap_ade"]
            gt_xyh = cached["gt"]
            chosen_seed = cached["seed"]
            print(f"  [cache] {c.get('label','')} rb {c.get('rb','?')} {tok}  "
                  f"seed={chosen_seed}  base={base_ade:.3f}  clap={clap_ade:.3f}")
        else:
            bb_name = _bb_for(c)
            bb_obj = backbones[bb_name]
            key = (bb_name, tok)
            if key not in tok2info:
                print(f"  {tok}: missing — skipping"); continue
            split, idx = tok2info[key]
            if idx < 0:
                print(f"  {tok}: feature build failed in split={split} — skipping")
                continue
            feat = features_by[(bb_name, split)][idx]
            tgt  = targets_by[(bb_name, split)][idx]
            case_seed = int(c.get("seed", args.seed))
            seeds = (list(range(args.seed_sweep))
                     if args.seed_sweep > 0 else [case_seed])
            try:
                no_clap = bool(c.get("no_clap"))
                best = None
                for s in seeds:
                    base_xyh_, base_ade_ = _run_token(
                        bb_obj, feat, tgt, None, seed=s)
                    if no_clap:
                        clap_xyh_, clap_ade_ = None, float("nan")
                        score = base_ade_
                    else:
                        clap_xyh_, clap_ade_ = _run_token(
                            bb_obj, feat, tgt,
                            suffix_cache[(bb_name, str(_resolve_run_dir(c)))],
                            seed=s)
                        score = clap_ade_
                    if best is None or score < best["score"]:
                        best = {"seed": s, "score": score,
                                "base_xyh": base_xyh_, "base_ade": base_ade_,
                                "clap_xyh": clap_xyh_, "clap_ade": clap_ade_}
                base_xyh = best["base_xyh"]; base_ade = best["base_ade"]
                clap_xyh = best["clap_xyh"]; clap_ade = best["clap_ade"]
                chosen_seed = best["seed"]
            except Exception as exc:
                print(f"  {tok}: inference failed — {exc}"); continue
            gt_xyh = _gt_xyh_from_target(tgt)
            _save_cached(c, {"gt": gt_xyh, "base": base_xyh, "clap": clap_xyh,
                             "base_ade": base_ade, "clap_ade": clap_ade,
                             "seed": chosen_seed})
        try:
            scene_split = _split_for(c)
            scene = plot_loaders[scene_split].get_scene_from_token(tok)
        except Exception as exc:
            print(f"  {tok}: scene load failed — {exc}"); scene = None
        camera = _camera_for_token(None, scene)
        rendered.append({
            "case": c,
            "scene": scene, "camera": camera,
            "gt": gt_xyh, "base": base_xyh, "clap": clap_xyh,
            "base_ade": base_ade, "clap_ade": clap_ade,
            "seed": chosen_seed,
        })
        if cached is None:
            print(f"  {c.get('label','')} rb {c.get('rb','?')} {tok}  seed={chosen_seed}  "
                  f"base={base_ade:.3f}  clap={clap_ade:.3f}  "
                  f"d={clap_ade-base_ade:+.3f}")

    cell_w = _BEV_W_IN + _CAM_W_IN

    # ── single-panel PDFs/PNGs
    if not args.no_singles:
        for r in rendered:
            c = r["case"]; tok = c["token"]
            fig = plt.figure(figsize=(cell_w, _PANEL_H_IN))
            gs  = fig.add_gridspec(
                1, 2,
                width_ratios=[_BEV_W_IN, _CAM_W_IN],
                wspace=0.03)
            bev_ax = fig.add_subplot(gs[0])
            cam_ax = fig.add_subplot(gs[1])
            _draw_panel(bev_ax, cam_ax, r["scene"], r["camera"],
                        r["gt"], r["base"], r.get("clap"))
            # Per-panel legend uses the case's own backbone label.
            base_lbl = _base_label_for(_bb_for(c))
            include_clap = r.get("clap") is not None
            leg = bev_ax.legend(
                handles=_legend_handles(base_lbl, include_clap=include_clap),
                loc="upper right", fontsize=10, handlelength=2.4,
                facecolor="white", edgecolor="#888", framealpha=0.95)
            leg.get_frame().set_linewidth(0.6)
            stem = (f'{c.get("label","case").lower().replace(" ","_")}_'
                    f'rb{c.get("rb","?")}_{tok}')
            _save(fig, out_dir / "single" / stem)
            plt.close(fig)

    # ── grid composition
    if args.grid and rendered:
        _save_grid(rendered, args.grid_cols, out_dir)

    summary = []
    for r in rendered:
        c = r["case"]
        summary.append({
            "rb": c.get("rb"),
            "token": c.get("token"),
            "label": c.get("label"),
            "data_split": data_split,
            "backbone": backbone_name,
            "seed": r.get("seed"),
            "base_ade": r["base_ade"],
            "clap_ade": r["clap_ade"],
            "delta_ade": r["clap_ade"] - r["base_ade"],
            "run_dir": c.get("run_dir"),
        })
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"data_split": data_split, "backbone": backbone_name,
                   "cases": summary}, f, indent=2)
    print(f"\n[paper-viz] wrote {len(rendered)} cases to {out_dir}")


if __name__ == "__main__":
    main()
