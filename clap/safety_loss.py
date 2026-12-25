"""
safety_loss.py — differentiable surrogate of the PDMS safety terms (NC, DAC, TTC).

The PDM scorer is not differentiable and is saturated on most training
frames (GRPO / PDMS-gated selection got almost no signal), so Stage 2 instead
penalises the predicted trajectory's geometric violation depth against the
same scene the scorer uses (the NAVSIM metric cache):

  * agents: every tracked / static object's polygon at 10 Hz for 5 s
    (PDMObservation occupancy maps), covered by circles along its long axis;
  * drivable area: the union of the cache's drivable-map polygons,
    rasterised to a signed distance field (m, positive inside) in the ego
    frame;
  * ego: the pacifica footprint (rear-axle poses, as the scorer uses),
    covered by five circles for collisions and its four corners for DAC.

Per frame, with the 2 Hz prediction linearly interpolated to 10 Hz:

  L_col = mean_t Σ_{ego circle i, agent circle j ahead of the rear axle}
              relu(r_i + r_j + margin − ‖e_i(t) − a_j(t)‖)
  L_ttc = the same at the pose extrapolated δ ∈ {0.5, 1.0} s along the heading
          at the current speed (moving ego only), against agents at t + δ
  L_dac = mean_t Σ_corners relu(margin − sdf(corner(t)))

Each term counts only its excess over the ground-truth trajectory's value,
relu(term_t(pred) − term_t(GT)) at every step, so the loss never pulls
against L_plan's target.  Geometry is cached per
token under SAFETY_GEOM_DIR.
"""
from __future__ import annotations

import lzma
import math
import os
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

SAFETY_GEOM_DIR = os.environ.get("CLAP_SAFETY_GEOM_DIR", "outputs/safety_geom")

# nuPlan pacifica (navsim's ego), rear-axle frame.
_FRONT, _REAR, _WIDTH = 4.049, 1.127, 2.297
_CENTER = (_FRONT - _REAR) / 2           # rear axle → box centre
_HALF_L, _HALF_W = (_FRONT + _REAR) / 2, _WIDTH / 2
_N_EGO = 5
_EGO_OFFS = tuple((i - (_N_EGO - 1) / 2) * 2 * _HALF_L / _N_EGO for i in range(_N_EGO))
_EGO_R = math.hypot(_HALF_L / _N_EGO, _HALF_W)

# SDF raster (ego frame): x forward, y left.
_X0, _X1, _Y0, _Y1, _RES = -20.0, 100.0, -60.0, 60.0, 0.25
_DT = 0.1                                 # occupancy-map interval
_N_T = 41                                 # 0 … 4 s at 10 Hz
_TTC_STEPS = (5, 10)                      # 0.5 s, 1.0 s look-ahead
_FAR = 1.0e4


def _to_local(xy: np.ndarray, x0: float, y0: float, h0: float) -> np.ndarray:
    c, s = math.cos(h0), math.sin(h0)
    d = xy - np.array([x0, y0])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def _box_circles(poly, x0, y0, h0):
    """Circles (x, y, r) covering a polygon's minimum rotated rectangle."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    rect = _to_local(rect, x0, y0, h0)
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if l1 < l2:
        e1, e2, l1, l2 = e2, e1, l2, l1
    centre = rect.mean(0)
    u = e1 / max(l1, 1e-6)
    n = max(1, int(math.ceil(2 * l1 / max(l2, 0.3))))
    r = math.hypot(l1 / (2 * n), l2 / 2)
    offs = (np.arange(n) - (n - 1) / 2) * (l1 / n)
    return [(*(centre + o * u), r) for o in offs]


def build_geometry(metric_cache) -> Dict[str, torch.Tensor]:
    """Ego-frame agent circles [51, N, 3] and drivable-area SDF [H, W]."""
    import cv2
    from shapely.ops import unary_union

    ego = metric_cache.ego_state.rear_axle
    x0, y0, h0 = ego.x, ego.y, ego.heading

    maps = metric_cache.observation._occupancy_maps
    per_t = [[c for g in m._geometries for c in _box_circles(g, x0, y0, h0)] for m in maps]
    n = max(1, max(len(c) for c in per_t))
    circles = np.full((len(per_t), n, 3), 0.0, dtype=np.float32)
    circles[:, :, :2] = _FAR
    for t, cs in enumerate(per_t):
        if cs:
            circles[t, :len(cs)] = np.asarray(cs, dtype=np.float32)

    W = int(round((_X1 - _X0) / _RES))
    H = int(round((_Y1 - _Y0) / _RES))
    mask = np.zeros((H, W), dtype=np.uint8)
    area = unary_union(list(metric_cache.drivable_area_map._geometries))
    polys = getattr(area, "geoms", [area])
    to_px = lambda xy: np.stack([(xy[:, 0] - _X0) / _RES, (xy[:, 1] - _Y0) / _RES], 1)
    for p in polys:
        if p.is_empty:
            continue
        cv2.fillPoly(mask, [np.round(to_px(_to_local(np.asarray(p.exterior.coords), x0, y0, h0))).astype(np.int32)], 1)
        for hole in p.interiors:
            cv2.fillPoly(mask, [np.round(to_px(_to_local(np.asarray(hole.coords), x0, y0, h0))).astype(np.int32)], 0)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    sdf = (inside - outside) * _RES
    return {"circles": torch.from_numpy(circles), "sdf": torch.from_numpy(sdf.astype(np.float32))}


class SafetyGeometry:
    """token → geometry, built from the metric cache once and kept on disk."""

    def __init__(self, cache_paths: Dict[str, Path], cache_dir: str = SAFETY_GEOM_DIR):
        self.paths = cache_paths
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._mem: Dict[str, Dict[str, torch.Tensor]] = {}

    def has(self, token: str) -> bool:
        return token in self.paths

    def get(self, token: str, device) -> Optional[Dict[str, torch.Tensor]]:
        if token not in self._mem:
            if token not in self.paths:
                return None
            f = self.dir / f"{token}.pt"
            if f.exists():
                g = torch.load(f)
            else:
                with lzma.open(self.paths[token], "rb") as fh:
                    g = build_geometry(pickle.load(fh))
                torch.save(g, f)
            self._mem[token] = g
        return {k: v.to(device) for k, v in self._mem[token].items()}


def _densify(traj: torch.Tensor) -> torch.Tensor:
    """[8, 3] 2 Hz poses → [41, 3] 10 Hz poses including the origin."""
    traj = traj.reshape(-1, traj.shape[-1])[:, :3].float()
    pts = torch.cat([traj.new_zeros(1, 3), traj], 0)            # 0 … 4 s
    w = torch.linspace(0, 1, 6, device=traj.device)[:-1]
    seg = pts[:-1, None] * (1 - w[None, :, None]) + pts[1:, None] * w[None, :, None]
    return torch.cat([seg.reshape(-1, 3), pts[-1:]], 0)


def _ego_frames(poses: torch.Tensor):
    u = torch.stack([torch.cos(poses[:, 2]), torch.sin(poses[:, 2])], -1)
    n = torch.stack([-u[:, 1], u[:, 0]], -1)
    centre = poses[:, :2] + _CENTER * u
    return centre, u, n


def _collision(centre, u, rear, circles, margin):
    """Σ_ij relu(r_e + r_j + margin − dist) per step, agents ahead of the rear axle only."""
    egos = centre[:, None] + torch.tensor(_EGO_OFFS, device=centre.device)[None, :, None] * u[:, None]
    d = torch.cdist(egos, circles[:, :, :2])                     # [T, n_ego, N]
    pen = F.relu(_EGO_R + circles[:, None, :, 2] + margin - d)
    ahead = ((circles[:, :, :2] - rear[:, None]) * u[:, None]).sum(-1) > 0
    return (pen * ahead[:, None].float()).sum((1, 2))


def safety_terms(traj: torch.Tensor, geom: Dict[str, torch.Tensor],
                 col_margin: float = 0.0, dac_margin: float = 0.3,
                 ttc_mode: str = "detach") -> Dict[str, torch.Tensor]:
    """Per-term, per-10 Hz-step violation depth (m) [41] of one trajectory [8, 3].

    ttc_mode "detach": the look-ahead pose moves at the (detached) current
    speed along the heading, so the TTC gradient can only move the pose.
    "grad": it moves along the differentiable velocity vector (forward
    difference of the box centre), as PDM's TTC projects the ego forward, so
    the gradient can also slow the ego down or turn its motion away.
    """
    poses = _densify(traj)
    centre, u, n = _ego_frames(poses)
    circles = geom["circles"]
    out = {"col": _collision(centre, u, poses[:, :2], circles[:_N_T], col_margin)}

    vel = torch.cat([centre[1:] - centre[:-1], centre[-1:] - centre[-2:-1]], 0) / _DT
    speed = vel.norm(dim=-1).detach()
    if ttc_mode == "detach":
        vel = speed[:, None] * u
    ttc = []
    for k in _TTC_STEPS:
        idx = torch.arange(_N_T, device=poses.device).clamp(max=circles.shape[0] - 1 - k)
        shift = vel * (k * _DT)
        ttc.append(_collision(centre + shift, u, poses[:, :2] + shift, circles[idx + k], 0.0)
                   * (speed > 0.5).float())
    out["ttc"] = torch.stack(ttc).mean(0)

    corners = torch.stack([centre + sx * _HALF_L * u + sy * _HALF_W * n
                           for sx in (-1, 1) for sy in (-1, 1)], 1)    # [T, 4, 2]
    sdf = geom["sdf"]
    gx = (corners[..., 0] - _X0) / (_X1 - _X0) * 2 - 1
    gy = (corners[..., 1] - _Y0) / (_Y1 - _Y0) * 2 - 1
    grid = torch.stack([gx, gy], -1)[None]                          # [1, T, 4, 2]
    d = F.grid_sample(sdf[None, None], grid, align_corners=False, padding_mode="border")[0, 0]
    out["dac"] = F.relu(dac_margin - d).sum(-1)
    return out


# Default objective: term weights, margins (m), TTC mode, reference.
#   ref "gt"   — penalise only violation beyond the GT trajectory's, per step
#   ref "none" — penalise the absolute violation depth
DEFAULT_SPEC = {"w_col": 1.0, "w_ttc": 0.5, "w_dac": 1.0, "col_margin": 0.0,
                "dac_margin": 0.3, "ttc_mode": "detach", "ref": "gt"}


def parse_spec(s: str = "") -> Dict:
    """'w_ttc=2,ttc_mode=grad' → DEFAULT_SPEC with those keys overridden."""
    spec = dict(DEFAULT_SPEC)
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=")
        assert k in spec, f"unknown safety spec key {k!r}"
        spec[k] = v if isinstance(spec[k], str) else float(v)
    return spec


def safety_loss(pred_traj: torch.Tensor, gt_traj: torch.Tensor,
                geom: Dict[str, torch.Tensor], spec: Optional[Dict] = None) -> torch.Tensor:
    """Σ_terms w · mean_t relu(pred_t − ref_t)."""
    spec = spec or DEFAULT_SPEC
    kw = dict(col_margin=spec["col_margin"], dac_margin=spec["dac_margin"], ttc_mode=spec["ttc_mode"])
    pred = safety_terms(pred_traj, geom, **kw)
    ref = {k: 0.0 for k in pred}
    if spec["ref"] == "gt":
        with torch.no_grad():
            ref = safety_terms(gt_traj.to(pred_traj.device), geom, **kw)
    return sum(spec["w_" + k] * F.relu(pred[k] - ref[k]).mean() for k in pred)
