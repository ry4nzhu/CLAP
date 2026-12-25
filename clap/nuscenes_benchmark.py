"""
nuscenes_benchmark.py — a CLAP locality benchmark on nuScenes (rebuttal R3).

nuScenes gives every keyframe a global ego pose on one of 4 maps, so a
NAVSIM-style locality can be defined geographically: a grid cell that both
official-train and official-val scenes drive through. The prompt is trained
on train-scene frames of the cell and evaluated on val-scene frames of the
same cell (scene- and log-disjoint, like NAVSIM trainval/test).

Keyframes are 2 Hz, which matches NAVSIM's 0.5 s step, so a frame is built
exactly like a NAVSIM AgentInput: 4 history frames (t-1.5 s … t) of
CAM_FRONT_LEFT / CAM_FRONT / CAM_FRONT_RIGHT (→ cam_l0 / cam_f0 / cam_r0),
ego poses in the current ego frame, and an 8-point (4 s) future trajectory.

    python clap/nuscenes_benchmark.py index        # → <root>/clap_index.pkl
    python clap/nuscenes_benchmark.py localities   # → <out>/{trainval,test}.json
"""
import argparse
import json
import math
import os
import pickle
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(os.environ.get("NUSCENES_ROOT", "nuscenes"))
VERSION = "v1.0-trainval"
CAMS = (("CAM_FRONT_LEFT", "cam_l0"), ("CAM_FRONT", "cam_f0"), ("CAM_FRONT_RIGHT", "cam_r0"))
N_HIST, N_FUT = 4, 8          # NAVSIM: 4 history frames, 8 future poses at 0.5 s
TOKEN_PREFIX = "nus_"         # marks a nuScenes sample token inside CLAP
OUT = Path("clap/nuscenes_bench")


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def build_index(root: Path = ROOT) -> dict:
    """Per keyframe: scene, split, location, position in scene, global (x, y,
    yaw) of the LIDAR_TOP ego pose, and the three front-camera files."""
    from nuscenes.utils.splits import create_splits_scenes
    meta = root / VERSION
    load = lambda n: json.load(open(meta / f"{n}.json"))
    scenes, logs = load("scene"), {l["token"]: l for l in load("log")}
    samples = {s["token"]: s for s in load("sample")}
    sensors = {s["token"]: s["channel"] for s in load("sensor")}
    calib = {c["token"]: sensors[c["sensor_token"]] for c in load("calibrated_sensor")}
    poses = {p["token"]: p for p in load("ego_pose")}
    by_sample = defaultdict(dict)
    for sd in load("sample_data"):
        if sd["is_key_frame"]:
            ch = calib[sd["calibrated_sensor_token"]]
            if ch in ("LIDAR_TOP",) + tuple(c for c, _ in CAMS):
                by_sample[sd["sample_token"]][ch] = sd
    split_of = {n: sp for sp in ("train", "val") for n in create_splits_scenes()[sp]}
    index = {}
    for sc in scenes:
        if sc["name"] not in split_of:
            continue
        tok, order = sc["first_sample_token"], []
        while tok:
            order.append(tok)
            tok = samples[tok]["next"]
        for i, t in enumerate(order):
            sd = by_sample[t]
            p = poses[sd["LIDAR_TOP"]["ego_pose_token"]]
            index[t] = dict(scene=sc["name"], split=split_of[sc["name"]],
                            location=logs[sc["log_token"]]["location"], i=i, n=len(order),
                            order=order, x=p["translation"][0], y=p["translation"][1],
                            yaw=_yaw(p["rotation"]),
                            cams={a: sd[c]["filename"] for c, a in CAMS})
    return index


_INDEX = None


def get_index() -> dict:
    global _INDEX
    if _INDEX is None:
        _INDEX = pickle.load(open(ROOT / "clap_index.pkl", "rb"))
    return _INDEX


def is_nuscenes_token(tok: str) -> bool:
    return tok.startswith(TOKEN_PREFIX)


def _local(ref, rec):
    """(x, y, heading) of rec in ref's ego frame."""
    dx, dy = rec["x"] - ref["x"], rec["y"] - ref["y"]
    c, s = math.cos(-ref["yaw"]), math.sin(-ref["yaw"])
    h = (rec["yaw"] - ref["yaw"] + math.pi) % (2 * math.pi) - math.pi
    return [c * dx - s * dy, s * dx + c * dy, h]


def usable(rec) -> bool:
    return rec["i"] >= N_HIST - 1 and rec["i"] + N_FUT < rec["n"]


def agent_input(tok: str):
    """NAVSIM-AgentInput look-alike for the AlpaMayo bridge
    (``_navsim_images_to_alpamayo`` / ``_navsim_ego_to_alpamayo``)."""
    from PIL import Image
    idx = get_index()
    cur = idx[tok[len(TOKEN_PREFIX):]]
    hist = [idx[t] for t in cur["order"][cur["i"] - N_HIST + 1: cur["i"] + 1]]
    cameras = [SimpleNamespace(**{a: SimpleNamespace(image=np.asarray(Image.open(ROOT / r["cams"][a]).convert("RGB")))
                                  for _, a in CAMS}) for r in hist]
    ego = [SimpleNamespace(ego_pose=np.array(_local(cur, r))) for r in hist]
    return SimpleNamespace(cameras=cameras, ego_statuses=ego)


DT = 0.5                      # keyframe step (s)
CMD_LATERAL_M = 2.0           # |y| of the 4 s GT endpoint above which the command is a turn


def _velocity(cur, prev):
    """Backward-difference ego velocity at prev's successor, in cur's frame."""
    x, y, _ = _local(cur, prev)
    return np.array([-x / DT, -y / DT])


def recogdrive_agent_input(tok: str):
    """NAVSIM-AgentInput look-alike for ReCogDriveFeatureBuilder: CAM_FRONT
    path, 4 history poses, and an EgoStatus with driving_command (one-hot
    left / straight / right / unknown, from the GT endpoint's lateral offset,
    the usual nuScenes open-loop convention), velocity and acceleration from
    backward differences of the 2 Hz keyframe poses."""
    idx = get_index()
    cur = idx[tok[len(TOKEN_PREFIX):]]
    hist = [idx[t] for t in cur["order"][cur["i"] - N_HIST + 1: cur["i"] + 1]]
    prev, prev2 = hist[-2], hist[-3]
    v = _velocity(cur, prev)
    # velocity at prev in prev's frame, rotated into cur's frame
    v_prev = _velocity(prev, prev2)
    c, s = math.cos(prev["yaw"] - cur["yaw"]), math.sin(prev["yaw"] - cur["yaw"])
    v_prev = np.array([c * v_prev[0] - s * v_prev[1], s * v_prev[0] + c * v_prev[1]])
    y_end = future_trajectory(tok)[-1, 1]
    cmd = np.zeros(4, dtype=np.int64)
    cmd[0 if y_end > CMD_LATERAL_M else 2 if y_end < -CMD_LATERAL_M else 1] = 1
    ego = [SimpleNamespace(ego_pose=np.array(_local(cur, r))) for r in hist]
    ego[-1].driving_command = cmd
    ego[-1].ego_velocity = v.astype(np.float32)
    ego[-1].ego_acceleration = ((v - v_prev) / DT).astype(np.float32)
    cameras = [SimpleNamespace(cam_f0=SimpleNamespace(image=ROOT / r["cams"]["cam_f0"])) for r in hist]
    return SimpleNamespace(cameras=cameras, ego_statuses=ego)


def future_trajectory(tok: str) -> np.ndarray:
    """[8, 3] future (x, y, heading) at 0.5 s steps in the current ego frame."""
    idx = get_index()
    cur = idx[tok[len(TOKEN_PREFIX):]]
    fut = [idx[t] for t in cur["order"][cur["i"] + 1: cur["i"] + 1 + N_FUT]]
    return np.array([_local(cur, r) for r in fut], dtype=np.float32)


def make_localities(cell: float, min_train: int, min_test: int, n_loc: int, max_train: int):
    """Grid cells (per map) visited by both train and val scenes. Returns
    {loc_id: {"train": [...], "test": [...], ...}}, most-val-frames first,
    ranked by moving val frames, with at most n_loc cells and at most
    n_loc // 2 from one map."""
    idx = get_index()
    cells = defaultdict(lambda: {"train": [], "val": []})
    for t, r in idx.items():
        if usable(r):
            cells[(r["location"], int(r["x"] // cell), int(r["y"] // cell))][r["split"]].append(t)
    ok = [(k, v) for k, v in cells.items()
          if len({idx[t]["scene"] for t in v["train"]}) >= 2 and len(v["train"]) >= min_train
          and len(v["val"]) >= min_test]
    # Rank by val frames where the ego moves ≥ 1 m over the 4 s future, so
    # cells are not chosen for where cars wait; every frame in a chosen cell
    # is still used.
    moving = lambda ts: sum(np.linalg.norm(future_trajectory(TOKEN_PREFIX + t)[-1, :2]) >= 1.0 for t in ts)
    ok.sort(key=lambda kv: -moving(kv[1]["val"]))
    out, per_map = {}, defaultdict(int)
    rng = np.random.default_rng(0)
    for (loc, cx, cy), v in ok:
        if len(out) >= n_loc or per_map[loc] >= max(1, n_loc // 2):
            continue
        per_map[loc] += 1
        tr = sorted(v["train"], key=lambda t: (idx[t]["scene"], idx[t]["i"]))
        if len(tr) > max_train:  # keep whole scene passes, drop random scenes
            sc = sorted({idx[t]["scene"] for t in tr})
            rng.shuffle(sc)
            keep, n = set(), 0
            for s in sc:
                k = sum(idx[t]["scene"] == s for t in tr)
                if n + k > max_train and keep:
                    continue
                keep.add(s); n += k
            tr = [t for t in tr if idx[t]["scene"] in keep]
        lid = str(900001 + len(out))
        out[lid] = dict(location=loc, cell=[cx * cell, cy * cell, cell],
                        train=[TOKEN_PREFIX + t for t in tr],
                        test=[TOKEN_PREFIX + t for t in sorted(v["val"], key=lambda t: (idx[t]["scene"], idx[t]["i"]))],
                        n_train_scenes=len({idx[t]["scene"] for t in tr}),
                        n_test_scenes=len({idx[t]["scene"] for t in v["val"]}))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["index", "localities"])
    p.add_argument("--cell", type=float, default=50.0)
    p.add_argument("--min-train", type=int, default=20)
    p.add_argument("--min-test", type=int, default=20)
    p.add_argument("--n-loc", type=int, default=12)
    p.add_argument("--max-train", type=int, default=80)
    a = p.parse_args()
    if a.cmd == "index":
        idx = build_index()
        pickle.dump(idx, open(ROOT / "clap_index.pkl", "wb"))
        print(f"{len(idx)} keyframes, {sum(map(usable, idx.values()))} usable "
              f"({sum(r['split'] == 'val' and usable(r) for r in idx.values())} val)")
        return
    locs = make_localities(a.cell, a.min_train, a.min_test, a.n_loc, a.max_train)
    OUT.mkdir(parents=True, exist_ok=True)
    # Runner layout: {rb: {scenario: [tokens]}} for the trainval and test JSONs.
    json.dump({k: {"locality": v["train"]} for k, v in locs.items()}, open(OUT / "trainval.json", "w"))
    json.dump({k: {"locality": v["test"]} for k, v in locs.items()}, open(OUT / "test.json", "w"))
    json.dump({k: {kk: vv for kk, vv in v.items() if kk not in ("train", "test")} | {
        "n_train": len(v["train"]), "n_test": len(v["test"])} for k, v in locs.items()},
        open(OUT / "localities.json", "w"), indent=1)
    for k, v in locs.items():
        print(f"{k} {v['location']:24s} cell {v['cell'][:2]} train {len(v['train'])} "
              f"({v['n_train_scenes']} scenes) test {len(v['test'])} ({v['n_test_scenes']} scenes)")


if __name__ == "__main__":
    main()
