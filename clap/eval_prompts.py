"""
eval_prompts.py — evaluate saved CLAP prompts on each roadblock's test frames,
with no training.

For every roadblock it loads ``<prompts-dir>/<rb>.pt`` (``prompt_a`` [m, d],
``prompt_b`` [n, d], ``suffix`` [k, d]: the paper's trained Prompt A, Prompt B
and suffix baseline; DriveVLA runs have no Prompt A, m = 0) and ``<labels-dir>/<rb>.json`` (test tokens, hard/normal
labels and the un-prompted base ADE), builds the test features, and evaluates

  * CLAP:   the model with [Prompt A | Prompt B] appended to the visual tokens;
  * suffix: the model with the suffix-baseline prompt.

It writes ``<output-dir>/<timestamp>/<rb>/result.json`` in the training
pipeline's format, so ``aggregate.py`` summarises both alike.  The planner
samples with noise; the generator is reseeded (--seed) before each arm of each
roadblock, so reruns give identical numbers.

    python -m clap.eval_prompts --prompts-dir prompts \\
        --labels-dir labels --output-dir results_prompts --vlm-path ... --checkpoint ...
    python -m clap.eval_prompts --backbone drivevla \\
        --prompts-dir drivevla/prompts --labels-dir drivevla/labels --output-dir results_prompts_drivevla
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch

from clap.data_utils import _set_seed
from clap.stages import eval_ade


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("roadblocks", nargs="*", help="roadblock ids (default: every <rb>.pt in --prompts-dir)")
    p.add_argument("--prompts-dir", required=True)
    p.add_argument("--labels-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--backbone", choices=["recogdrive", "drivevla"], default="recogdrive")
    p.add_argument("--vlm-path", help="ReCogDrive VLM directory")
    p.add_argument("--checkpoint", help="ReCogDrive diffusion planner checkpoint")
    p.add_argument("--data-root", default=None, help="default: $OPENSCENE_DATA_ROOT")
    p.add_argument("--seed", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root or os.environ["OPENSCENE_DATA_ROOT"]
    pdir, ldir = Path(args.prompts_dir), Path(args.labels_dir)
    rbs = args.roadblocks or sorted(f.stem for f in pdir.glob("*.pt"))
    out_root = Path(args.output_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out_root / "run_config.json", "w"), indent=2)

    from clap.backbones import build_backbone
    kwargs = {"device": args.device, "load_agent": True}
    if args.backbone == "recogdrive":
        kwargs.update(vlm_path=args.vlm_path, checkpoint_path=args.checkpoint)
    backbone = build_backbone(args.backbone, **kwargs)
    backbone.prepare_for_training()   # installs the prompt-injection forward
    if args.backbone == "drivevla":
        backbone.model._clap_inject_layer = 0
        backbone.model._clap_keep_positions = True
    agent, dtype = backbone.agent, backbone.model_dtype

    for i, rb in enumerate(rbs):
        t0 = time.time()
        print(f"\n[{i + 1}/{len(rbs)}] roadblock {rb}")
        lab = json.load(open(ldir / f"{rb}.json"))
        pr = torch.load(pdir / f"{rb}.pt", map_location="cpu")
        feats, tgts, toks = backbone.build_features_targets(lab["test_ordered"], data_root, "test")
        if set(toks) != set(lab["test_ordered"]):
            missing = sorted(set(lab["test_ordered"]) - set(toks))
            raise RuntimeError(f"{rb}: {len(missing)} test frames failed to load, e.g. {missing[:3]}")

        def prompt(t):
            return t.unsqueeze(0).to(device=args.device, dtype=dtype)
        arms = {"clap": prompt(torch.cat([pr["prompt_a"].float(), pr["prompt_b"].float()], 0)),
                "baseline": prompt(pr["suffix"])}
        ade = {}
        for name, suffix in arms.items():
            _set_seed(args.seed, args.device)
            ade[name] = eval_ade(agent, feats, tgts, toks, suffix)

        base, hard = lab["test_ade_scores"], set(lab["test_hard_tokens"])
        result = {
            "roadblock_id": rb,
            "source": "saved prompts (eval_prompts.py)",
            "prompt_a_len": int(pr["prompt_a"].shape[0]),
            "prompt_b_len": int(pr["prompt_b"].shape[0]),
            "suffix_len": int(pr["suffix"].shape[0]),
            "n_test": len(toks),
            "n_test_hard": len(hard),
            "test": {t: {"label": "hard" if t in hard else "normal",
                         "base_ade": base[t],
                         "clap_ade": ade["clap"][t],
                         "baseline_ade": ade["baseline"][t],
                         "delta_clap": ade["clap"][t] - base[t],
                         "delta_base": ade["baseline"][t] - base[t]}
                     for t in lab["test_ordered"]},
        }
        (out_root / rb).mkdir()
        json.dump(result, open(out_root / rb / "result.json", "w"), indent=1)
        for split in ("hard", "normal"):
            ts = [t for t in toks if (t in hard) == (split == "hard")]
            if ts:
                m = {k: sum(d[t] for t in ts) / len(ts)
                     for k, d in (("base", base), ("suffix", ade["baseline"]), ("clap", ade["clap"]))}
                print(f"  {split:6s} n={len(ts):3d}  base {m['base']:.3f}  suffix {m['suffix']:.3f}  "
                      f"CLAP {m['clap']:.3f}")
        print(f"  done in {time.time() - t0:.0f}s → {out_root / rb / 'result.json'}")


if __name__ == "__main__":
    main()
