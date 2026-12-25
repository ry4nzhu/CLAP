"""
aggregate.py — summarise run_clap.sh output across roadblocks.

    python aggregate.py results                     # latest run of each roadblock
    python aggregate.py results --csv mine.csv      # also write the per-roadblock table
    python aggregate.py results --reference reference/clap_recogdrive_42rb.csv

For hard and normal test frames it prints base / suffix / CLAP ADE averaged
two ways: macro (mean of per-roadblock means, every roadblock counts once)
and frame-weighted (mean over all frames), plus on how many roadblocks CLAP
beats base and the suffix, with a two-sided Wilcoxon signed-rank test over
roadblocks.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

ARMS = [("base", "base_ade"), ("suffix", "baseline_ade"), ("clap", "clap_ade")]


def load(root):
    latest = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "result.json"))):
        latest[os.path.basename(os.path.dirname(f))] = f  # timestamps sort, so the last wins
    rows = []
    for rb, f in sorted(latest.items()):
        r = json.load(open(f))
        if "test" not in r:
            continue
        for split in ("hard", "normal"):
            toks = [v for v in r["test"].values() if v["label"] == split]
            if toks:
                rows.append({"roadblock": rb, "split": split, "n": len(toks),
                             **{a: sum(v[k] for v in toks) / len(toks) for a, k in ARMS}})
    return rows


def wilcoxon(x, y):
    try:
        from scipy.stats import wilcoxon as w
        return w(x, y).pvalue
    except Exception:
        return float("nan")


def summarise(rows, title):
    print(f"\n{title}")
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    print(f"{'split':7s} {'rb':>3s} {'frames':>6s} | {'macro base / suffix / CLAP':>27s} | "
          f"{'frame-wtd base / suffix / CLAP':>30s} | CLAP<base  CLAP<suffix")
    for split in ("hard", "normal"):
        rs = by[split]
        if not rs:
            continue
        n = sum(r["n"] for r in rs)
        macro = [sum(r[a] for r in rs) / len(rs) for a, _ in ARMS]
        fw = [sum(r[a] * r["n"] for r in rs) / n for a, _ in ARMS]
        c, b, s = ([r[a] for r in rs] for a in ("clap", "base", "suffix"))
        wb = sum(ci < bi for ci, bi in zip(c, b))
        ws = sum(ci < si for ci, si in zip(c, s))
        print(f"{split:7s} {len(rs):3d} {n:6d} | {macro[0]:7.3f} / {macro[1]:6.3f} / {macro[2]:6.3f}  | "
              f"{fw[0]:9.3f} / {fw[1]:6.3f} / {fw[2]:6.3f}    | "
              f"{wb:2d}/{len(rs)} p={wilcoxon(c, b):.3g}  {ws:2d}/{len(rs)} p={wilcoxon(c, s):.3g}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="OUTPUT_DIR of run_clap.sh")
    p.add_argument("--csv", help="write the per-roadblock table here")
    p.add_argument("--reference", help="per-roadblock CSV to compare against (same roadblocks)")
    args = p.parse_args()

    rows = load(args.root)
    if not rows:
        raise SystemExit(f"no result.json under {args.root}/*/*/")
    summarise(rows, f"{args.root}: {len({r['roadblock'] for r in rows})} roadblocks")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if args.reference:
        ref = list(csv.DictReader(open(args.reference)))
        mine = {(r["roadblock"], r["split"]) for r in rows}
        ref = [{**r, "n": int(r["n"]), **{a: float(r[a]) for a, _ in ARMS}}
               for r in ref if (r["roadblock"], r["split"]) in mine]
        summarise(ref, f"reference ({args.reference}), same roadblocks")


if __name__ == "__main__":
    main()
