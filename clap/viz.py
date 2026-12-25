"""
viz.py — Per-roadblock and macro-level result visualisation.

Functions
---------
plot_roadblock_results   Three plots per roadblock (per-frame, aggregate, delta).
write_aggregate_summary  CSV, macro-average table, and macro-level plots for a
                         batch of roadblock results.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ── Per-roadblock plots ───────────────────────────────────────────────────────

def plot_roadblock_results(result: Dict, out_dir: Path) -> None:
    """
    Generate three plots for one roadblock's evaluation results:

      1. per_frame_ade.png   — per-frame ADE grouped bars (base/CLAP/baseline)
      2. aggregate_ade.png   — aggregate grouped bars by hard/normal/all
      3. delta_ade.png       — ΔADE improvement chart
    """
    rb_id     = result["roadblock_id"]
    test_data = result["test"]
    aggregate = result["aggregate"]

    hard_toks   = sorted([t for t, d in test_data.items() if d["label"] == "hard"])
    normal_toks = sorted([t for t, d in test_data.items() if d["label"] == "normal"])
    ordered     = hard_toks + normal_toks
    n           = len(ordered)
    if n == 0:
        return

    def _safe(lst):
        return [v if v is not None else float("nan") for v in lst]

    has_notice = any(test_data[t].get("notice_ade") is not None for t in ordered)
    base_vals     = _safe([test_data[t]["base_ade"]     for t in ordered])
    clap_vals     = _safe([test_data[t]["clap_ade"]     for t in ordered])
    baseline_vals = _safe([test_data[t]["baseline_ade"] for t in ordered])
    notice_vals   = _safe([test_data[t].get("notice_ade") for t in ordered]) if has_notice else []

    x      = np.arange(n)
    series = [
        ("Base (no suffix)", base_vals, "#5b9bd5"),
        ("CLAP (PA+PB)", clap_vals, "#ed7d31"),
        ("Baseline suffix", baseline_vals, "#a9d18e"),
    ]
    if has_notice:
        series.append(("Explicit notice", notice_vals, "#ffc000"))
    w = 0.8 / len(series)

    # 1. Per-frame ADE
    fig, ax = plt.subplots(figsize=(max(12, n * 0.6), 6))
    offsets = np.linspace(-(len(series) - 1) / 2, (len(series) - 1) / 2, len(series)) * w
    for offset, (label, vals, color) in zip(offsets, series):
        ax.bar(x + offset, vals, w, color=color, label=label, alpha=0.85)
    if hard_toks and normal_toks:
        ax.axvline(x=len(hard_toks) - 0.5, color="red", linestyle="--", linewidth=1.2,
                   label="hard|normal boundary")
        ax.axvspan(-0.5, len(hard_toks) - 0.5, alpha=0.04, color="red")
    hard_set = set(hard_toks)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{'H' if t in hard_set else 'N'}:{t[-6:]}" for t in ordered],
        rotation=45, ha="right", fontsize=7,
    )
    ax.set_ylabel("ADE (m)")
    ax.set_title(f"Roadblock {rb_id} — Per-frame ADE  "
                 f"(hard={len(hard_toks)}, normal={len(normal_toks)})")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "per_frame_ade.png", dpi=130)
    plt.close(fig)

    # 2. Aggregate ADE
    groups = ["hard", "normal", "all"]
    x2     = np.arange(len(groups))
    base_a = [aggregate[g]["base_ade"]     for g in groups]
    clap_a = [aggregate[g]["clap_ade"]     for g in groups]
    bl_a   = [aggregate[g]["baseline_ade"] for g in groups]
    notice_a = [aggregate[g].get("notice_ade", float("nan")) for g in groups] if has_notice else []

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    agg_series = [
        ("Base", base_a, "#5b9bd5"),
        ("CLAP (PA+PB)", clap_a, "#ed7d31"),
        ("Baseline suffix", bl_a, "#a9d18e"),
    ]
    if has_notice:
        agg_series.append(("Explicit notice", notice_a, "#ffc000"))
    for offset, (label, vals, color) in zip(offsets, agg_series):
        ax2.bar(x2 + offset, vals, w, color=color, label=label, alpha=0.85)
    for xi in range(len(groups)):
        for vals, offset in zip([s[1] for s in agg_series], offsets):
            val = vals[xi]
            if np.isfinite(val):
                ax2.text(xi + offset, val + 0.005, f"{val:.3f}",
                         ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=11)
    ax2.set_ylabel("Mean ADE (m)")
    ax2.set_title(f"Roadblock {rb_id} — Aggregate ADE")
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "aggregate_ade.png", dpi=130)
    plt.close(fig2)

    # 3. ΔADE improvement
    delta_clap = _safe([test_data[t]["delta_clap"] for t in ordered])
    delta_bl   = _safe([test_data[t]["delta_base"] for t in ordered])
    delta_notice = _safe([test_data[t].get("delta_notice") for t in ordered]) if has_notice else []

    if has_notice:
        fig3, axes = plt.subplots(3, 1, figsize=(max(12, n * 0.6), 11), sharex=True)
        delta_rows = [
            (axes[0], delta_clap, "CLAP (PA+PB)", "#ed7d31", "#c00000"),
            (axes[1], delta_bl, "Baseline suffix", "#a9d18e", "#ff0000"),
            (axes[2], delta_notice, "Explicit notice", "#ffc000", "#ff6f00"),
        ]
    else:
        fig3, axes = plt.subplots(2, 1, figsize=(max(12, n * 0.6), 8), sharex=True)
        delta_rows = [
            (axes[0], delta_clap, "CLAP (PA+PB)", "#ed7d31", "#c00000"),
            (axes[1], delta_bl, "Baseline suffix", "#a9d18e", "#ff0000"),
        ]
    for ax3, deltas, method_label, color_imp, color_wors in delta_rows:
        bar_colors = [color_imp if (np.isfinite(d) and d < 0) else color_wors
                      for d in deltas]
        ax3.bar(x, deltas, 0.55, color=bar_colors, alpha=0.85)
        ax3.axhline(0, color="black", linewidth=0.8)
        if hard_toks and normal_toks:
            ax3.axvline(x=len(hard_toks) - 0.5, color="red", linestyle="--", linewidth=1.2)
            ax3.axvspan(-0.5, len(hard_toks) - 0.5, alpha=0.04, color="red")
        ax3.set_ylabel("ΔADE (m)  [−=better]")
        ax3.set_title(f"{method_label}  ΔADE vs base")
        ax3.grid(True, axis="y", alpha=0.3)
        ax3.legend(handles=[
            mpatches.Patch(color=color_imp,  label="Improvement (Δ<0)"),
            mpatches.Patch(color=color_wors, label="Worse (Δ>0)"),
        ], fontsize=8)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(
        [f"{'H' if t in hard_set else 'N'}:{t[-6:]}" for t in ordered],
        rotation=45, ha="right", fontsize=7,
    )
    plt.suptitle(f"Roadblock {rb_id} — ΔADE improvement", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "delta_ade.png", dpi=130)
    plt.close(fig3)

    print(f"    Plots saved to {out_dir}/{{per_frame_ade,aggregate_ade,delta_ade}}.png")


# ── Aggregate summary (CSV + macro plots) ────────────────────────────────────

def write_aggregate_summary(all_results: List[Dict], out_root: Path) -> None:
    """
    Write aggregate_results.csv, print macro-average table, save macro-level
    PNG plots, and write macro_summary.json for a list of roadblock results.
    """
    # CSV
    csv_path   = out_root / "aggregate_results.csv"
    fieldnames = [
        "roadblock_id", "n_train_hard", "n_train_normal", "n_test",
        "hard_base", "hard_clap", "hard_delta_clap",
        "hard_baseline", "hard_delta_baseline",
        "hard_notice", "hard_delta_notice",
        "normal_base", "normal_clap", "normal_delta_clap",
        "normal_baseline", "normal_delta_baseline",
        "normal_notice", "normal_delta_notice",
        "all_base", "all_clap", "all_delta_clap",
        "all_baseline", "all_delta_baseline",
        "all_notice", "all_delta_notice",
    ]
    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            row = {
                "roadblock_id":   r["roadblock_id"],
                "n_train_hard":   r["n_train_hard"],
                "n_train_normal": r["n_train_normal"],
                "n_test":         r["n_test"],
            }
            for grp in ["hard", "normal", "all"]:
                agg = r["aggregate"][grp]
                row[f"{grp}_base"]           = agg["base_ade"]
                row[f"{grp}_clap"]           = agg["clap_ade"]
                row[f"{grp}_delta_clap"]     = agg["delta_clap"]
                row[f"{grp}_baseline"]       = agg["baseline_ade"]
                row[f"{grp}_delta_baseline"] = agg["delta_base"]
                row[f"{grp}_notice"]         = agg.get("notice_ade")
                row[f"{grp}_delta_notice"]   = agg.get("delta_notice")
            writer.writerow(row)
    print(f"Aggregate CSV: {csv_path}")

    has_notice = any("notice_ade" in r["aggregate"].get("all", {}) for r in all_results)

    # Macro-average helper
    def _macro(key: str, grp: str) -> float:
        vals = []
        for r in all_results:
            val = r["aggregate"][grp].get(key, float("nan"))
            if isinstance(val, float) and np.isnan(val):
                continue
            vals.append(val)
        return float(np.mean(vals)) if vals else float("nan")

    # Print table
    n = len(all_results)
    print(f"\n  Macro-average across {n} roadblocks")
    header = f"  {'Group':8s} {'Base':>8} {'CLAP':>8} {'ΔCLAP':>8} {'Baseline':>10} {'ΔBaseline':>10}"
    if has_notice:
        header += f" {'Notice':>8} {'ΔNotice':>9}"
    print(header)
    for grp in ["hard", "normal", "all"]:
        row = (f"  {grp:8s} "
               f"{_macro('base_ade',    grp):>8.4f} "
               f"{_macro('clap_ade',    grp):>8.4f} "
               f"{_macro('delta_clap',  grp):>+8.4f} "
               f"{_macro('baseline_ade',grp):>10.4f} "
               f"{_macro('delta_base',  grp):>+10.4f}")
        if has_notice:
            row += (f" {_macro('notice_ade', grp):>8.4f} "
                    f"{_macro('delta_notice', grp):>+9.4f}")
        print(row)

    # macro_summary.json
    macro = {grp: {
        "base_ade":     _macro("base_ade",     grp),
        "clap_ade":     _macro("clap_ade",     grp),
        "delta_clap":   _macro("delta_clap",   grp),
        "baseline_ade": _macro("baseline_ade", grp),
        "delta_base":   _macro("delta_base",   grp),
        **({"notice_ade": _macro("notice_ade", grp),
            "delta_notice": _macro("delta_notice", grp)}
           if has_notice else {}),
    } for grp in ["hard", "normal", "all"]}
    with open(out_root / "macro_summary.json", "w") as f:
        json.dump(macro, f, indent=2)
    print(f"Macro summary: {out_root / 'macro_summary.json'}")

    # Macro ADE bar chart
    try:
        groups = ["hard", "normal", "all"]
        x_pos  = np.arange(len(groups))
        w = 0.8 / (4 if has_notice else 3)
        offsets = np.linspace(-(3 if has_notice else 2) / 2, (3 if has_notice else 2) / 2, 4 if has_notice else 3) * w
        base_m = [_macro("base_ade", g) for g in groups]
        clap_m = [_macro("clap_ade", g) for g in groups]
        bl_m   = [_macro("baseline_ade", g) for g in groups]
        plot_series = [
            ("Base", base_m, "#5b9bd5"),
            ("CLAP (PA+PB)", clap_m, "#ed7d31"),
            ("Baseline suffix", bl_m, "#a9d18e"),
        ]
        if has_notice:
            notice_m = [_macro("notice_ade", g) for g in groups]
            plot_series.append(("Explicit notice", notice_m, "#ffc000"))

        fig_m, ax_m = plt.subplots(figsize=(9, 5))
        for offset, (label, vals, color) in zip(offsets, plot_series):
            ax_m.bar(x_pos + offset, vals, w, color=color, label=label, alpha=0.85)
        for xi in range(len(groups)):
            for vals, offset in zip([s[1] for s in plot_series], offsets):
                val = vals[xi]
                if np.isfinite(val):
                    ax_m.text(xi + offset, val + 0.003, f"{val:.3f}",
                              ha="center", va="bottom", fontsize=9)
        ax_m.set_xticks(x_pos)
        ax_m.set_xticklabels(groups, fontsize=12)
        ax_m.set_ylabel("Mean ADE (m)")
        ax_m.set_title(f"Macro-average ADE across {n} roadblocks")
        ax_m.legend(fontsize=10)
        ax_m.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_root / "macro_aggregate_ade.png", dpi=130)
        plt.close(fig_m)
        print(f"Macro plot: {out_root / 'macro_aggregate_ade.png'}")

        # Macro ΔADE bar chart
        dc_m = [_macro("delta_clap", g) for g in groups]
        db_m = [_macro("delta_base", g) for g in groups]
        delta_series = [
            ("ΔCLAP", dc_m, "#ed7d31", "#c00000"),
            ("ΔBaseline", db_m, "#a9d18e", "#ff0000"),
        ]
        if has_notice:
            dn_m = [_macro("delta_notice", g) for g in groups]
            delta_series.append(("ΔNotice", dn_m, "#ffc000", "#ff6f00"))
        w_d = 0.8 / len(delta_series)
        offsets_d = np.linspace(-(len(delta_series) - 1) / 2, (len(delta_series) - 1) / 2, len(delta_series)) * w_d

        fig_d, ax_d = plt.subplots(figsize=(9, 5))
        for offset, (label, vals, color_imp, color_wors) in zip(offsets_d, delta_series):
            ax_d.bar(
                x_pos + offset,
                vals,
                w_d,
                color=[(color_imp if d < 0 else color_wors) for d in vals],
                label=label,
                alpha=0.85,
            )
        ax_d.axhline(0, color="black", linewidth=0.8)
        for xi in range(len(groups)):
            for vals, offset in zip([s[1] for s in delta_series], offsets_d):
                val = vals[xi]
                if np.isfinite(val):
                    ax_d.text(xi + offset,
                              val + (0.002 if val >= 0 else -0.006),
                              f"{val:+.3f}", ha="center", va="bottom", fontsize=9)
        ax_d.set_xticks(x_pos)
        ax_d.set_xticklabels(groups, fontsize=12)
        ax_d.set_ylabel("ΔADE (m)  [−=better]")
        ax_d.set_title(f"Macro-average ΔADE across {n} roadblocks")
        ax_d.legend(fontsize=10)
        ax_d.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_root / "macro_delta_ade.png", dpi=130)
        plt.close(fig_d)
        print(f"Macro delta plot: {out_root / 'macro_delta_ade.png'}")

    except Exception as e:
        print(f"WARNING: macro plot generation failed — {e}")
