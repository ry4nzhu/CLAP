"""
Per-roadblock vs. merged soft-suffix optimization, averaged across NAVSIM roadblocks.

Produces Fig. 4 of the CLAP paper: scope_motivation_avg_v2.{pdf,png}
Run:  python plot_roadblock_motivation.py [output_dir]      (default: ..)

Each group (challenging frames / normal frames) shows three bars:
  - Base (frozen RecogDrive, no prompt)
  - Merged suffix (one prompt optimized over pooled hard frames from all roadblocks)
  - Per-roadblock suffix (one prompt per roadblock, optimized on its own hard frames)

Absolute ADE values are annotated above each bar, with the percent change vs.
the base inside the non-base bars.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- Data: means across the 4 roadblocks --------------------------------------
# (challenging-frame ADE, normal-frame ADE) in meters
hard_base,   hard_merged,   hard_per_rb   = 1.585, 1.430, 1.317
normal_base, normal_merged, normal_per_rb = 1.145, 1.202, 1.011

# --- Style --------------------------------------------------------------------
# The figure is drawn at its printed size (\linewidth of one AAAI column), so
# every font size and length below is in printed points.
W_PT, H_PT = 240.0, 112.0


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


plt.rcParams.update({
    "font.family":     "sans-serif",
    "font.sans-serif": [_add_figure_font(Path(__file__).resolve().parents[1] / "fonts")],
    "font.size":       8,
    "axes.labelsize":  9,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8,
    "axes.linewidth":  0.7,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "pdf.fonttype":      42,   # TrueType, not Type 3 (AAAI)
    "ps.fonttype":       42,
})

# Light / medium / dark, so the bars stay apart in grayscale.
COLOR_BASE   = "#D1D1D1"
COLOR_MERGED = "#7DB8E0"
COLOR_PER_RB = "#A84300"

groups = ["Challenging frames", "Normal frames"]
# (legend label, colour, colour of the text inside the bar, values per group)
series = [
    ("Base (no prompt)", COLOR_BASE,   "black", [hard_base,   normal_base]),
    ("Merged",           COLOR_MERGED, "black", [hard_merged, normal_merged]),
    ("Per-roadblock",    COLOR_PER_RB, "white", [hard_per_rb, normal_per_rb]),
]

# --- Build the figure ---------------------------------------------------------
fig = plt.figure(figsize=(W_PT / 72, H_PT / 72))
left, right, bottom, top = 31, 1, 12.5, 16          # margins
ax = fig.add_axes((left / W_PT, bottom / H_PT,
                   (W_PT - left - right) / W_PT, (H_PT - bottom - top) / H_PT))

BAR_W, GROUP_GAP, PAD = 31.5, 12.0, 4.0             # x axis is in points
ax.set_xlim(0, W_PT - left - right)
ax.set_ylim(0, 1.8)

centers = []
for g in range(len(groups)):
    x0 = PAD + g * (len(series) * BAR_W + GROUP_GAP)
    centers.append(x0 + len(series) * BAR_W / 2)
    base = series[0][3][g]
    for b, (_, color, inside, vals) in enumerate(series):
        v, xc = vals[g], x0 + (b + 0.5) * BAR_W
        ax.bar(xc, v, BAR_W, color=color, edgecolor="black", linewidth=0.5)
        ax.annotate(f"{v:.3f}", (xc, v), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="baseline", fontsize=8)
        if b:
            pct  = 100.0 * (v - base) / base        # negative => improvement
            sign = "\u2212" if pct < 0 else "+"
            ax.annotate(f"{sign}{abs(pct):.1f}%", (xc, v), xytext=(0, -11),
                        textcoords="offset points", ha="center", va="baseline",
                        fontsize=8, fontweight="bold", color=inside)

# --- Axes & legend ------------------------------------------------------------
ax.set_xticks(centers, groups)
ax.tick_params(axis="x", length=0, pad=2.5)
ax.set_yticks([0, 0.5, 1.0, 1.5])
ax.yaxis.set_major_formatter("{x:.1f}")
ax.tick_params(axis="y", width=0.5, length=2, pad=1.5)
fig.text(10 / W_PT, (bottom + (H_PT - bottom - top) / 2) / H_PT, "ADE (m)",
         rotation=90, ha="right", va="center", fontsize=9, rotation_mode="default")

fig.legend(handles=[Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=n)
                    for n, c, _, _ in series],
           loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=len(series),
           frameon=False, borderpad=0, borderaxespad=0.15, handlelength=1.3,
           handleheight=0.82, handletextpad=0.35, columnspacing=1.2)

# --- Save ---------------------------------------------------------------------
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
out.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"scope_motivation_avg_v2.{ext}", dpi=300)
    print(f"Saved: {out / f'scope_motivation_avg_v2.{ext}'}")
