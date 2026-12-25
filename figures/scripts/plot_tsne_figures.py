"""
Fig. 2 (a-c) and Fig. 5 of the CLAP paper: t-SNE plots drawn from stored
coordinates (../data/tsne_coords/<backbone>.json), sized at their printed width.

Needs only numpy + matplotlib.  Run:  python plot_tsne_figures.py [output_dir]
Writes locality_tsne_v2.pdf, locality_tsne_alpamayo_v2.pdf,
locality_tsne_drivevla_v2.pdf, locality_tsne_legend.pdf (the legend shared by
the three Fig. 2 panels) and locality_per_rb_tsne_v2.pdf (default output_dir: ..).
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Roadblock colours, spaced in lightness so they stay apart in grayscale.
_RB_PALETTE = [
    "#0B3C8C", "#FFC067", "#5DB85B", "#CF2A27",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]
_NORMAL_COLOR = "#4682B4"
_HARD_COLOR   = "#FF8A70"

# Everything is drawn at its printed size, so lengths and font sizes are in
# printed points (72 pt = 1 in).
TSNE_PANEL = (161.0, 94.0)     # Fig. 2 panel: 0.32\linewidth
LEGEND     = (504.0, 12.0)     # Fig. 2 shared legend: full text width
PER_RB_W   = 240.0             # Fig. 5: one column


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


def _paper_rc() -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  [_add_figure_font(Path(__file__).resolve().parents[1] / "fonts")],
        "font.size":        8,
        "axes.titlesize":   8.5,
        "axes.titleweight": "bold",
        "legend.fontsize":  8.5,
        "xtick.labelsize":  8,
        "ytick.labelsize":  8,
        "axes.linewidth":   0.6,
        "pdf.fonttype":     42,
        "ps.fonttype":      42,
    })


def _axes_pt(fig, x: float, y: float, w: float, h: float):
    """Add axes from a box in points; y is measured from the top of the figure."""
    fw, fh = fig.get_size_inches() * 72
    return fig.add_axes((x / fw, 1 - (y + h) / fh, w / fw, h / fh))


def _scatter(ax, Z: np.ndarray, hard: np.ndarray, color: str, scale: float = 1.0) -> None:
    """Normal frames as circles, challenging frames as black-edged stars."""
    if (~hard).any():
        ax.scatter(Z[~hard, 0], Z[~hard, 1], c=color, marker="o", s=(4.6 * scale) ** 2,
                   edgecolors="#595959", linewidths=0.25, zorder=3)
    if hard.any():
        ax.scatter(Z[hard, 0], Z[hard, 1], c=color, marker="*", s=(7.4 * scale) ** 2,
                   edgecolors="black", linewidths=0.45, zorder=3)


def _style_axes(ax, Z: np.ndarray, pad: float = 4.4) -> None:
    """Fit the data with `pad` points of margin; light grid and outside ticks."""
    fw, fh = ax.figure.get_size_inches() * 72
    box = ax.get_position()
    for size, lim, v in ((box.width * fw, ax.set_xlim, Z[:, 0]),
                         (box.height * fh, ax.set_ylim, Z[:, 1])):
        m = pad * np.ptp(v) / (size - 2 * pad)
        lim(v.min() - m, v.max() + m)
    ax.set_axisbelow(True)
    ax.grid(color="#d9d9d9", linewidth=0.4)
    ax.tick_params(width=0.5, length=2, pad=1.2)


def _drop_clipped_xticklabels(fig, ax) -> None:
    """Blank x tick labels that would run past the right edge of the figure."""
    fig.canvas.draw()
    for t in ax.get_xticklabels():
        if t.get_text() and t.get_window_extent().x1 > fig.bbox.x1:
            t.set_visible(False)


def _rb_colors(rb_idx_list: List[int], rb_names: List[str]) -> Dict[int, str]:
    return {idx: _RB_PALETTE[i % len(_RB_PALETTE)] for i, idx in enumerate(rb_idx_list)}


def _tsne(X: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    from sklearn.manifold import TSNE
    n = len(X)
    return TSNE(n_components=2, perplexity=min(perplexity, n - 1), max_iter=1000,
                random_state=seed, init="pca" if n >= 4 else "random").fit_transform(X)


def draw_tsne(
    Z: np.ndarray,              # [N, 2] t-SNE coordinates
    rb_indices: np.ndarray,     # [N]  integer RB index
    hard_mask: np.ndarray,      # [N]  bool, True = hard frame
    rb_names: List[str],        # name for each unique RB index (in sorted order)
    out_path: Path,
) -> None:
    """Joint t-SNE panel coloured by roadblock; its legend is `draw_tsne_legend`."""
    _paper_rc()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    unique_rbs = sorted(np.unique(rb_indices))
    colors     = _rb_colors(unique_rbs, rb_names)

    w, h = TSNE_PANEL
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax  = _axes_pt(fig, 19, 1.5, w - 20.5, h - 12.5)
    for rb_idx in unique_rbs:
        m = rb_indices == rb_idx
        _scatter(ax, Z[m], hard_mask[m], colors[rb_idx])

    # Arrow from each roadblock's centroid to the centroid of its augmented
    # sibling ("{name}_{variant}"), if present.
    name_to_idx = {rb_names[ri]: ri for ri in unique_rbs if ri < len(rb_names)}
    for ri in unique_rbs:
        if ri >= len(rb_names):
            continue
        orig_name = rb_names[ri]
        for aug_name, aug_idx in name_to_idx.items():
            if aug_idx == ri or not aug_name.startswith(orig_name + "_"):
                continue
            orig_pts = Z[rb_indices == ri]
            aug_pts  = Z[rb_indices == aug_idx]
            if len(orig_pts) == 0 or len(aug_pts) == 0:
                continue
            ax.annotate("", xy=aug_pts.mean(axis=0), xytext=orig_pts.mean(axis=0),
                        arrowprops=dict(arrowstyle="->", color=colors[ri], lw=1.0,
                                        alpha=0.9, shrinkA=2, shrinkB=2),
                        zorder=5)
    _style_axes(ax, Z)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    _drop_clipped_xticklabels(fig, ax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def draw_tsne_legend(rb_names: List[str], out_path: Path) -> None:
    """One-row legend shared by the Fig. 2 panels: roadblock colours, frame types."""
    _paper_rc()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(LEGEND[0] / 72, LEGEND[1] / 72))
    common = dict(frameon=False, borderpad=0, borderaxespad=0, handleheight=0.8,
                  handletextpad=0.35, columnspacing=1.2)
    colors = _rb_colors(list(range(len(rb_names))), rb_names)
    fig.add_artist(fig.legend(
        handles=[Patch(facecolor=colors[i], edgecolor="#4d4d4d", linewidth=0.4, label=n)
                 for i, n in enumerate(rb_names)],
        loc="center left", bbox_to_anchor=(0.012, 0.5), ncol=len(rb_names),
        handlelength=1.05, **common))
    fig.legend(
        handles=[Line2D([0], [0], marker="o", color="#808080", markeredgecolor="#595959",
                        markeredgewidth=0.25, markersize=5.3, linestyle="None", label="Normal"),
                 Line2D([0], [0], marker="*", color="#404040", markeredgecolor="black",
                        markeredgewidth=0.45, markersize=8.5, linestyle="None", label="Challenging")],
        loc="center right", bbox_to_anchor=(0.988, 0.5), ncol=2, handlelength=0.9, **common)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def draw_per_rb_tsne(
    panels: List[Tuple[str, Optional[np.ndarray], np.ndarray]],  # (name, Z or None, hard mask)
    out_path: Path,
) -> None:
    """One t-SNE subplot per roadblock: challenging (★) vs normal (●)."""
    _paper_rc()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    # Panel boxes in points: two columns, one row every ROW_H points.
    ncols, PANEL_W, PANEL_H, ROW_H, TOP = 2, 99.0, 41.0, 67.0, 24.0
    COL_X = (18.0, 140.0)
    nrows = (len(panels) + ncols - 1) // ncols
    fig = plt.figure(figsize=(PER_RB_W / 72, (16 + ROW_H * nrows) / 72))
    for i, (name, Z, h) in enumerate(panels):
        ax = _axes_pt(fig, COL_X[i % ncols], TOP + ROW_H * (i // ncols), PANEL_W, PANEL_H)
        if Z is None:
            ax.set_title(f"{name} (too few points)")
            ax.axis("off")
            continue
        _scatter(ax, Z[~h], h[~h], _NORMAL_COLOR, 0.95)
        _scatter(ax, Z[h],  h[h],  _HARD_COLOR,   0.95)
        ax.set_title(name, pad=3)
        _style_axes(ax, Z)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 4, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 4, 5, 10]))
        _drop_clipped_xticklabels(fig, ax)

    fig.legend(handles=[
        Line2D([0], [0], marker="o", color=_NORMAL_COLOR, markeredgecolor="#595959",
               markeredgewidth=0.25, markersize=5.5, linestyle="None", label="Normal"),
        Line2D([0], [0], marker="*", color=_HARD_COLOR, markeredgecolor="black",
               markeredgewidth=0.45, markersize=8.9, linestyle="None", label="Challenging"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9,
        borderpad=0, borderaxespad=0.1, handlelength=0.9, handletextpad=0.4,
        columnspacing=1.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300)
    plt.close(fig)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent
    for backbone, suffix in (("recogdrive", ""), ("alpamayo", "_alpamayo"), ("drivevla", "_drivevla")):
        d = json.load(open(here.parent / "data" / "tsne_coords" / f"{backbone}.json"))
        j = d["joint"]
        draw_tsne(np.stack([j["x"], j["y"]], 1), np.array(j["rb"]), np.array(j["hard"]),
                  d["rb_names"], out / f"locality_tsne{suffix}_v2.pdf")
        if "per_rb" in d:
            draw_per_rb_tsne([(p["name"], np.stack([p["x"], p["y"]], 1), np.array(p["hard"]))
                              for p in d["per_rb"]],
                             out / f"locality_per_rb_tsne{suffix}_v2.pdf")
    draw_tsne_legend(d["rb_names"], out / "locality_tsne_legend.pdf")
