"""Shared figure style: palette, sizes and small helpers for the paper figures (2026-10-08).

Palette: the validated categorical slots of the dataviz reference palette, light mode (print), checked with
validate_palette.js on all pairs (blue / aqua / red / violet: normal-vision floor 16.3; red-aqua CVD separation 6.9,
legal with the direct labels every series has; aqua below 3:1 contrast, so every series is labelled directly). Orange is
kept out of the network palette: in Fig. 1 it marks the manipulations. Colour follows the entity in every figure: B
blue, structured 45 aqua, unstructured 64 red, unstructured 45 violet; the memoryless control is a neutral reference. Within one
network's panel the targets are small multiples, never colours. Ordered magnitudes (buffer length, alpha, checkpoint)
use one hue from light to dark.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#ffffff"   # white since 17 Oct: the figures sit on the white page (was #fcfcfb)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

MAP_COLOURS = {"B": "#2a78d6", "s45": "#1baf7a", "u64": "#e34948", "u45": "#4a3aa7"}
# Display names (11 Oct): the reference map "B" is structured 64, so the four maps read as structure x density; the
# internal label "B" stays in the data. Short forms for ticks and tight spots.
MAP_NAMES = {"B": "structured 64", "s45": "structured 45", "u64": "unstructured 64", "u45": "unstructured 45"}
MAP_SHORT = {"B": "s64", "s45": "s45", "u64": "u64", "u45": "u45"}
MAP_LABELS = {"B": "B (structured 64)", "s45": "structured 45", "u64": "unstructured 64", "u45": "unstructured 45"}
CONTROL = MUTED                       # memoryless control, placebo, noop: references, not series
BLUE_RAMP = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # light -> dark, steps 200-700

MM = 1 / 25.4
DOUBLE = 7.0                          # full text width in inches (see PAGE_WIDTH)
SINGLE = 89 * MM


# The journal asks for Arial or Helvetica; Liberation Sans has Arial's metrics and Nimbus Sans is a Helvetica clone.
FONTS = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans"]


def sans_font():
    """The first of FONTS that matplotlib can find; stops rather than fall back to another face."""
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in FONTS:
        if name in available:
            return name
    raise SystemExit(f"none of {FONTS} is installed; install one (e.g. fonts-liberation) before rendering figures")


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [sans_font()],
        "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 1.0, "lines.markersize": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.4, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK,
    })


def panel_label(ax, letter, x=-0.28, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom", ha="left")


def seeds_and_mean(ax, x, values_by_x, colour, label=None, jitter=0.0, marker="o"):
    """Seed values as small open dots, their mean as a line: x positions, {x: [values]}."""
    import numpy as np
    xs = list(x)
    means = [np.mean(values_by_x[v]) for v in xs]
    for i, v in enumerate(xs):
        vals = values_by_x[v]
        ax.scatter([i + jitter] * len(vals) if isinstance(v, str) else [v] * len(vals), vals, s=6, facecolor="none",
                   edgecolor=colour, linewidth=0.6, zorder=3)
    pos = list(range(len(xs))) if isinstance(xs[0], str) else xs
    ax.plot([p + jitter for p in pos] if isinstance(xs[0], str) else pos, means, color=colour, marker=marker,
            markersize=3, linewidth=1.0, zorder=4, label=label)
    return means


PAGE_WIDTH = 7.0   # inches: the journal's full text width; every figure is saved at exactly this width


def save(fig, path, width=PAGE_WIDTH):
    """Save at exactly `width` inches: the content's tight box, padded evenly left and right to the width, so all
    figures share one scale and their 6-7 pt text keeps its size in print. Refuses content wider than the page."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.02)
    if tight.width > width + 1e-3:
        raise SystemExit(f"{path}: content is {tight.width:.2f} in wide, more than the page ({width} in)")
    extra = (width - tight.width) / 2
    box = Bbox.from_extents(tight.x0 - extra, tight.y0, tight.x1 + extra, tight.y1)
    fig.savefig(path, bbox_inches=box)
    print(f"{os.path.basename(path)}: {width:.2f} x {box.height:.2f} in, content {tight.width:.2f} in wide")
    plt.close(fig)
