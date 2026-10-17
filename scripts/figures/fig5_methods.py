"""Fig. 5 (Methods): where each probe and intervention acts in the network, and how each design is timed.

    fig5_methods.py --data <figdata/fig5 from figdata_fig5.py: map_<tag>.csv> --out <pdf>

Layout of 15 October (hybrid; only the methods behind the main-text results, Mathis):
  (a) the network unrolled over three steps (obs -> tile and entity encoders -> projection -> LSTM with gates i, f, g, o
      and the cell state c -> heads; at step t the hook on c writes c + delta and recomputes h), lettered markers where
      each method acts, the letter of the panel that details it (one key, not numbers and letters; Mathis, 15 Oct):
      probes read c with an input X (b); edits enter at the hook (c-e); patches change the agent's own water or food
      value in the observation (f); retention perturbs c and reads it H steps later (g);
  (b-g) one card per method: (b) the probe contrast; (c) the read-out and the minimal edit in the
      states' metric, with the blind write; (d) the fade held against a shadow copy, alpha ladder, rotated and blind
      arms; (e) the position edit, released, held, sham and placebo; (f) the observation patch and the pre-return
      replay; (g) the retention replay;
  (h) one recorded map per map type (real maps, figdata_fig5.py), to scale;
  (i) the study design: seeds and checkpoints per map.
Everything but the maps is schematic, drawn from the constants of the Methods (16-step holds, the alpha ladder, the
12-cell shift, leads 12 and 4, horizon H, the 10 s.d. cap). Colours shared with Fig. 1: reading blue, writing into the
state orange, the patched observation light blue, the unedited run and the shadow copy dark grey. The canvas is one
axes in millimetres (y down); timelines and maps are inset axes placed in the same millimetres.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style as st
from fig1 import ACT, AGENT, NATURAL, TILE_CMAP, badge

W_MM, H_MM = 176.0, 216.0
READ = st.BLUE_RAMP[3]          # probes and read-outs
WRITE = ACT                     # edits into the state
PATCH = st.BLUE_RAMP[1]         # the patched observation (as Fig. 1c)
TRUE = "#c9c7bf"                # the agent's true level behind a patch (as Fig. 1c)
BOX = "#f1f0ec"                 # network blocks
FS, FS_SMALL = 6.0, 5.4
HOLD = 16                       # steps a fade or a held position edit is held
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SHIFT = 12                      # cells, position edit
MAPS = (("s64", "structured 64"), ("s45", "structured 45"), ("u64", "unstructured 64"), ("u45", "unstructured 45"))
# the original generator is used only in the supplement (Mathis, 15 Oct: main figures show main-text material only)
# study design (Methods, Study Design): per map, the seeds at update 2,000, the seeds along training (updates 25-2,000)
# and the longer-training check at 5,000
DESIGN = (("structured 64", "1-5", "1-3", "1"), ("structured 45", "1-5", "1-3", "1"),
          ("unstructured 64", "1-5", "1-3", "1"), ("unstructured 45", "1-5", "1-3", "1"))


def inset(fig, x, y, w, h):
    """An axes at x, y (top left), w x h millimetres of the canvas."""
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def block(ax, x, y, w, h, text="", fc=BOX, ec=st.AXIS, fs=FS_SMALL, colour=None, lw=0.6, round_=0.8, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=fc, ec=ec, lw=lw,
                                zorder=3))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=colour or st.INK, zorder=4,
                fontweight=weight)


def arrow(ax, p0, p1, colour=st.INK2, lw=0.6, ls="-", head=4, zorder=2,
          rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=colour, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=zorder, connectionstyle=f"arc3,rad={rad}"))


def text(ax, x, y, s, fs=FS_SMALL, ha="left", va="center", colour=None, **kw):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=colour or st.INK, zorder=6, **kw)


def mark(ax, x, y, k):
    badge(ax, x, y, k, r=1.7)


def letter(ax, x, y, s):
    ax.text(x, y, s, fontsize=8, fontweight="bold", color=st.INK, ha="left", va="top", zorder=10)


def card(ax, x, y, w, h, panel, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=st.GRID,
                                lw=0.6, zorder=0))
    ax.text(x + 3.0, y + 4.2, panel, fontsize=8, fontweight="bold", color=st.INK, ha="left", va="center", zorder=10)
    text(ax, x + 7.0, y + 4.2, title, fs=FS, weight="bold")   # the letter inside, before the title (Mathis, 15 Oct)


def timeline_axes(fig, x, y, w, h, xlim, xlabel, ylabel=None):
    t = inset(fig, x, y, w, h)
    t.set_xlim(*xlim)
    t.grid(False)
    t.tick_params(labelsize=FS_SMALL, length=1.5, pad=1)
    t.set_xlabel(xlabel, fontsize=FS_SMALL, labelpad=1)
    if ylabel:
        t.set_ylabel(ylabel, fontsize=FS_SMALL, labelpad=1)
    t.set_facecolor("white")
    return t


# --- a: the network over three steps ----------------------------------------------------------------------------------
def network(ax):
    letter(ax, 0.3, 0.5, "a")
    cols = {"t−1": 18.0, "t": 58.0, "t+1": 98.0}   # x of each column's left edge
    cw = 30.0
    for name, x0 in cols.items():
        xc = x0 + cw / 2
        block(ax, x0, 3, cw, 5, "move · style · target · value", fs=FS_SMALL)
        # LSTM cell: gates and the cell-state wire
        block(ax, x0, 17, cw, 15, fc="white", ec=st.INK2, lw=0.7)
        text(ax, x0 + 1.2, 18.8, "LSTM (64)", fs=FS_SMALL, colour=st.MUTED)
        for i, g in enumerate("ifgo"):
            block(ax, x0 + 3 + i * 6.6, 21.3, 4.6, 3.6, g, fc=BOX, fs=FS_SMALL, round_=0.5)
        if name != "t":                            # at t the heads read h recomputed at the hook (below)
            arrow(ax, (xc, 17), (xc, 8))
            text(ax, xc + 0.8, 12.5, "h", fs=FS_SMALL)
        ax.plot([x0, x0 + cw], [28.6, 28.6], color=NATURAL, lw=0.9, zorder=4)
        text(ax, x0 + cw - 2.5, 30.3, "c", fs=FS_SMALL)
        block(ax, x0 + 4, 35, cw - 8, 3.6, "projection")
        arrow(ax, (xc, 35), (xc, 32))
        block(ax, x0, 41, cw / 2 - 0.8, 3.6, "tile enc.")
        block(ax, x0 + cw / 2 + 0.8, 41, cw / 2 - 0.8, 3.6, "entity enc.")
        arrow(ax, (x0 + cw / 4, 41), (x0 + cw / 4 + 3, 38.6))
        arrow(ax, (x0 + 3 * cw / 4, 41), (x0 + 3 * cw / 4 - 3, 38.6))
        # the observation: 3x3 tiles and the own entity row with health, food and water
        tiles = np.array([[2, 2, 1], [2, 2, 2], [4, 2, 2]])
        for r in range(3):
            for c in range(3):
                ax.add_patch(Rectangle((x0 + 2 + c * 2.2, 47.5 + r * 2.2), 2.2, 2.2,
                                       fc=TILE_CMAP(tiles[r, c] / 5.0), ec="white", lw=0.3, zorder=3))
        for j, (lab, fill) in enumerate((("health", 0.8), ("food", 0.6), ("water", 0.7))):
            yy = 47.6 + j * 2.3
            ax.add_patch(Rectangle((x0 + 17, yy), 11, 1.6, fc="white", ec=st.AXIS, lw=0.4, zorder=3))
            patched = name == "t" and lab == "water"
            ax.add_patch(Rectangle((x0 + 17, yy), 11 * (0.1 if patched else fill), 1.6,
                                   fc=PATCH if patched else "#9b9a93", ec="none", zorder=4))
            if patched:
                ax.add_patch(Rectangle((x0 + 17, yy), 11 * fill, 1.6, fc="none", ec=TRUE, lw=0.6, ls=(0, (1, 1)),
                                       zorder=5))
            text(ax, x0 + 16.4, yy + 0.8, lab[0].upper(), fs=4.6, ha="right", colour=st.MUTED)
        arrow(ax, (x0 + 5.3, 47.5), (x0 + 5.3, 44.6))
        arrow(ax, (x0 + 22.5, 47.5), (x0 + 22.5, 44.6))
        text(ax, xc, 57.5, name, fs=FS, ha="center", colour=st.MUTED)
    # recurrence: c and h carried to the next step
    xs = list(cols.values())
    xh = cols["t"] + cw + 3.5                     # the hook of step t, on c where it leaves the cell
    for a, b in zip(xs[:-1], xs[1:]):
        ax.plot([a + cw, b], [28.6, 28.6], color=NATURAL, lw=0.9, zorder=2)
        start = xh if a == cols["t"] else a + cw    # after the hook, h is the recomputed one
        col = WRITE if a == cols["t"] else st.INK2
        arrow(ax, (start, 19.5), (b, 19.5), lw=0.6, colour=col)
        text(ax, (start + b) / 2, 18.2, "h", fs=FS_SMALL, ha="center", colour=col)
    text(ax, 10.5, 28.6, "c", fs=FS_SMALL, ha="right")
    ax.plot([13, 18], [28.6, 28.6], color=NATURAL, lw=0.9, zorder=2)
    # (1) the probe reads c of step t with an input X (the view now, or the last 8-32 views)
    xt = cols["t"]
    block(ax, 137, 22.6, 38, 12, fc="white", ec=READ, lw=0.8)
    text(ax, 156, 26.2, r"probe  $\hat y = W^\top[c \,\|\, X] + b$", fs=FS_SMALL, ha="center", colour=READ)
    text(ax, 156, 30.8, "X: view now, or last 8, 16, 32 views", fs=5.0, ha="center", colour=st.MUTED)
    arrow(ax, (cols["t+1"] + cw, 28.6), (137, 28.6), colour=READ, lw=0.7)
    arrow(ax, (cols["t+1"] + cw, 50), (150, 34.6), colour=READ, lw=0.5, ls=(0, (2, 1.5)), rad=0.25)
    mark(ax, 134.5, 22.8, "b")
    # (2-4) edits at the hook of step t: c leaves the cell, the hook writes c + delta, which is carried on, and
    # recomputes h = o * tanh(c + delta) for the heads of this step and for the next step (Methods, read-outs and edits)
    ax.add_patch(Polygon([(xh - 2.2, 28.6), (xh, 26.4), (xh + 2.2, 28.6), (xh, 30.8)], fc="white", ec=WRITE, lw=0.8,
                         zorder=6))
    ax.plot([xh, xh], [26.4, 11.0], color=WRITE, lw=0.7, zorder=2)
    arrow(ax, (xh, 11.0), (xt + cw - 4, 8), colour=WRITE, lw=0.7)
    text(ax, xh + 1.0, 10.2, "h", fs=FS_SMALL, colour=WRITE)
    text(ax, xh + 2.4, 31.4, r"$c{+}\delta$", fs=4.8, colour=WRITE)
    for i, k in enumerate("cde"):
        mark(ax, xh - 3.8 + i * 3.8, 35.0, k)
    text(ax, xh, 38.9, "hook", fs=FS_SMALL, ha="center", colour=WRITE)
    text(ax, 137, 8.6, r"hook on $c$: $c \rightarrow c+\delta$, carried on;", fs=FS_SMALL, colour=WRITE)
    text(ax, 137, 11.8, r"$h = o \odot \tanh(c+\delta)$ to the heads", fs=FS_SMALL, colour=WRITE)
    text(ax, 137, 15.0, "and to the next step", fs=FS_SMALL, colour=WRITE)
    # (5) the patched water value in the observation of step t
    mark(ax, xt + 30.5, 52.1, "f")
    text(ax, 137, 53.0, "patch: own water value in the", fs=FS_SMALL, colour=st.BLUE_RAMP[3])
    text(ax, 137, 56.0, "observation; the state is untouched", fs=FS_SMALL, colour=st.BLUE_RAMP[3])
    # (6) retention: c perturbed at step t-1 (age A-H), read at t+1 (age A)
    x1, x3 = cols["t−1"] + 4, cols["t+1"] + cw - 4
    ax.text(x1, 28.6, "±", fontsize=7, color=WRITE, ha="center", va="center", zorder=7, fontweight="bold")
    ax.add_patch(Circle((cols["t+1"] + cw - 0.5, 28.6), 0.9, fc=READ, ec="white", lw=0.4, zorder=6))
    mark(ax, x1, 33.4, "g")
    x3 = cols["t+1"] + cw - 0.5
    ax.plot([x1, x1, x3, x3], [60.5, 61.5, 61.5, 60.5], color=st.MUTED, lw=0.5)
    text(ax, (x1 + x3) / 2, 63.4, r"retention: $c \pm \epsilon$ at age $A-H$, read at age $A$", fs=FS_SMALL,
         ha="center", colour=st.MUTED)


# --- b-g: one card per method ------------------------------------------------------------------------------------------
def probe_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "b", "Probe contrast")
    for row, (lab, shuffled, err) in enumerate(((r"$c$", False, r"$e(c{+}X)$"),
                                                (r"$c_{\rm shuffled}$", True, r"$e(c_{\rm shuf}{+}X)$"))):
        yy = y + 11 + row * 10
        if shuffled:
            for i, col in enumerate(st.BLUE_RAMP[:4][::-1][::2] + st.BLUE_RAMP[:4][1::2]):
                ax.add_patch(Rectangle((x + 3, yy + i * 1.2), 7, 1.2, fc=col, ec="white", lw=0.3, zorder=3))
        else:
            for i, col in enumerate(st.BLUE_RAMP[:4]):
                ax.add_patch(Rectangle((x + 3, yy + i * 1.2), 7, 1.2, fc=col, ec="white", lw=0.3, zorder=3))
        text(ax, x + 6.5, yy + 6.2, lab, fs=FS_SMALL, ha="center")
        text(ax, x + 11.4, yy + 2.4, r"$\|$", fs=FS_SMALL, ha="center")
        block(ax, x + 13, yy, 6, 4.8, "X", fc="#e6e5df")
        arrow(ax, (x + 19.5, yy + 2.4), (x + 23.5, yy + 2.4))
        block(ax, x + 24, yy, 9, 4.8, "ridge", fc="white", ec=READ)
        arrow(ax, (x + 33.5, yy + 2.4), (x + 37, yy + 2.4))
        text(ax, x + 37.6, yy + 2.4, err, fs=FS_SMALL)
    text(ax, x + 3, y + 33.6, "rows of $c$ permuted within the split; same size, fit", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 36.6, "targets: position, spawn offset, offset k steps back,", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 39.4, "main water, nearest foliage (out of view)", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 44.8, r"gain $g = 1 - e(c{+}X)\,/\,e(c_{\rm shuffled}{+}X)$", fs=FS, colour=READ)
    text(ax, x + 3, y + 48.6, "memoryless control: c reset every step", fs=5.0, colour=st.MUTED)


def readout_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "c", "Read-out and minimal edit")
    g = inset(fig, x + 2.5, y + 8.5, 27, 27)
    g.set_xlim(-3.2, 3.2)
    g.set_ylim(-3.2, 3.2)
    g.set_aspect("equal")
    g.axis("off")
    rot = np.deg2rad(35)
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    S = R @ np.diag([2.4, 0.18]) @ R.T                  # covariance of the states
    wv = np.array([0.55, 1.0])                          # read-out direction
    for k in (1, 2):
        vals, vecs = np.linalg.eigh(S)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        g.add_patch(Ellipse((0, 0), 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=ang, fc="none",
                            ec=st.AXIS, lw=0.6, ls="-" if k == 1 else (0, (2, 1.5))))
    n = np.array([-wv[1], wv[0]]) / np.linalg.norm(wv)
    for lev in np.arange(-3, 3.5, 0.75):                # level lines of the read-out
        p = wv * lev / (wv @ wv)
        g.plot(*np.array([p - 5 * n, p + 5 * n]).T, color=st.GRID, lw=0.5, zorder=1)
    c0 = np.array([-1.2, -0.75])
    v = c0 @ wv + 1.9
    p = wv * v / (wv @ wv)
    g.plot(*np.array([p - 5 * n, p + 5 * n]).T, color=WRITE, lw=0.7, ls=(0, (3, 1.5)), zorder=2)
    d_maha = S @ wv * (v - c0 @ wv) / (wv @ S @ wv)
    d_eucl = wv * (v - c0 @ wv) / (wv @ wv)
    size = np.sqrt(d_maha @ np.linalg.solve(S, d_maha))
    d_blind = n / np.sqrt(n @ np.linalg.solve(S, n)) * size
    g.add_patch(FancyArrowPatch(c0, c0 + d_eucl, arrowstyle="-|>", mutation_scale=4, lw=0.6, color=st.MUTED,
                                ls=(0, (1.2, 1.2)), shrinkA=0, shrinkB=0))
    g.add_patch(FancyArrowPatch(c0, c0 + d_maha, arrowstyle="-|>", mutation_scale=5, lw=0.9, color=WRITE,
                                shrinkA=0, shrinkB=0, zorder=4))
    g.add_patch(FancyArrowPatch(c0, c0 + d_blind, arrowstyle="-|>", mutation_scale=4, lw=0.7, color=NATURAL,
                                ls=(0, (3, 1.5)), shrinkA=0, shrinkB=0, zorder=3))
    g.add_patch(FancyArrowPatch((0, 0), wv * 1.1, arrowstyle="-|>", mutation_scale=4, lw=0.8, color=READ,
                                shrinkA=0, shrinkB=0, zorder=3))
    g.plot(*c0, "o", ms=2.4, color=AGENT, zorder=5)
    g.text(c0[0] - 0.15, c0[1] - 0.35, "$c$", fontsize=FS_SMALL, ha="right", va="top")
    g.text(*(wv * 1.15 + [0.1, 0.0]), "$W$", fontsize=FS_SMALL, color=READ, ha="left", va="bottom")
    g.text(*(p + n * 2.3 + [0.1, 0]), r"$\hat y = v$", fontsize=FS_SMALL, color=WRITE, ha="left", va="center")
    xs = x + 31
    for i, (col, ls, s) in enumerate(((WRITE, "-", r"$\delta$: shortest step"),
                                      (None, None, "in the states' metric"),
                                      (st.MUTED, (0, (1.2, 1.2)), "Euclidean step"),
                                      (NATURAL, (0, (3, 1.5)), "blind: same size,"),
                                      (None, None, "read-out unchanged"),
                                      (st.AXIS, "-", r"covariance $\Sigma$"),
                                      (None, None, "(1 and 2 s.d.)"))):
        yy = y + 12 + i * 3.6
        if col is not None:
            ax.plot([xs, xs + 3.5], [yy, yy], color=col, lw=0.8, ls=ls, zorder=4)
        text(ax, xs + 4.5, yy, s, fs=5.0)
    text(ax, x + 3, y + 40.8, r"$\delta = \Sigma W (W^\top \Sigma W)^{-1} (v - W^\top c - b)$", fs=FS, colour=WRITE)
    text(ax, x + 3, y + 45.0, "fitted on sampled records; every write below 10 s.d.", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 48.4, "of the states, written at the hook", fs=5.0, colour=st.MUTED)


def fade_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "d", "Fade held against a shadow")
    t = timeline_axes(fig, x + 9, y + 9, w - 13, 21.5, (-4, HOLD), "steps from the event", "decoded value")
    s = np.arange(-4, HOLD + 0.01, 0.25)
    shadow = 1.0 + 0.35 * np.sin(s / 3.2) + 0.15 * np.sin(s / 1.3)
    ybar = 0.0
    t.axvspan(0, HOLD, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    t.axhline(ybar, color=st.MUTED, lw=0.5, ls=(0, (1, 1.5)))
    shades = [st.BLUE_RAMP[0], "#f6b27d", "#f08c43", "#e8590c", "#a83c05"]
    for a, col in zip(ALPHAS, shades):
        line = np.where(s < 0, shadow, (1 - a) * shadow + a * ybar)
        t.plot(s, line, color=NATURAL if a == 0 else col, lw=0.9 if a in (0, 1) else 0.6,
               ls=(0, (3, 1.5)) if a == 0 else "-")
    t.set_yticks([])
    t.set_xticks([0, 8, HOLD])
    t.text(HOLD / 2, 1.75, "held and followed, 16 steps", fontsize=5.0, ha="center", color=st.MUTED)
    t.text(-3.5, ybar - 0.12, r"$\bar y$", fontsize=FS_SMALL, va="top", color=st.MUTED)
    t.set_ylim(-0.45, 2.0)
    text(ax, x + 3, y + 38.6, r"held at $(1-\alpha)\,\hat y_{\rm shadow} + \alpha\,\bar y$,  "
                              r"$\alpha$ = 0, .25, .5, .75, 1", fs=FS_SMALL, colour=WRITE)
    text(ax, x + 3, y + 41.9, "dashed: the shadow, an unedited copy on the same", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 44.6, "observations; rotated: content turned by a random angle;", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 47.3, r"blind: same dose unseen; share $= (\alpha_0 - \alpha_1)/(\alpha_0 - $rot.$)$", fs=5.0,
         colour=st.MUTED)


def position_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "e", "Position edit")
    t = timeline_axes(fig, x + 9, y + 9, 30, 21.5, (-2, 32), "steps from the write", "decoded shift (cells)")
    s = np.arange(-2, 32.01, 0.25)
    released = np.where(s < 0, 0, SHIFT * (0.3 + 0.7 * np.exp(-s / 3.0)))
    held = np.where(s < 0, 0, np.where(s <= HOLD, SHIFT, SHIFT * (0.3 + 0.7 * np.exp(-(s - HOLD) / 3.0))))
    t.axvspan(0, HOLD, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    t.plot(s, held, color=WRITE, lw=0.9)
    t.plot(s, released, color="#f6b27d", lw=0.9)
    t.plot(s, np.zeros_like(s), color=NATURAL, lw=0.8, ls=(0, (3, 1.5)))
    t.set_ylim(-1, 13.5)
    t.set_yticks([0, SHIFT])
    t.set_xticks([0, HOLD, 32])
    t.text(HOLD + 1, SHIFT - 1.2, "held", fontsize=5.0, color=WRITE)
    t.text(4.5, 5.5, "released", fontsize=5.0, color="#e8590c")
    t.text(18, 1.0, "sham, placebo", fontsize=5.0, color=NATURAL)
    # the shift on a grid, and the walk back against it
    gx, gy = x + 43, y + 12
    for i in range(5):
        for j in range(5):
            ax.add_patch(Rectangle((gx + i * 2.4, gy + j * 2.4), 2.4, 2.4, fc="#a8cf84", ec="white", lw=0.3,
                                   zorder=3))
    ax.add_patch(Circle((gx + 1.2, gy + 10.8), 0.9, fc=AGENT, ec="white", lw=0.4, zorder=5))
    ax.add_patch(Circle((gx + 10.8, gy + 1.2), 1.0, fc="none", ec=WRITE, lw=0.8, ls=(0, (1.5, 1)), zorder=5))
    arrow(ax, (gx + 1.8, gy + 10.2), (gx + 10.0, gy + 2.0), colour=WRITE, lw=0.6, ls=(0, (2, 1.2)))
    arrow(ax, (gx + 1.2, gy + 10.8), (gx - 1.6, gy + 13.6), colour=AGENT, lw=0.8)
    text(ax, gx + 6, gy + 15.2, "12 cells", fs=5.0, ha="center", colour=WRITE)
    text(ax, gx + 6, gy + 18.0, "walk back", fs=5.0, ha="center", colour=AGENT)
    text(ax, x + 3, y + 38.6, "written once (released) or re-installed for 16 steps", fs=FS_SMALL, colour=WRITE)
    text(ax, x + 3, y + 41.9, "(held); sham: held at the true position; placebo:", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 44.6, "same size where the read-out cannot see it; outcome:", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 47.3, "displacement against the shift over 32 steps", fs=5.0, colour=st.MUTED)


def patch_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "f", "Observation patch, pre-return")
    # the patched water bar
    for j, (lab, fill) in enumerate((("health", 0.8), ("food", 0.6), ("water", 0.7))):
        yy = y + 9.5 + j * 2.6
        ax.add_patch(Rectangle((x + 10, yy), 16, 1.8, fc="white", ec=st.AXIS, lw=0.4, zorder=3))
        if lab == "water":
            ax.add_patch(Rectangle((x + 10, yy), 16 * fill, 1.8, fc=TRUE, ec="none", zorder=3))
            ax.add_patch(Rectangle((x + 10, yy), 16 * 0.1, 1.8, fc=PATCH, ec="none", zorder=4))
        else:
            ax.add_patch(Rectangle((x + 10, yy), 16 * fill, 1.8, fc="#9b9a93", ec="none", zorder=4))
        text(ax, x + 9.2, yy + 0.9, lab, fs=5.0, ha="right", colour=st.MUTED)
    text(ax, x + 28, y + 11.0, "own water (or food) set to 10", fs=5.0, colour=st.BLUE_RAMP[3])
    text(ax, x + 28, y + 13.7, "(need) or 95 (satiety), 8-16 steps;", fs=5.0, colour=st.BLUE_RAMP[3])
    text(ax, x + 28, y + 16.4, "true level grey; state untouched", fs=5.0, colour=st.MUTED)
    # pre-return: a natural run finds the turn; the replay patches before it
    t = timeline_axes(fig, x + 9, y + 21.5, w - 12, 12, (-16, 13), "steps from the turn in the natural run")
    t.set_ylim(-0.5, 2.6)
    t.set_yticks([0.6, 1.9])
    t.set_yticklabels(["replay", "natural"], fontsize=5.0)
    t.plot([-16, 12], [1.9, 1.9], color=NATURAL, lw=1.0)
    t.plot([0], [1.9], marker="v", ms=3.2, color=AGENT)
    t.text(0.6, 2.25, "turn", fontsize=5.0, color=AGENT)
    t.plot([-16, -12], [0.6, 0.6], color=NATURAL, lw=1.0)
    t.add_patch(Rectangle((-12, 0.3), 16, 0.6, fc=PATCH, ec="none", zorder=2))
    t.plot([4, 12], [0.6, 0.6], color=NATURAL, lw=1.0, ls=(0, (2, 1.2)))
    t.axvline(0, color=AGENT, lw=0.5, ls=(0, (1, 1.5)))
    t.set_xticks([-12, -4, 0, 12])
    t.set_xticklabels(["−12", "−4", "0", "12"])
    t.spines["left"].set_visible(False)
    t.tick_params(axis="y", length=0)
    text(ax, x + 3, y + 41.9, "identical prefix (checked), then patched from 12 or 4", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 44.6, "steps before the turn for 16, followed 24; arms: patched,", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 47.3, "unpatched, food bar; outcomes: next to the main water, drunk", fs=5.0, colour=st.MUTED)


def retention_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "g", "Retention replay")
    t = timeline_axes(fig, x + 9, y + 9, w - 13, 21.5, (-6, 9.5), "", "decoded change")
    s = np.arange(0, 8.01, 0.1)
    t.axvspan(0, 8, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    t.plot(s, np.exp(-s / 9.0), color=st.BLUE_RAMP[4], lw=1.0)
    t.plot(s, np.exp(-s / 4.0), color=st.BLUE_RAMP[1], lw=1.0)
    t.plot([-6, 0], [0, 0], color=NATURAL, lw=1.0)
    t.annotate("", (0, 1.0), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=WRITE, mutation_scale=5))
    t.text(-0.4, 0.5, r"$\pm\epsilon$", fontsize=FS_SMALL, color=WRITE, ha="right")
    t.text(8.2, np.exp(-8 / 9.0), "needy", fontsize=5.0, color=st.BLUE_RAMP[4], va="center")
    t.text(8.2, np.exp(-8 / 4.0), "sated", fontsize=5.0, color=st.BLUE_RAMP[1], va="center")
    t.set_xticks([-6, 0, 8])
    t.set_xticklabels(["spawn", "$A-H$", "$A$"])
    t.set_yticks([])
    t.set_ylim(-0.1, 1.15)
    text(ax, x + 3, y + 38.6, r"kept $= \Delta\hat y(A)\,/\,\epsilon$ along a read-out's axes; $A = 16$, $H = 8$", fs=FS_SMALL,
         colour=WRITE)
    text(ax, x + 3, y + 41.9, "life replayed exactly to A−H; then its real next H", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 44.6, "observations with its own food or water value set low", fs=5.0, colour=st.MUTED)
    text(ax, x + 3, y + 47.3, "(needy) or high (sated); reported: needy minus sated", fs=5.0, colour=st.MUTED)


# --- h, i: maps and study design ---------------------------------------------------------------------------------------

def tile_map(ax, tiles):
    """A map as vector tiles: the grass square, then one exact square per non-grass tile, so every tile has the same
    size at any zoom (an image is resampled unevenly at this scale). Colours as in Fig. 1 (fig1.TILE_CMAP)."""
    n_r, n_c = tiles.shape
    ax.add_patch(Rectangle((0, 0), n_c, n_r, fc=TILE_CMAP(2 / 5.0), ec="none", zorder=1))
    for (r, c), v in np.ndenumerate(tiles):
        if v != 2:
            ax.add_patch(Rectangle((c, r), 1, 1, fc=TILE_CMAP(v / 5.0), ec="none", zorder=2))
    ax.set_xlim(0, n_c)
    ax.set_ylim(n_r, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(st.AXIS)
        sp.set_linewidth(0.6)

def maps(fig, ax, data, y):
    letter(ax, 0.3, y - 1.2, "h")
    tiles = {tag: np.loadtxt(os.path.join(data, f"map_{tag}.csv"), delimiter=",").astype(int) for tag, _ in MAPS}
    scale = 24.0 / max(t.shape[0] for t in tiles.values())     # mm per tile, the largest map 24 mm
    x = 2.0
    for tag, name in MAPS:
        n = tiles[tag].shape[0]
        size = n * scale
        m = inset(fig, x, y + 4 + (24 - size), size, size)
        tile_map(m, tiles[tag])
        text(ax, x + size / 2, y + 30.5, name, fs=FS_SMALL, ha="center")
        x += size + 2.5
    return x


def design(ax, x0, y):
    letter(ax, x0 - 1.5, y - 1.2, "i")
    cols = ("seeds at\n2,000", "seeds,\nupdates 25-2,000", "seed at\n5,000")
    cx = [x0 + 25, x0 + 37, x0 + 48]
    for c, s in zip(cx, cols):
        text(ax, c, y + 3.6, s, fs=5.0, ha="center", colour=st.MUTED, linespacing=1.0)
    for i, (name, *cells) in enumerate(DESIGN):
        yy = y + 9.5 + i * 3.6
        text(ax, x0, yy, name, fs=5.0)
        for c, v in zip(cx, cells):
            text(ax, c, yy, v, fs=FS_SMALL, ha="center", colour=st.INK if v != "-" else st.MUTED)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    fig = plt.figure(figsize=(W_MM * st.MM, H_MM * st.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(H_MM, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    network(ax)
    cw, ch, gap = 55.0, 52.0, 3.5
    for k, fn in enumerate((probe_card, readout_card, fade_card, position_card, patch_card, retention_card)):
        r, c = divmod(k, 3)
        fn(fig, ax, 3.0 + c * (cw + gap), 70 + r * (ch + gap), cw, ch)
    yb = 70 + 2 * ch + gap + 6
    xr = maps(fig, ax, args.data, yb)
    design(ax, xr + 2, yb)
    st.save(fig, args.out)


if __name__ == "__main__":
    main()
