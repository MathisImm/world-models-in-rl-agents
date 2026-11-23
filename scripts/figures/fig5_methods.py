"""Fig. 5 (Methods): where each probe and intervention acts in the network, and what each one does.

    fig5_methods.py --data <figdata/fig5 from figdata_fig5.py: map_<tag>.csv> --out <pdf>

Each panel should give the intuition of its method from the drawing, with a formula and as little text as possible
(Mathis, 23 Nov 2026); the definitions are in the Methods and the caption. Only the methods behind main-text results
(23 Nov: the position edit and the 5,000-update check are supplementary and left out).
  (a) the network unrolled over three steps (obs -> encoder -> LSTM -> heads; c thick, h thin); at step t the edit writes c + delta where c leaves the cell and h is recomputed;
      lettered markers where each method acts: the probe reads c with its input X (b), edits (c, d), the patched
      water value (e), the retention perturbation (f);
  (b-f) one card per method: (b) the conditional probe (probe on c and X against the same on a
      shuffled c) and its gain; (c) the read-out and the minimal edit in the states'
      metric, with the Euclidean step and the blind write; (d) the fade ladder and the rotation, held against a shadow
      copy; (e) the observation patch, 8 steps out of view and from 12 steps before the turn of the unpatched run; (f) the
      retention replay, perturbed at age 8 and read at 16 with the body value set low or high;
  (g) one recorded map per map type (real maps, figdata_fig5.py), to scale;
  (h) the study design: seeds per map at update 2,000 and along training.
Everything but the maps is schematic, drawn from the constants of the Methods (16-step holds, the alpha ladder, lead 12,
the 8-step patch, ages 8 and 16 of the retention). Colours shared with Fig. 1: reading blue, every write from outside orange (edits, the blind write, the
perturbation; a patch as in Fig. 1c, the patched level in water blue with an orange arrow from the true level; only the
write itself, what follows from it is drawn in the usual ink), the unedited run and the shadow copy dark grey. The canvas is one axes in
millimetres (y down); timelines and maps are inset axes placed in the same millimetres.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style as st
from fig1 import ACT, AGENT, BODY, NATURAL, TILE_CMAP, TRUE_LEVEL, badge, icon

Y_ROWS = (61.5, 111.5, 158.5)   # tops of the framed rows b-d and e-f and of the maps row, packed (Mathis, 23 Nov)
W_MM, H_MM = 176.0, Y_ROWS[2] + 29.5 - 4.5
Y_OFF = 4.5                     # the canvas starts 4.5 mm down in the drawing's millimetres (panel a starts at its heads)
READ = st.BLUE_RAMP[3]          # probes and read-outs
WRITE = ACT                     # edits into the state
PATCH = BODY[2][2]              # a patched observation value, in water blue as Fig. 1c; the orange arrow is the write
BOX = "#f1f0ec"                 # network blocks
FS, FS_SMALL = 6.6, 6.0
HOLD = 16                       # steps a fade or a held position edit is held
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MAPS = (("s64", "structured 64"), ("s45", "structured 45"), ("u64", "unstructured 64"), ("u45", "unstructured 45"))
# the original generator is used only in the supplement (Mathis, 15 Oct: main figures show main-text material only)
# study design (Methods, Study Design): per map, the seeds at update 2,000 and the seeds along training (updates 25-2,000)
DESIGN = (("structured 64", "1-5", "1-3"), ("structured 45", "1-5", "1-3"),
          ("unstructured 64", "1-5", "1-3"), ("unstructured 45", "1-5", "1-3"))


def inset(fig, x, y, w, h):
    """An axes at x, y (top left), w x h millimetres of the canvas."""
    return fig.add_axes([x / W_MM, 1 - (y - Y_OFF + h) / H_MM, w / W_MM, h / H_MM])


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
    """A method panel: a light frame, its letter and a bold title. The frames set the methods apart (Mathis, 23 Nov:
    removed, then restored as "useful to highlight the methods")."""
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
def status_bars(ax, x, y, length, height, step, patched):
    """The agent's own health, food and water as in Fig. 1c: icons (cross, berry, drop), white bars with a dark rim,
    filled in the body colours; when patched, the water bar shows the true level in grey behind the patched one and
    the orange arrow between them."""
    for j, (name, _, colour) in enumerate(BODY):
        yy = y + j * step
        fill = (0.8, 0.6, 0.7)[j]
        icon(ax, name, x - 1.5, yy + height / 2, s=0.62 * height / 1.4)
        ax.add_patch(Rectangle((x, yy), length, height, fc="white", ec=AGENT, lw=0.5, zorder=3))
        if patched and name == "water":
            ax.add_patch(Rectangle((x, yy), length * fill, height, fc=TRUE_LEVEL, ec="none", zorder=4))
            ax.add_patch(Rectangle((x, yy), length * 0.1, height, fc=colour, ec="none", zorder=5))
            patch_arrow(ax, x + length * fill, x + length * 0.1, yy + height / 2)
        else:
            ax.add_patch(Rectangle((x, yy), length * fill, height, fc=colour, ec="none", zorder=4))


def patch_arrow(ax, x_true, x_patched, y):
    """The patch as in Fig. 1c: an orange arrow from the true level to the patched one shown in the observation."""
    ax.add_patch(FancyArrowPatch((x_true - 0.7, y), (x_patched + 0.3, y), arrowstyle="-|>", mutation_scale=4, lw=0.8,
                                 color=WRITE, shrinkA=0, shrinkB=0, zorder=7))


def column(ax, x0, cw, name, patched, y=39.0):
    """One step's input side: the observation (3x3 tiles; own health, food, water) and the encoder, from y down."""
    xc = x0 + cw / 2
    block(ax, x0 + 2, y, cw - 4, 3.8, "encoder", fs=FS)
    yo = y + 7.5
    tiles = np.array([[2, 2, 1], [2, 2, 2], [4, 2, 2]])
    for r in range(3):
        for c in range(3):
            ax.add_patch(Rectangle((x0 + 1.0 + c * 2.8, yo + r * 2.8), 2.8, 2.8,
                                   fc=TILE_CMAP(tiles[r, c] / 5.0), ec="white", lw=0.3, zorder=3))
    status_bars(ax, x0 + 13.0, yo + 0.15, 12.0, 2.1, 2.95, patched)
    arrow(ax, (x0 + 5.2, yo), (x0 + 5.2, y + 3.8))
    arrow(ax, (x0 + 19.0, yo), (x0 + 19.0, y + 3.8))
    text(ax, xc, yo + 12.6, name, fs=FS, ha="center", colour=st.MUTED)


def node(ax, x, y, sym, colour=st.INK2, r=1.5):
    """A pointwise operation of the cell (x or +), as in the usual LSTM drawings."""
    ax.add_patch(Circle((x, y), r, fc="white", ec=colour, lw=0.6, zorder=5))
    k = 0.5 * r if sym == "+" else 0.5 * r / np.sqrt(2) * 1.15   # drawn as strokes, so it sits exactly at the centre
    strokes = (((-k, 0), (k, 0)), ((0, -k), (0, k))) if sym == "+" else (((-k, -k), (k, k)), ((-k, k), (k, -k)))
    for (ax0, ay0), (ax1, ay1) in strokes:
        ax.plot([x + ax0, x + ax1], [y + ay0, y + ay1], color=colour, lw=0.7, zorder=6, solid_capstyle="butt")


def write_arrow(ax, x, y, label, both=False):
    """A write into c from outside the network: a short orange arrow that starts on the c line and shows c being
    displaced (one head for an edit, delta; two for the retention perturbation, +-0.5), as the orange arrows of cards c
    and f. Drawn as a mark on c, not as an operation of the cell."""
    y0, y1 = (y + 3.8, y - 3.8) if both else (y, y - 3.8)   # the same reach above c for both, inside the box
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="<|-|>" if both else "-|>", mutation_scale=5, lw=0.9,
                                 color=WRITE, shrinkA=0, shrinkB=0, zorder=7))
    text(ax, x, y1 - 2.2, label, fs=FS + 0.4, ha="center", colour=WRITE)   # one row above the boxes


def wire(ax, xs, ys, colour=st.INK2, lw=0.6):
    ax.plot(xs, ys, color=colour, lw=lw, zorder=2, solid_capstyle="butt")


def network(ax):
    """Steps t-1 and t+1 as closed LSTM boxes; step t drawn as an LSTM cell: c along the top through x f and
    + i*g, the gates f, i, g, o fed from the line of h(t-1) and the encoded observation, and h out through tanh and x o.
    The edit (delta) sits on c after the update and before the output, so c + delta is carried on and h is computed from
    it, for the heads of step t and for the next step. c is drawn thick, h thin."""
    letter(ax, 0.3, 4.5, "a")                           # level with the top of the heads
    cw, Y0, Y1, YC, YG, YB = 26.0, 13.4, 37.0, 18.0, 27.0, 33.0
    YH0, YH1 = 4.5, 9.5                                 # the heads; the writes' labels sit in one row below them
    GW, GH = 4.6, 3.8                                    # gate boxes
    LC, LH = 1.5, 0.6                                    # line widths of c and h
    left, (t0, t1), right = 11.0, (47.0, 131.0), 141.0   # x of t-1, of the opened step t, of t+1: the full width
    sx = (t1 - t0) / 56.0                                # the cell's parts were placed on a 56 mm cell; spread them
    for x0 in (left, right):
        block(ax, x0, Y0, cw, Y1 - Y0, "LSTM", fc="white", ec=st.INK2, lw=0.7, fs=FS)
        block(ax, x0, YH0, cw, YH1 - YH0, "heads", fs=FS)
        arrow(ax, (x0 + cw / 2, Y0), (x0 + cw / 2, YH1))
        text(ax, x0 + cw / 2 + 0.8, 11.5, "h", fs=FS)
        arrow(ax, (x0 + cw / 2, 39), (x0 + cw / 2, Y1))
    column(ax, left, cw, "t−1", False)
    column(ax, right, cw, "t+1", False)
    text(ax, 3.5, YC, "c", fs=FS, ha="right")
    text(ax, 3.5, YB, "h", fs=FS, ha="right")
    wire(ax, [5, left], [YC, YC], NATURAL, LC)
    wire(ax, [5, left], [YB, YB])
    wire(ax, [left + cw, t0], [YC, YC], NATURAL, LC)
    wire(ax, [left + cw, t0], [YB, YB])
    # step t, the cell
    ax.add_patch(FancyBboxPatch((t0, Y0), t1 - t0, Y1 - Y0, boxstyle="round,pad=0,rounding_size=0.8", fc="white",
                                ec=st.INK2, lw=0.7, zorder=1))
    text(ax, t0 + 1.2, Y1 - 2.0, "LSTM", fs=FS_SMALL, colour=st.MUTED)
    column(ax, t0, cw, "t", True)
    xin = t0 + cw / 2
    xf, xi, xg, xd, xo, xt, xh = (t0 + (x - 47.0) * sx for x in (54.0, 66.0, 73.0, 80.5, 86.0, 93.0, 99.0))
    wire(ax, [t0, xo], [YB, YB])                        # h of t-1 and the encoded observation, to the gates
    wire(ax, [xin, xin], [39, YB])
    ax.plot([xin], [YB], "o", ms=1.8, color=st.INK2, zorder=3)
    for x, g in ((xf, "f"), (xi, "i"), (xg, "g"), (xo, "o")):
        wire(ax, [x, x], [YB, YG + GH / 2])
        block(ax, x - GW / 2, YG - GH / 2, GW, GH, g, fc=BOX, ec=st.INK2, fs=FS, round_=0.5)
    yig = 21.8                                          # i * g, added to c
    wire(ax, [xi, xi, xg - 1.5], [YG - GH / 2, yig, yig])
    wire(ax, [xg, xg], [YG - GH / 2, yig])
    node(ax, xg, yig, "×")
    wire(ax, [xg, xg], [yig, YC])
    wire(ax, [xf, xf], [YG - GH / 2, YC])
    wire(ax, [t0, right], [YC, YC], NATURAL, LC)        # c through x f and +, and on to t+1
    node(ax, xf, YC, "×")
    node(ax, xg, YC, "+")
    # the edit: delta comes from outside the cell and is added to c after the update; what follows takes c + delta
    write_arrow(ax, xd, YC, r"$+\delta$")
    wire(ax, [xt, xt], [YC, YG])
    block(ax, xt - 3.6, 20.6, 7.2, 3.0, "tanh", fc=BOX, ec=st.INK2, fs=FS_SMALL, round_=0.5)
    wire(ax, [xo + GW / 2, xt - 1.5], [YG, YG])
    node(ax, xt, YG, "×")
    wire(ax, [xt, xt, t1], [YG + 1.5, YB, YB])
    arrow(ax, (t1 - 1, YB), (right, YB), lw=LH)
    block(ax, xh - 9, YH0, 18, YH1 - YH0, "heads", fs=FS)
    # h passes over c: a white edge under h cuts a short gap in c, so the two lines do not read as joined
    ax.plot([xh, xh], [YC - 1.6, YC + 1.6], color="white", lw=3.2, zorder=3, solid_capstyle="butt")
    arrow(ax, (xh, YB), (xh, YH1), zorder=4)
    text(ax, xh + 0.8, 11.5, "h", fs=FS)
    for i, k in enumerate("cd"):
        mark(ax, xd - 1.9 + i * 3.8, YC + 6.0, k)   # below the write, in one row with f
    # the patched water value in the observation of step t
    mark(ax, t0 + cw + 1.6, 53.6, "e")
    # retention: c perturbed (at age 8), read later (at age 16), panel f
    xr = (left + cw + t0) / 2
    write_arrow(ax, xr, YC, r"$\pm0.5$", both=True)
    mark(ax, xr, YC + 6.0, "f")
    # the probe, below the cell between the observations of t and t+1: it reads c of step t after the update and before
    # the edit (the read-out the edit is computed from), and X, the observations up to t (outlined)
    xr_, yp0, yp1, xp0, xp1 = t0 + 30.0 * sx, 46.5, 53.5, 83.0, 106.0
    ax.plot([xr_, xr_], [YB - 1.4, YB + 1.4], color="white", lw=3.2, zorder=3, solid_capstyle="butt")
    wire(ax, [xr_, xr_], [YC + 1.0, yp0 - 1], READ, 0.8)
    ax.lines[-1].set_zorder(4)
    ax.add_patch(Circle((xr_, YC), 0.9, fc=READ, ec="white", lw=0.4, zorder=6))
    arrow(ax, (xr_, yp0 - 1.2), (xr_, yp0), colour=READ, lw=0.8)
    text(ax, xr_ + 1.0, 40.5, "c", fs=FS, colour=READ)
    ax.add_patch(FancyBboxPatch((2.0, 45.6), t0 + cw + 2.2, 10.6, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="none", ec=READ, lw=0.7, ls=(0, (2.5, 1.5)), zorder=2))
    text(ax, 6.5, 50.6, "…", fs=FS + 1, ha="center", colour=st.MUTED)   # X can reach further back (8 or 32 views)
    arrow(ax, (t0 + cw + 4.4, 50.0), (xp0, 50.0), colour=READ, lw=0.8)
    text(ax, (t0 + cw + 4.0 + xp0) / 2, 48.5, "X", fs=FS, ha="center", colour=READ)
    block(ax, xp0, yp0, xp1 - xp0, yp1 - yp0, "probe", fc="white", ec=READ, lw=0.8, fs=FS, colour=READ)
    mark(ax, xp1 + 2.6, (yp0 + yp1) / 2, "b")
    wire(ax, [right + cw, 174.0], [YC, YC], NATURAL, LC)
    wire(ax, [right + cw, 174.0], [YB, YB])


# --- b-f: one card per method ------------------------------------------------------------------------------------------
def probe_card(fig, ax, x, y, w, h):
    """The conditional probe: the same linear probe W on c with X and on a shuffled c with X, and their errors as bars
    on one scale (Mathis, 23 Nov: error bars, the version that reads at print size). The shuffled bar is split where the
    error with c ends; its hatched remainder is the error that c removes, unlabelled: the gain is that segment's
    share of the bar, not its length, and is given by the formula below, written out rather than as g, a gate in a."""
    card(ax, x, y, w, h, "b", "Conditional probing")   # as the Methods (Hewitt et al. 2021)
    text(ax, x + 3, y + 10.5, r"ridge probe  $\hat y = W^\top[c \,\|\, X] + b$", fs=FS, colour=READ)
    text(ax, x + 3, y + 14.6, "X: view now / last 8 / last 32 views", fs=FS_SMALL, colour=st.MUTED)
    x0, e_c, e_s = x + 24.0, 5.3, 15.0                   # the bars' zero and lengths (mm): gain = 1 - 5.3/15
    rows = ((r"$c$", False, r"$\mathrm{err}(c, X)$"), (r"$c_{\rm shuffled}$", True, r"$\mathrm{err}(c_{\rm shuf}, X)$"))
    for row, (lab, shuffled, err) in enumerate(rows):
        yy = y + 19 + row * 12
        order = [3, 0, 2, 1] if shuffled else [0, 1, 2, 3]      # the same records, rows of c permuted
        for i, k in enumerate(order):
            ax.add_patch(Rectangle((x + 3, yy + i * 1.2), 7, 1.2, fc=st.BLUE_RAMP[k], ec="white", lw=0.3, zorder=3))
            ax.add_patch(Rectangle((x + 10.8, yy + i * 1.2), 4, 1.2, fc=["#e6e5df", "#d6d5cd", "#c8c7bd",
                                                                      "#b9b8ad"][i], ec="white", lw=0.3, zorder=3))
        text(ax, x + 6.5, yy + 6.6, lab, fs=FS_SMALL, ha="center")
        text(ax, x + 12.8, yy + 6.6, "$X$", fs=FS_SMALL, ha="center")
        arrow(ax, (x + 15.6, yy + 2.4), (x0 - 1.5, yy + 2.4), colour=READ)
        text(ax, (x + 15.6 + x0 - 1.5) / 2, yy + 1.0, "$W$", fs=FS_SMALL, ha="center", colour=READ)
        e = e_s if shuffled else e_c
        ax.add_patch(Rectangle((x0, yy + 1.1), e, 2.6, fc=st.BLUE_RAMP[0] if shuffled else READ, ec="none", zorder=3))
        if shuffled:                                     # the share of the error that c removes
            ax.add_patch(Rectangle((x0 + e_c, yy + 1.1), e_s - e_c, 2.6, fc="none", ec=READ, lw=0.5, hatch="/////",
                                   zorder=4))
        text(ax, x0 + e + 1.0, yy + 2.4, err, fs=FS_SMALL)
    ax.plot([x0, x0], [y + 19.3, y + 34.5], color=st.INK2, lw=0.6, zorder=5)
    ax.plot([x0 + e_c, x0 + e_c], [y + 19 + 3.7, y + 31 + 1.1], color=st.INK2, lw=0.5, ls=(0, (1, 1.2)), zorder=5)
    text(ax, x + 3, y + 42.0, r"$\mathrm{gain} = 1 - \dfrac{\mathrm{err}(c, X)}{\mathrm{err}(c_{\rm shuffled}, X)}$", fs=FS, colour=READ)


def readout_card(fig, ax, x, y, w, h):
    """The edit and its control (Mathis, 23 Nov: one idea per panel; the plain version, the caption explains Sigma).
    The state c lies on the level line of its read-out value y-hat; delta (Eq. 1) moves it to the target line v, and
    the blind write moves it along its own level line, where the read-out cannot see it. Both tips lie on the dotted
    ellipse of Sigma's shape around c, the edits of equal size in s.d. of the states; it touches the v line at delta's
    tip, so delta is the smallest edit that reaches v."""
    card(ax, x, y, w, h, "c", "Edit and blind write")
    g = inset(fig, x + 2.0, y + 7.0, 51, 32)
    g.set_xlim(-3.55, 2.85)
    g.set_ylim(-2.15, 1.85)
    g.set_aspect("equal")
    g.axis("off")
    S = np.diag([2.0, 0.35])                            # covariance of the states
    vals, vecs = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    def ellipse(centre, r, **kw):                       # Sigma's shape, r s.d. around centre
        g.add_patch(Ellipse(centre, 2 * r * np.sqrt(vals[1]), 2 * r * np.sqrt(vals[0]), angle=ang, fc="none", **kw))
    wv = np.array([0.55, 1.0])                          # read-out direction
    n = np.array([-wv[1], wv[0]]) / np.linalg.norm(wv)  # along the level lines
    c0 = np.array([-0.55, -0.55])
    step = wv * 1.2 / (wv @ wv)                         # from c's level line to the target line
    d_maha = S @ wv * 1.2 / (wv @ S @ wv)
    size = np.sqrt(d_maha @ np.linalg.solve(S, d_maha))
    d_blind = n / np.sqrt(n @ np.linalg.solve(S, n)) * size
    for base, col, lw, up, dn in ((c0, st.AXIS, 0.6, 2.9, 2.7), (c0 + step, st.INK2, 0.8, 2.2, 2.7)):   # c's level
        g.plot(*np.array([base - dn * n, base + up * n]).T, color=col, lw=lw, zorder=1)  # line and the target line
    g.text(*(c0 + 2.9 * n + [0.1, -0.2]), r"$\hat y$", fontsize=FS_SMALL, color=st.MUTED, ha="left", va="top")
    g.text(*(c0 + step + 2.2 * n + [0.1, -0.2]), r"$v$", fontsize=FS_SMALL, color=st.INK2, ha="left", va="top")
    ellipse(c0, size, ec=st.MUTED, lw=0.5, ls=(0, (1.5, 1.2)), zorder=2)   # the edits of equal size around c
    g.text(c0[0] - 0.35, c0[1] - size * np.sqrt(vals[0]) - 0.05, "equal size", fontsize=5.6, color=st.MUTED,
           ha="right", va="top")
    g.text(c0[0] - size * np.sqrt(vals[1]) - 0.12, c0[1], r"$\Sigma$", fontsize=FS_SMALL, color=st.MUTED, ha="right",
           va="center")
    g.add_patch(FancyArrowPatch(c0, c0 + d_maha, arrowstyle="-|>", mutation_scale=5, lw=0.9, color=WRITE,
                                shrinkA=0, shrinkB=0, zorder=4))
    g.add_patch(FancyArrowPatch(c0, c0 + d_blind, arrowstyle="-|>", mutation_scale=5, lw=0.9, color=WRITE,
                                ls=(0, (3, 1.5)), shrinkA=0, shrinkB=0, zorder=3))
    w0 = c0 - 2.2 * n                                   # the read-out's direction, off the arrows
    g.add_patch(FancyArrowPatch(w0, w0 + step * 0.85, arrowstyle="-|>", mutation_scale=4, lw=0.8, color=READ,
                                shrinkA=0, shrinkB=0, zorder=3))
    g.text(*(w0 + step * 0.45 + [0.15, -0.05]), "$W$", fontsize=FS_SMALL, color=READ, ha="left", va="center")
    g.plot(*c0, "o", ms=2.4, color=AGENT, zorder=5)
    g.text(c0[0] + 0.1, c0[1] - 0.2, "$c$", fontsize=FS_SMALL, ha="center", va="top")
    tip = c0 + d_maha
    g.text(tip[0] + 0.2, tip[1], r"$\delta$", fontsize=FS, color=WRITE, ha="left", va="center")
    tb = c0 + d_blind
    g.text(tb[0] - 0.15, tb[1] + 0.12, "blind", fontsize=FS_SMALL, color=WRITE, ha="right", va="bottom")
    text(ax, x + 3, y + 42.0, r"$\delta = \Sigma W (W^\top \Sigma W)^{-1} (v - \hat y)$", fs=FS, colour=WRITE)


def fade_card(fig, ax, x, y, w, h):
    """The fade and the rotation as two edits of one arrow, drawn alike (Mathis, 23 Nov: the rotation was an
    afterthought next to the fade; the arrow version refined). The read-out decodes an offset from the agent; the
    shadow's, an unedited copy's, is the grey dashed arrow. Each edit is an orange arrow from the agent to its target v:
    the fade's tip lies on the track from the shadow's tip to y-bar, the value of the mean state (alpha = 0.5 drawn,
    0.25 and 0.75 as dots); the rotation is the shadow's arrow turned by theta. Both are held for HOLD steps with the
    target re-set from the shadow each step."""
    card(ax, x, y, w, h, "d", "Fade and rotation, held")
    g = inset(fig, x + 2.0, y + 6.5, 51, 26)
    g.set_xlim(-1.15, 5.45)
    g.set_ylim(-1.55, 1.82)
    g.set_aspect("equal")
    g.axis("off")

    def rot(deg, p):
        a = np.deg2rad(deg)
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ p

    def edit_arrow(p, colour, ls="-", lw=0.9):
        g.add_patch(FancyArrowPatch((0, 0), p, arrowstyle="-|>", mutation_scale=5, lw=lw, color=colour, ls=ls,
                                    shrinkA=0, shrinkB=0, zorder=3))

    T = rot(-6, np.array([3.7, 0.0]))                   # the shadow's decoded offset
    M = np.array([1.35, -1.2])                          # y-bar, what the mean state decodes
    F = 0.5 * T + 0.5 * M                               # the fade's target, alpha = 0.5
    RT = rot(32, T)                                     # the rotation's target
    edit_arrow(T, NATURAL, ls=(0, (3, 1.5)), lw=0.8)
    g.text(*(T + [0.12, 0.0]), r"$\hat y_{\rm shadow}$", fontsize=FS_SMALL, color=NATURAL, ha="left", va="center")
    # fade: the target on the track from the shadow's tip to y-bar
    g.plot(*np.array([T, M]).T, color=WRITE, lw=0.5, ls=(0, (1, 1.2)), zorder=2)
    for a in (0.25, 0.75):
        g.plot(*((1 - a) * T + a * M), "o", ms=1.8, color=WRITE, zorder=4)
    g.plot(*M, "o", ms=4.0, mfc="white", mec=st.MUTED, mew=0.6, zorder=4)
    g.text(*(M + [-0.18, -0.02]), r"$\bar y$", fontsize=FS_SMALL, color=st.MUTED, ha="right", va="center")
    edit_arrow(F, WRITE)
    g.text(*(F + [0.25, -0.22]), r"fade, $\alpha$", fontsize=FS_SMALL, color=WRITE, ha="left", va="top")
    # rotation: the shadow's arrow turned by theta
    edit_arrow(RT, WRITE)
    phi = np.linspace(np.arctan2(T[1], T[0]), np.arctan2(RT[1], RT[0]), 30)
    g.plot(1.5 * np.cos(phi), 1.5 * np.sin(phi), color=WRITE, lw=0.5, zorder=3)
    g.text(1.62 * np.cos(phi[15]), 1.62 * np.sin(phi[15]), r"$\theta$", fontsize=FS_SMALL, color=WRITE,
           ha="left", va="center")
    g.text(*(RT + [0.12, 0.0]), "rotation", fontsize=FS_SMALL, color=WRITE, ha="left", va="center")
    g.plot(0, 0, "o", ms=2.4, color=AGENT, zorder=5)
    g.text(-0.15, 0.0, "agent", fontsize=5.6, color=st.MUTED, ha="right", va="center")
    text(ax, x + 3, y + 35.0, f"each held {HOLD} steps, set from the shadow each step", fs=5.6, colour=st.MUTED)
    text(ax, x + 3, y + 39.4, r"$v = (1-\alpha)\,\hat y_{\rm shadow} + \alpha\,\bar y$", fs=FS, colour=WRITE)
    text(ax, x + 3, y + 43.6, r"$v = R_\theta\,\hat y_{\rm shadow}$", fs=FS, colour=WRITE)


def patch_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "e", "Observation patch")
    # the observation's own levels: water set to 10 (need) or 95 (satiety), the true level behind it in grey
    status_bars(ax, x + 11, y + 12, 14, 1.9, 2.8, patched=True)
    text(ax, x + 18, y + 22.6, "10 or 95", fs=5.6, ha="center", colour=WRITE)   # the written value: orange, as every write
    # water out of view: patched for 8 steps, scored within them
    xl = x + 34
    t = timeline_axes(fig, xl, y + 9, w - (xl - x) - 4, 6, (-3, 26), "")
    t.set_ylim(0, 1)
    t.add_patch(Rectangle((0, 0.25), 8, 0.5, fc=PATCH, ec="none"))
    t.plot([-3, 0], [0.5, 0.5], color=NATURAL, lw=1.0)
    t.plot([8, 26], [0.5, 0.5], color=NATURAL, lw=1.0, ls=(0, (2, 1.2)))
    t.set_xticks([0, 8])
    t.set_yticks([])
    t.spines["left"].set_visible(False)
    t.text(-3, 1.25, "water out of view", fontsize=5.6, color=st.MUTED, va="bottom")
    t.plot([0, 8], [1.05, 1.05], color=AGENT, lw=0.6, clip_on=False)
    t.text(8.5, 1.05, "scored", fontsize=5.6, color=AGENT, va="center")
    # before the turn: the unpatched run gives the turn; the second run repeats it and patches from 12 steps before
    t = timeline_axes(fig, xl, y + 24, w - (xl - x) - 4, 11, (-16, 10), "steps from the unpatched turn")
    t.set_ylim(-0.5, 2.6)
    t.set_yticks([0.6, 1.9])
    t.set_yticklabels(["patched", "unpatched"], fontsize=5.6)
    t.plot([-16, 10], [1.9, 1.9], color=NATURAL, lw=1.0)
    t.plot([0], [1.9], marker="v", ms=3.2, color=AGENT)
    t.text(0.6, 2.25, "turn", fontsize=5.6, color=AGENT)
    t.plot([-16, -12], [0.6, 0.6], color=NATURAL, lw=1.0)
    t.add_patch(Rectangle((-12, 0.3), 16, 0.6, fc=PATCH, ec="none", zorder=2))
    t.plot([4, 10], [0.6, 0.6], color=NATURAL, lw=1.0, ls=(0, (2, 1.2)))
    t.axvline(0, color=AGENT, lw=0.5, ls=(0, (1, 1.5)))
    t.axvline(4, color=AGENT, lw=0.6)
    t.text(4.5, 2.25, "scored", fontsize=5.6, color=AGENT)
    t.set_xticks([-12, 0, 4])
    t.set_xticklabels(["−12", "0", "4"])
    t.spines["left"].set_visible(False)
    t.tick_params(axis="y", length=0)


def retention_card(fig, ax, x, y, w, h):
    card(ax, x, y, w, h, "f", "Retention replay")
    t = timeline_axes(fig, x + 9, y + 9, 44, 25, (-0.5, 17.5), "age (steps)", "decoded change")
    s = np.arange(8, 16.01, 0.1)
    t.axvspan(8, 16, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    t.plot(s, np.exp(-(s - 8) / 9.0), color=st.BLUE_RAMP[4], lw=1.0)
    t.plot(s, np.exp(-(s - 8) / 4.0), color=st.BLUE_RAMP[1], lw=1.0)
    t.plot([0, 8], [0, 0], color=NATURAL, lw=1.0)
    t.annotate("", (8, 1.0), (8, 0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=WRITE, mutation_scale=5))
    t.text(7.6, 0.62, r"$\pm 0.5$", fontsize=FS_SMALL, color=WRITE, ha="right", va="center")
    t.text(7.6, 0.44, "edit as c", fontsize=5.6, color=WRITE, ha="right", va="center")   # f borrows c's edit and e's
    t.text(12.0, -0.02, "patched as e", fontsize=5.6, color=WRITE, ha="center", va="center")   # patch (Mathis, 23 Nov)
    t.text(16.3, np.exp(-8 / 9.0), "needy", fontsize=5.6, color=st.BLUE_RAMP[4], va="center")
    t.text(16.3, np.exp(-8 / 4.0), "sated", fontsize=5.6, color=st.BLUE_RAMP[1], va="center")
    # the recorded observations it is replayed on; from 8 to 16 with the body value set low or high
    for a in range(16):
        t.add_patch(Rectangle((a + 0.1, -0.2), 0.8, 0.09, fc=PATCH if a >= 8 else st.AXIS, ec="none",
                              clip_on=False))
    t.set_xticks([0, 8, 16])
    t.set_xticklabels(["spawn", "8", "16"])
    t.set_yticks([])
    t.set_ylim(-0.25, 1.15)
    text(ax, x + 58, y + 18, r"kept $= \dfrac{\Delta \hat y(16)}{\pm 0.5}$", fs=FS)
    text(ax, x + 58, y + 27, "needy − sated", fs=FS_SMALL, colour=st.INK2)


# --- g, h: maps and study design ---------------------------------------------------------------------------------------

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
    letter(ax, 0.3, y + 0.5, "g")             # beside the first map, not above it (Mathis, 23 Nov: saves height)
    tiles = {tag: np.loadtxt(os.path.join(data, f"map_{tag}.csv"), delimiter=",").astype(int) for tag, _ in MAPS}
    scale = 24.0 / max(t.shape[0] for t in tiles.values())     # mm per tile, the largest map 24 mm
    x = 5.0
    for tag, name in MAPS:
        n = tiles[tag].shape[0]
        size = n * scale
        m = inset(fig, x, y + 0.5 + (24 - size), size, size)
        tile_map(m, tiles[tag])
        text(ax, x + size / 2, y + 27.0, name, fs=FS_SMALL, ha="center")
        x += size + 2.5
    return x


def design(ax, x0, y):
    letter(ax, x0 - 1.5, y + 0.5, "h")         # beside the table's head, as g
    cols = ("seeds at\n2,000", "seeds,\nupdates 25-2,000")
    cx = [x0 + 30, x0 + 45]
    for c, s in zip(cx, cols):
        text(ax, c, y + 2.4, s, fs=5.6, ha="center", colour=st.MUTED, linespacing=1.0)
    for i, (name, *cells) in enumerate(DESIGN):
        yy = y + 8.3 + i * 3.6
        text(ax, x0 + 3.0, yy, name, fs=5.6)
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
    ax.set_ylim(H_MM + Y_OFF, Y_OFF)
    ax.set_aspect("equal")
    ax.axis("off")
    network(ax)
    cw, ch, gap = 55.0, 47.0, 3.5
    for c, fn in enumerate((probe_card, readout_card, fade_card)):
        fn(fig, ax, 3.0 + c * (cw + gap), Y_ROWS[0], cw, ch)
    wide = (3 * cw + gap) / 2                      # the second row: two wider cards
    y2 = Y_ROWS[1]
    for c, fn in enumerate((patch_card, retention_card)):
        fn(fig, ax, 3.0 + c * (wide + gap), y2, wide, 42.0)
    yb = Y_ROWS[2]
    xr = maps(fig, ax, args.data, yb)
    design(ax, xr + 2, yb)
    st.save(fig, args.out)


if __name__ == "__main__":
    main()
