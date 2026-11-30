"""Fig. 5 (Methods): where each probe and intervention acts in the network, and what each one does.

    fig5_methods.py --data <figdata/fig5 from figdata_fig5.py: map_<tag>.csv> --out <pdf>

Each panel should give the intuition of its method from the drawing, with a formula and as little text as possible
(Mathis, 23 Nov 2026); the definitions are in the Methods and the caption. Only the methods behind main-text results
(23 Nov: the position edit and the 5,000-update check are supplementary and left out).
  (a) one recorded map per map type (real maps, figdata_fig5.py), to scale; on top, so that the panels are cited in
      order: the Methods describe the maps first (Mathis, 29 Nov 2026);
  (b) the network unrolled over three steps (obs -> encoder -> LSTM -> heads; c thick, h thin); at step t the edit writes c + delta where c leaves the cell and h is recomputed;
      lettered markers where each method acts: the probe reads c with its input X (c), edits (d, e), the patched
      water value (f), the retention perturbation (g);
  (c-g) one card per method: (c) the conditional probe (probe on c and X against the same on a
      shuffled c) and its gain; (d) the read-out and the minimal edit in the states'
      metric, with the Euclidean step and the blind write; (e) the fade ladder and the rotation, held against a shadow
      copy; (f) the observation patch, 8 steps out of view and from 12 steps before the turn of the unpatched run; (g) the
      retention replay, perturbed at age 8 and read at 16 with the body value set low or high;
Everything but the maps is schematic, drawn from the constants of the Methods (16-step holds, the alpha ladder, lead 12,
the 8-step patch, ages 8 and 16 of the retention). Colours shared with Fig. 1: reading blue, every write from outside orange (edits, the blind write, the
perturbation; a patch as in Fig. 1c, the patched level in water blue with an orange arrow from the true level; only the
write itself, what follows from it is drawn in the usual ink), the unedited run and the shadow copy dark grey. The canvas is one axes in
millimetres (y down); timelines and maps are inset axes placed in the same millimetres.
"""
import argparse
import tempfile
import os

import matplotlib._mathtext as mathtext
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style as st
from fig1 import ACT, AGENT, BERRY, BODY, FOG, NATURAL, TILE_CMAP, TRUE_LEVEL, badge, glyph, icon

Y_ROWS = (59.0, 103.0)         # tops of the framed rows c-e and f-g, packed (Mathis, 23 Nov);
                                # the figure within Nature's 170 mm maximum height (Mathis, 24 Nov)
MAP_MM = 25.5                   # the largest map in a, in two pairs (structured, unstructured; Mathis, 24 Nov)
MAPS_Y = -26.9                  # top of the maps row (a), above the network (b, whose heads start at 4.5): its names
                                # end 2.5 mm above the heads, the gap the rows had below (Mathis, 29 Nov)
Y_OFF = MAPS_Y + 0.5            # the canvas starts at the top of the maps, in the drawing's millimetres
W_MM, H_MM = 176.0, Y_ROWS[1] + 36.0 + 1.0 - Y_OFF   # down to the second row of cards (36 mm) and its frame
READ = st.BLUE_RAMP[3]          # probes and read-outs
WRITE = ACT                     # edits into the state
PATCH = BODY[2][2]              # a patched observation value, in water blue as Fig. 1c; the orange arrow is the write
BOX = "#f1f0ec"                 # network blocks
FS, FS_SMALL = 6.6, 6.0   # two text tiers (Mathis, 24 Nov): titles, formulas, block labels and every maths
                          # symbol at FS, so a symbol on a drawing matches its formula; word annotations at FS_SMALL
HOLD = 16                       # steps a fade or a held position edit is held
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MAPS = (("s64", "structured 64"), ("s45", "structured 45"), ("u64", "unstructured 64"), ("u45", "unstructured 45"))
# the original generator is used only in the supplement (Mathis, 15 Oct: main figures show main-text material only)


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


def mark(ax, x, y, k, r=1.7, fs=6.5):
    """Fig. 1's letter badge (white, dark rim), with the letter centred on its own ink rather than on the x-height,
    so ascenders (b, d, f) sit as centred as c and e (Mathis, 24 Nov)."""
    ax.add_patch(Circle((x, y), r, fc="white", ec=AGENT, lw=0.7, zorder=20))
    ink = TextPath((0, 0), k, size=fs, prop=FontProperties(weight="bold")).get_extents()
    ax.annotate(k, (x, y), xytext=(-(ink.x0 + ink.x1) / 2, -(ink.y0 + ink.y1) / 2), textcoords="offset points",
                ha="left", va="baseline", fontsize=fs, color=AGENT, fontweight="bold", zorder=21)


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


def column(ax, x0, cw, name, patched, y=36.5):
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
    text(ax, x, y1 - 2.2, label, fs=FS, ha="center", colour=WRITE)   # one row above the boxes


def wire(ax, xs, ys, colour=st.INK2, lw=0.6):
    ax.plot(xs, ys, color=colour, lw=lw, zorder=2, solid_capstyle="butt")


def network(ax):
    """Steps t-1 and t+1 as closed LSTM boxes; step t drawn as an LSTM cell: c along the top through x f and
    + i*g, the gates f, i, g, o fed from the line of h(t-1) and the encoded observation, and h out through tanh and x o.
    The edit (delta) sits on c after the update and before the output, so c + delta is carried on and h is computed from
    it, for the heads of step t and for the next step. c is drawn thick, h thin."""
    letter(ax, 0.3, 4.5, "b")                           # level with the top of the heads
    cw, Y0, Y1, YC, YG, YB = 26.0, 13.4, 34.5, 18.0, 26.6, 30.9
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
        arrow(ax, (x0 + cw / 2, Y1 + 2.0), (x0 + cw / 2, Y1))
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
    wire(ax, [xin, xin], [Y1 + 2.0, YB])
    ax.plot([xin], [YB], "o", ms=1.8, color=st.INK2, zorder=3)
    for x, g in ((xf, "f"), (xi, "i"), (xg, "g"), (xo, "o")):
        wire(ax, [x, x], [YB, YG + GH / 2])
        block(ax, x - GW / 2, YG - GH / 2, GW, GH, g, fc=BOX, ec=st.INK2, fs=FS, round_=0.5)
    yig = 22.0                                          # i * g, added to c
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
    block(ax, xt - 3.6, 20.1, 7.2, 3.0, "tanh", fc=BOX, ec=st.INK2, fs=FS_SMALL, round_=0.5)
    wire(ax, [xo + GW / 2, xt - 1.5], [YG, YG])
    node(ax, xt, YG, "×")
    wire(ax, [xt, xt, t1], [YG + 1.5, YB, YB])
    arrow(ax, (t1 - 1, YB), (right, YB), lw=LH)
    block(ax, xh - 9, YH0, 18, YH1 - YH0, "heads", fs=FS)
    # h passes over c: a white edge under h cuts a short gap in c, so the two lines do not read as joined
    ax.plot([xh, xh], [YC - 1.6, YC + 1.6], color="white", lw=3.2, zorder=3, solid_capstyle="butt")
    arrow(ax, (xh, YB), (xh, YH1), zorder=4)
    text(ax, xh + 0.8, 11.5, "h", fs=FS)
    for i, k in enumerate("de"):
        mark(ax, xd - 1.9 + i * 3.8, YC - 10.3, k)   # above the write's label, in one row with g (24 Nov)
    # the patched water value in the observation of step t
    mark(ax, t0 + cw + 1.6, 51.1, "f")
    # retention: c perturbed (at age 8), read later (at age 16), panel g
    xr = (left + cw + t0) / 2
    write_arrow(ax, xr, YC, r"$\pm0.5$", both=True)
    mark(ax, xr, YC - 10.3, "g")
    # the probe, below the cell between the observations of t and t+1: it reads c of step t after the update and before
    # the edit (the read-out the edit is computed from), and X, the observations up to t (outlined)
    xr_, yp0, yp1, xp0, xp1 = t0 + 30.0 * sx, 44.0, 51.0, 83.0, 106.0
    ax.plot([xr_, xr_], [YB - 1.4, YB + 1.4], color="white", lw=3.2, zorder=3, solid_capstyle="butt")
    wire(ax, [xr_, xr_], [YC + 1.0, yp0 - 1], READ, 0.8)
    ax.lines[-1].set_zorder(4)
    ax.add_patch(Circle((xr_, YC), 0.9, fc=READ, ec="white", lw=0.4, zorder=6))
    arrow(ax, (xr_, yp0 - 1.2), (xr_, yp0), colour=READ, lw=0.8)
    text(ax, xr_ + 1.0, 38.0, "c", fs=FS, colour=READ)
    ax.add_patch(FancyBboxPatch((2.0, 43.1), t0 + cw + 2.2, 10.6, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="none", ec=READ, lw=0.7, ls=(0, (2.5, 1.5)), zorder=2))
    text(ax, 6.5, 48.1, "…", fs=FS + 1, ha="center", colour=st.MUTED)   # X can reach further back (8 or 32 views)
    arrow(ax, (t0 + cw + 4.4, 47.5), (xp0, 47.5), colour=READ, lw=0.8)
    text(ax, (t0 + cw + 4.0 + xp0) / 2, 46.0, "X", fs=FS, ha="center", colour=READ)
    block(ax, xp0, yp0, xp1 - xp0, yp1 - yp0, "probe", fc="white", ec=READ, lw=0.8, fs=FS, colour=READ)
    mark(ax, xp1 + 2.6, (yp0 + yp1) / 2, "c")
    wire(ax, [right + cw, 174.0], [YC, YC], NATURAL, LC)
    wire(ax, [right + cw, 174.0], [YB, YB])


# --- b-f: one card per method ------------------------------------------------------------------------------------------
def probe_card(fig, ax, x, y, w, h):
    """The conditional probe: the same linear probe W on c with X and on a shuffled c with X, and their errors as bars
    on one scale (Mathis, 23 Nov: error bars, the version that reads at print size). The shuffled bar is split where the
    error with c ends; its hatched remainder is the error that c removes, unlabelled: the gain is that segment's
    share of the bar, not its length, and is given by the formula below, written out rather than as g, a gate in b."""
    card(ax, x, y, w, h, "c", "Conditional probing")   # as the Methods (Hewitt et al. 2021)
    text(ax, x + 3, y + 10.5, r"ridge probe  $\hat y = W^{\mathrm{T}}[c \,\|\, X] + b$", fs=FS, colour=READ)
    text(ax, x + 3, y + 14.6, "X: view now / last 8 / last 32 views", fs=FS_SMALL, colour=st.MUTED)
    x0, e_c, e_s = x + 24.0, 5.3, 15.0                   # the bars' zero and lengths (mm): gain = 1 - 5.3/15
    rows = ((r"$c$", False, r"$\mathrm{err}(c, X)$"), (r"$c_{\rm shuffled}$", True, r"$\mathrm{err}(c_{\rm shuf}, X)$"))
    for row, (lab, shuffled, err) in enumerate(rows):
        yy = y + 18 + row * 9
        order = [3, 0, 2, 1] if shuffled else [0, 1, 2, 3]      # the same records, rows of c permuted
        for i, k in enumerate(order):
            ax.add_patch(Rectangle((x + 3, yy + i * 1.2), 7, 1.2, fc=st.BLUE_RAMP[k], ec="white", lw=0.3, zorder=3))
            ax.add_patch(Rectangle((x + 10.8, yy + i * 1.2), 4, 1.2, fc=["#e6e5df", "#d6d5cd", "#c8c7bd",
                                                                      "#b9b8ad"][i], ec="white", lw=0.3, zorder=3))
        text(ax, x + 6.5, yy + 6.6, lab, fs=FS, ha="center")
        text(ax, x + 12.8, yy + 6.6, "$X$", fs=FS, ha="center")
        arrow(ax, (x + 15.6, yy + 2.4), (x0 - 1.5, yy + 2.4), colour=READ)
        text(ax, (x + 15.6 + x0 - 1.5) / 2, yy + 1.0, "$W$", fs=FS, ha="center", colour=READ)
        e = e_s if shuffled else e_c
        ax.add_patch(Rectangle((x0, yy + 1.1), e, 2.6, fc=st.BLUE_RAMP[0] if shuffled else READ, ec="none", zorder=3))
        if shuffled:                                     # the share of the error that c removes
            ax.add_patch(Rectangle((x0 + e_c, yy + 1.1), e_s - e_c, 2.6, fc="none", ec=READ, lw=0.5, hatch="/////",
                                   zorder=4))
        text(ax, x0 + e + 1.0, yy + 2.4, err, fs=FS)
    ax.plot([x0, x0], [y + 18.3, y + 30.5], color=st.INK2, lw=0.6, zorder=5)
    ax.plot([x0 + e_c, x0 + e_c], [y + 18 + 3.7, y + 27 + 1.1], color=st.INK2, lw=0.5, ls=(0, (1, 1.2)), zorder=5)
    text(ax, x + 3, y + 37.3, r"$\mathrm{gain} = 1 - \dfrac{\mathrm{err}(c, X)}{\mathrm{err}(c_{\rm shuffled}, X)}$", fs=FS, colour=READ)


def readout_card(fig, ax, x, y, w, h):
    """The edit and its control (Mathis, 23 Nov: one idea per panel; the plain version, the caption explains Sigma).
    The state c lies on the level line of its read-out value y-hat; delta (Eq. 1) moves it to the target line v, and
    the blind write moves it along its own level line, where the read-out cannot see it. Both tips lie on the dotted
    ellipse of Sigma's shape around c, the edits of equal size in s.d. of the states; it touches the v line at delta's
    tip, so delta is the smallest edit that reaches v."""
    card(ax, x, y, w, h, "d", "Edit and blind write")
    g = inset(fig, x + 2.0, y + 7.0, 51, 29.5)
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
    g.text(*(c0 + 2.9 * n + [0.1, -0.2]), r"$\hat y$", fontsize=FS, color=st.MUTED, ha="left", va="top")
    g.text(*(c0 + step + 2.2 * n + [0.1, -0.2]), r"$v$", fontsize=FS, color=st.INK2, ha="left", va="top")
    ellipse(c0, size, ec=st.MUTED, lw=0.5, ls=(0, (1.5, 1.2)), zorder=2)   # the edits of equal size around c
    g.text(c0[0] - 0.35, c0[1] - size * np.sqrt(vals[0]) - 0.05, "equal size", fontsize=FS_SMALL, color=st.MUTED,
           ha="right", va="top")
    g.text(c0[0] - size * np.sqrt(vals[1]) - 0.12, c0[1], r"$\Sigma$", fontsize=FS, color=st.MUTED, ha="right",
           va="center")
    g.add_patch(FancyArrowPatch(c0, c0 + d_maha, arrowstyle="-|>", mutation_scale=5, lw=0.9, color=WRITE,
                                shrinkA=0, shrinkB=0, zorder=4))
    g.add_patch(FancyArrowPatch(c0, c0 + d_blind, arrowstyle="-|>", mutation_scale=5, lw=0.9, color=WRITE,
                                ls=(0, (3, 1.5)), shrinkA=0, shrinkB=0, zorder=3))
    w0 = c0 - 2.2 * n                                   # the read-out's direction, off the arrows
    g.add_patch(FancyArrowPatch(w0, w0 + step * 0.85, arrowstyle="-|>", mutation_scale=4, lw=0.8, color=READ,
                                shrinkA=0, shrinkB=0, zorder=3))
    g.text(*(w0 + step * 0.45 + [0.15, -0.05]), "$W$", fontsize=FS, color=READ, ha="left", va="center")
    g.plot(*c0, "o", ms=2.4, color=AGENT, zorder=5)
    g.text(c0[0] + 0.1, c0[1] - 0.2, "$c$", fontsize=FS, ha="center", va="top")
    tip = c0 + d_maha
    g.text(tip[0] + 0.2, tip[1], r"$\delta$", fontsize=FS, color=WRITE, ha="left", va="center")
    tb = c0 + d_blind
    g.text(tb[0] - 0.15, tb[1] + 0.12, "blind", fontsize=FS_SMALL, color=WRITE, ha="right", va="bottom")
    text(ax, x + 3, y + 37.3, r"$\delta = \Sigma W (W^{\mathrm{T}} \Sigma W)^{-1} (v - \hat y)$", fs=FS, colour=WRITE)


def fade_card(fig, ax, x, y, w, h):
    """The fade and the rotation of the remembered position 8 steps back (Fig. 3a's experiment), in Fig. 1's memory
    language (Mathis, 23 Nov): fog ground (what the agent holds, as in Fig. 1's thought cloud), the tiles its views took
    in along the last 8 steps in their map colour, the walked trail (white dashed), the white 3 x 3 square of what it sees
    now, the agent glyph; the shadow's read-out of the position 8 steps back as Fig. 1's 'past read out' (white dotted
    ring), each edit's target as its 'past written in' (orange dotted line to an orange ring), the rotation as Fig. 1b's
    curved arrow about the agent. The shadow is a copy of the agent's memory on the agent's tile. Geometry as the path
    edits occur (structured 64 at 2,000): the position 8 steps back lies 4-8 tiles away in walking distance (median 6),
    here 8 steps with one turn, so the green is exactly the corridor the 3 x 3 view swept (Mathis, 23 Nov); y-bar, the
    read-out of the mean state, lies within 0.06-0.2 tiles of the agent, so the fade shortens the read-out toward the
    agent (y-bar is drawn about 2 tiles out so that it can be seen, Mathis, 23 Nov); the rotation's angle is drawn at
    random per event (105 degrees here, so that the drawing fills the card, Mathis, 23 Nov). The read-out is drawn at the trail's start (decoded offsets are 1.8-2.6 tiles
    at the median), so the fade's target (alpha = 0.5; dots at 0.25 and 0.75) lies outside the view. The targets are written into c by the edit delta of panel d, held for HOLD steps and set from the shadow each
    step (caption)."""
    card(ax, x, y, w, h, "e", "Fade and rotation")
    xl, yl = (-4.7, 6.6), (-1.6, 4.6)                  # the whole swept area and the rotation's target in view
    g = inset(fig, x + (w - 43) / 2, y + 6.5, 43, 43 * (yl[1] - yl[0]) / (xl[1] - xl[0]))   # square tiles, full card width
    g.set_xlim(*xl)
    g.set_ylim(*yl)
    g.set_aspect("equal")
    g.axis("off")
    g.add_patch(Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], fc=FOG, ec="none", zorder=0))   # memory
    trail = [(5, 3), (5, 2), (5, 1), (5, 0), (4, 0), (3, 0), (2, 0), (1, 0), (0, 0)]   # the last 8 steps: south, then west
    seen = {(cx + dx, cy + dy) for cx, cy in trail for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    for cx, cy in seen:                                 # what the views took in along them
        g.add_patch(Rectangle((cx - 0.51, cy - 0.51), 1.02, 1.02, fc=TILE_CMAP(2 / 5.0), ec="none", zorder=1))
    g.plot(*np.array(trail).T, color="white", lw=1.0, ls=(0, (2.2, 1.3)), zorder=3)
    g.add_patch(Rectangle((-1.5, -1.5), 3, 3, fill=False, ec="white", lw=0.9, zorder=2))   # what it sees now

    def rot(deg, p):
        a = np.deg2rad(deg)
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ p

    T = np.array(trail[0], float)                       # the shadow's read-out: the position 8 steps back
    RT = rot(105, T)                                    # turned by theta
    M = np.array([1.85, -0.95])                         # y-bar, drawn apart from the agent to be seen (measured 0.06-0.2)
    F = 0.5 * T + 0.5 * M                               # the fade's target, alpha = 0.5
    g.add_patch(Circle(T, 0.3, fill=False, ec="white", lw=1.3, ls=(0, (1.5, 1)), zorder=5))
    # the read-out as a vector from the agent: the one both edits act on
    g.add_patch(FancyArrowPatch((0, 0), T, arrowstyle="-|>", mutation_scale=5, lw=0.9, color="white",
                                shrinkA=4.5, shrinkB=4.5, zorder=4))
    g.text(T[0], T[1] + 0.4, r"$\hat y_{\rm shadow}$", fontsize=FS, color=NATURAL, ha="center", va="bottom")
    # the fade's track to y-bar
    g.plot(*np.array([T, M]).T, color=WRITE, lw=0.5, ls=(0, (1, 2)), zorder=3)
    for a in (0.25, 0.75):
        g.plot(*((1 - a) * T + a * M), "o", ms=1.6, color=WRITE, zorder=4)
    g.plot(*M, "o", ms=3.0, mfc="white", mec=st.MUTED, mew=0.6, zorder=9)
    g.text(M[0] + 0.22, M[1] - 0.05, r"$\bar y$", fontsize=FS, color=st.MUTED, ha="left", va="center")
    # the targets: Fig. 1's past written in
    for P in (F, RT):
        g.plot([0, P[0]], [0, P[1]], color=WRITE, lw=0.9, ls=(0, (1, 1.2)), zorder=4)
        g.add_patch(Circle(P, 0.3, fill=False, ec=WRITE, lw=1.0, zorder=5))
    u = (M - T) / np.hypot(*(M - T))
    n = np.array([u[1], -u[0]])
    n = n if n[0] > 0 else -n                           # the track's right side, away from the agent
    # the fade: its target labelled with its share of the way to y-bar (Mathis, 23 Nov)
    g.text(F[0] - 0.2, F[1] - 0.36, r"$\alpha{=}0.5$", fontsize=FS, color=WRITE, ha="left", va="top")
    # the rotation: Fig. 1b's curved arrow about the agent
    a0, a1, r = np.arctan2(T[1], T[0]), np.arctan2(RT[1], RT[0]), 1.15
    g.add_patch(FancyArrowPatch(r * np.array([np.cos(a0), np.sin(a0)]), r * np.array([np.cos(a1), np.sin(a1)]),
                                arrowstyle="-|>", mutation_scale=5, lw=0.9, color=WRITE,
                                connectionstyle="arc3,rad=0.55", shrinkA=0, shrinkB=0, zorder=6))
    g.text(1.45 * np.cos((a0 + a1) / 2), 1.45 * np.sin((a0 + a1) / 2) + 0.15, r"$R_\theta$", fontsize=FS,
           color=WRITE, ha="center", va="center")
    glyph(g, (0, 0), 0.3, zorder=8, heading=180)
    text(ax, x + 3, y + 33.6, r"$v = (1-\alpha)\,\hat y_{\rm shadow} + \alpha\,\bar y$", fs=FS, colour=WRITE)
    text(ax, x + 3, y + 37.6, r"$v = R_\theta\,\hat y_{\rm shadow}$", fs=FS, colour=WRITE)


def route(g, cells, colour, lw, arrow=True, off=0.0, zorder=6):
    """A route through cell centres in Fig. 1's style (dashed, its last step an arrowhead); off shifts it diagonally so
    two routes over the same cells stay apart."""
    p = np.array(cells, float) + off
    if arrow and len(p) > 1:
        d = p[-1] - p[-2]
        tip_base = p[-1] - d / np.hypot(*d) * 0.55
        g.plot(*np.vstack([p[:-1], tip_base]).T, color=colour, lw=lw, ls=(0, (2.5, 1.5)), zorder=zorder,
               solid_capstyle="butt", dash_capstyle="butt")
        g.add_patch(FancyArrowPatch(tip_base, p[-1], arrowstyle="-|>", mutation_scale=6, lw=lw, color=colour,
                                    shrinkA=0, shrinkB=0, zorder=zorder))
    else:
        g.plot(*p.T, color=colour, lw=lw, ls=(0, (2.5, 1.5)), zorder=zorder)


def patch_card(fig, ax, x, y, w, h):
    """The observation patch on a trip, in Fig. 1c's language (Mathis, 23 Nov): a plain map (the world, not a memory:
    no fog), the main water (one tile, no ring: Mathis, 24 Nov), the trip out so far (white dashed, from the tile
    beside the water), the agent with its view square where
    the patch starts, 12 steps before the unpatched run's turn; the unpatched run's course (grey dashed) out to the
    turn and back to the main water (as Fig. 1c), the patched course (orange dashed) straight back to it; a key under
    the status bars names the routes and the turn (24 Nov), so the map carries no text. Geometry from the trip pilot
    (structured 64: patch start 3 (2-6) tiles out, turn 8 (5-13)); the routes are schematic, as in Fig. 1. Right:
    what the agent perceives during the patch, as Fig. 1c; no step labels and no level text (24 Nov: the caption
    gives 12, 4 and the set levels)."""
    card(ax, x, y, w, h, "f", "Observation patch")
    water = (0, 0)
    out = [(1, 0), (2, 0), (3, 0)]                      # the trip so far, from the tile beside the water
    natural = [(3, 0), (4, 0), (4, -1), (5, -1), (5, -2), (6, -2), (6, -1), (6, 0), (6, 1), (6, 2), (6, 3),
               (5, 3), (4, 3), (3, 3), (2, 3), (1, 3), (1, 2), (1, 1), (0, 1)]   # out to the turn, back to the water
    turn = 10
    patched = [(3, 0), (3, -1), (2, -1), (1, -1), (0, -1)]   # turned home: beside the main water
    foliage = [(-1, 2), (-1, -2), (2, -2), (4, 1), (7, 1)]
    xl, yl = (-1.6, 7.6), (-2.6, 3.6)
    g = inset(fig, x + 2.0, y + 7.0, 27.0 * (xl[1] - xl[0]) / (yl[1] - yl[0]), 27.0)
    g.set_xlim(*xl)
    g.set_ylim(*yl)
    g.set_aspect("equal")
    g.axis("off")
    for cx in range(int(np.floor(xl[0])), int(np.ceil(xl[1])) + 1):
        for cy in range(int(np.floor(yl[0])), int(np.ceil(yl[1])) + 1):
            kind = 1 if (cx, cy) == water else 4 if (cx, cy) in foliage else 2
            g.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1, 1, fc=TILE_CMAP(kind / 5.0), ec="none", zorder=0))
            if kind == 4:
                for dx, dy in ((-0.15, 0.18), (0.18, -0.12), (-0.2, -0.2)):
                    g.add_patch(Circle((cx + dx, cy + dy), 0.09, fc=BERRY, ec="none", zorder=1))
    g.add_patch(Rectangle((xl[0], yl[0]), xl[1] - xl[0], yl[1] - yl[0], fill=False, ec=st.AXIS, lw=0.6, zorder=9))
    route(g, [(0.6, 0)] + out, "white", 1.2, arrow=False)   # from the water tile's edge
    # the own course, broken around the turn sign so the sign stays clear (Mathis, 24 Nov)
    tp = np.array(natural[turn], float)
    before = tp + 0.4 * (np.array(natural[turn - 1]) - tp) / np.hypot(*(np.array(natural[turn - 1]) - tp))
    after = tp + 0.3 * (np.array(natural[turn + 1]) - tp) / np.hypot(*(np.array(natural[turn + 1]) - tp))
    route(g, natural[:turn] + [tuple(before)], NATURAL, 1.0, arrow=False, off=0.12)
    route(g, [tuple(after)] + natural[turn + 1:], NATURAL, 1.0, off=0.12)
    route(g, patched, WRITE, 1.2, off=-0.12)
    t = np.array(natural[turn], float) + 0.12
    g.plot(*t, marker="v", ms=4.0, color=AGENT, zorder=8)
    g.add_patch(Rectangle((out[-1][0] - 1.5, out[-1][1] - 1.5), 3, 3, fill=False, ec="white", lw=1.0, zorder=7))
    glyph(g, out[-1], 0.42, zorder=10, heading=0)
    # what it perceives during the patch: the water level set, the true level behind it in grey (Fig. 1c)
    status_bars(ax, x + 59.0, y + 7.5, 20.0, 2.8, 4.1, patched=True)
    # key, as Fig. 1's: what the routes and the triangle are
    kx, ky, step = x + 55.5, y + 21.0, 3.4
    for j, (colour, lw, name) in enumerate((("white", 1.2, "walked so far"), (NATURAL, 1.0, "unpatched course"),
                                            (WRITE, 1.2, "patched course"), (None, 0, "turn"))):
        yy = ky + j * step
        if colour is None:
            ax.plot(kx + 2.5, yy, marker="v", ms=4.0, color=AGENT, zorder=4)
        else:
            if colour == "white":
                ax.add_patch(Rectangle((kx, yy - 1.3), 5.0, 2.6, fc=TILE_CMAP(2 / 5.0), ec="none", zorder=3))
            ax.plot([kx + 0.4, kx + 4.6], [yy, yy], color=colour, lw=lw, ls=(0, (2.5, 1.5)), zorder=4)
        text(ax, kx + 6.3, yy, name, fs=FS_SMALL)


def retention_card(fig, ax, x, y, w, h):
    """The retention replay with both copies drawn (Mathis, 24 Nov): one life up to age 8, split there by the edit of
    c into a +0.5 and a -0.5 copy, both run on the next 8 observations with the body value set low (needy) or high
    (sated); the gap left at 16 is the retention r (the copies start 1 apart, so no ratio is needed). The replay up to
    the edit is drawn compressed, so the window 8-16 gets the width (schematic)."""
    card(ax, x, y, w, h, "g", "Retention replay")
    needy, sated = st.BLUE_RAMP[4], st.BLUE_RAMP[1]
    k = 0.4                                             # the replay up to the edit, compressed: 8 steps in 3.2 units
    u = lambda a: np.where(np.asarray(a) <= 8, k * np.asarray(a), 8 * k + (np.asarray(a) - 8))
    t = timeline_axes(fig, x + 9, y + 8.0, 43, 21.5, (-0.3, 8 * k + 9.6), "age (steps)", r"decoded value $\hat y$")
    s_ = np.arange(8, 16.01, 0.1)
    e8, e16 = u(8), u(16)
    t.axvspan(e8, e16, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    t.plot([0, e8], [0, 0], color=NATURAL, lw=1.0, zorder=2)
    for tau, col in ((9.0, needy), (4.0, sated)):
        for sg in (1, -1):
            t.plot(u(s_), sg * 0.5 * np.exp(-(s_ - 8) / tau), color=col, lw=1.0, zorder=3)
    t.annotate("", (e8, 0.5), (e8, -0.5), arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=WRITE, mutation_scale=5,
                                                         shrinkA=0, shrinkB=0))
    t.text(e8 - 0.25, 0.5, r"$+0.5$", fontsize=FS, color=WRITE, ha="right", va="center")
    t.text(e8 - 0.25, -0.5, r"$-0.5$", fontsize=FS, color=WRITE, ha="right", va="center")
    t.text(e8 - 0.25, 0.2, "edit as d", fontsize=FS_SMALL, color=WRITE, ha="right", va="center")
    t.text(u(11.6), 0.5 * np.exp(-3.6 / 9) + 0.04, "needy", fontsize=FS_SMALL, color=needy, ha="left", va="bottom")
    t.text(u(12.6), 0.5 * np.exp(-4.6 / 4) - 0.03, "sated", fontsize=FS_SMALL, color=sated, ha="center", va="top")
    n, sa = 0.5 * np.exp(-8 / 9), 0.5 * np.exp(-8 / 4)
    for x0, gap, col in ((e16 + 0.4, n, needy), (e16 + 1.4, sa, sated)):
        t.annotate("", (x0, gap), (x0, -gap), arrowprops=dict(arrowstyle="<->", lw=0.7, color=col, mutation_scale=4,
                                                              shrinkA=0, shrinkB=0), annotation_clip=False)
    t.text(e16 + 0.4, -n - 0.04, r"$r_{\rm needy}$", fontsize=FS, color=needy, ha="center", va="top",
           clip_on=False)
    t.text(e16 + 1.75, 0.0, r"$r_{\rm sated}$", fontsize=FS, color=sated, ha="left", va="center", clip_on=False)
    t.text(u(12.0), -0.68, "body set low / high", fontsize=FS_SMALL, color=WRITE, ha="center", va="center")
    for a_ in range(16):
        w_ = k if a_ < 8 else 1.0
        t.add_patch(Rectangle((float(u(a_)) + 0.1 * w_, -0.86), 0.8 * w_, 0.07, fc=PATCH if a_ >= 8 else st.AXIS,
                              ec="none", clip_on=False))
    t.set_xticks([0, e8, e16])
    t.set_xticklabels(["spawn", "8", "16"])
    t.set_yticks([])
    t.set_ylim(-0.9, 0.62)
    text(ax, x + 61.0, y + 15.5, r"$r = \hat y_{+}(16) - \hat y_{-}(16)$", fs=FS)
    text(ax, x + 61.0, y + 22.5, r"$r_{\rm needy} - r_{\rm sated}$", fs=FS)


# --- g: maps -----------------------------------------------------------------------------------------------------------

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
    letter(ax, 0.3, y + 0.5, "a")             # beside the first map, not above it (Mathis, 23 Nov: saves height)
    tiles = {tag: np.loadtxt(os.path.join(data, f"map_{tag}.csv"), delimiter=",").astype(int) for tag, _ in MAPS}
    scale = MAP_MM / max(t.shape[0] for t in tiles.values())     # mm per tile, the largest map MAP_MM
    sizes = [tiles[tag].shape[0] * scale for tag, _ in MAPS]
    half, inner = (3 * 55.0 + 3.5) / 2, 6.0      # two pairs, each centred over a card of the second row of cards (f, g)
    for p in range(2):
        pair = sizes[2 * p: 2 * p + 2]
        x = 3.0 + p * (half + 3.5) + (half - sum(pair) - inner) / 2
        for (tag, name), size in zip(MAPS[2 * p: 2 * p + 2], pair):
            m = inset(fig, x, y + 0.5 + (MAP_MM - size), size, size)
            tile_map(m, tiles[tag])
            text(ax, x + size / 2, y + MAP_MM + 2.4, name, fs=FS_SMALL, ha="center")
            x += size + inner


_FONT_DIR = tempfile.TemporaryDirectory()   # lives until the figure is saved


def symbol_as_truetype():
    """Standard Symbols PS (the URW clone of Adobe Symbol) is installed only with CFF outlines, which matplotlib embeds
    as TrueType anyway and so writes a malformed PDF font. Convert its outlines to quadratic TrueType (fontTools'
    otf2ttf recipe) under a family name of its own, register it, and return that name. Stops if the font is missing."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    src = font_manager.findfont("Standard Symbols PS", fallback_to_default=False)
    if os.path.basename(src) != "StandardSymbolsPS.otf":
        raise SystemExit(f"Standard Symbols PS resolved to {src}, not StandardSymbolsPS.otf")
    font = TTFont(src)
    order, glyphs = font.getGlyphOrder(), font.getGlyphSet()
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    font["glyf"], font["loca"] = glyf, newTable("loca")
    font["maxp"] = newTable("maxp")
    font["maxp"].tableVersion = 0x00010000
    for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(font["maxp"], k, 0 if k != "maxZones" else 1)
    font["head"].glyphDataFormat = 0
    font["post"].formatType = 2.0
    font["post"].extraNames, font["post"].mapping = [], {}
    font["post"].glyphOrder = order
    for tag in ("CFF ", "VORG"):
        if tag in font:
            del font[tag]
    font.sfntVersion = "\x00\x01\x00\x00"
    family = "Standard Symbols PS TT"
    for rec in font["name"].names:
        if rec.nameID in (1, 4, 16):
            rec.string = family
        elif rec.nameID == 6:
            rec.string = family.replace(" ", "")
    out = os.path.join(_FONT_DIR.name, "StandardSymbolsPS-TT.ttf")
    font.save(out)
    font_manager.fontManager.addfont(out)
    return family


def maths_in_arial():
    """Fig. 5's formulas and symbols in Arial like its text, Greek in Symbol (Figs 1-4 hold no maths; matplotlib's default is DejaVu),
    and sub- and superscripts at 0.84 of their base instead of 0.7, so that on 6-pt labels they stay at 5 pt, NMI's
    minimum (Mathis, 24 Nov); superscripts sit lower and nearer their symbol to match. The shrink factor and the
    script constants are module state of matplotlib's mathtext: stop if they are not there."""
    for name in ("SHRINK_FACTOR", "FontConstantsBase", "_font_constant_mapping"):
        if not hasattr(mathtext, name):
            raise SystemExit(f"matplotlib._mathtext has no {name}: check how this matplotlib sets scripts")
    mathtext.SHRINK_FACTOR = 0.84

    class ArialConstants(mathtext.FontConstantsBase):   # the larger scripts sit lower and closer to their symbol
        sup1 = 0.5
        delta_slanted = 0.05

    mathtext._font_constant_mapping["Arial"] = ArialConstants
    # Greek letters in the Symbol font, as NMI asks (Mathis, 24 Nov): Standard Symbols PS, the metric clone of Adobe
    # Symbol, holds its Greek at the Latin code points of the Symbol encoding, so each Greek letter is sent to the
    # 'sf' slot (this figure sets nothing in \mathsf) at its Symbol code point.
    if not hasattr(mathtext.UnicodeFonts, "_map_virtual_font"):
        raise SystemExit("matplotlib._mathtext.UnicodeFonts has no _map_virtual_font: check how it picks glyphs")
    symbol = symbol_as_truetype()
    greek = dict(zip("αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩϑϕς", "abgdezhqiklmnxoprstufcywGDQLXPSUFYWJjV"))

    def to_symbol(self, fontname, font_class, uniindex):
        if chr(uniindex) in greek:
            return "sf", ord(greek[chr(uniindex)])
        return fontname, uniindex

    mathtext.UnicodeFonts._map_virtual_font = to_symbol
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.sf": symbol, "mathtext.fallback": "stixsans"})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    maths_in_arial()
    fig = plt.figure(figsize=(W_MM * st.MM, H_MM * st.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(H_MM + Y_OFF, Y_OFF)
    ax.set_aspect("equal")
    ax.axis("off")
    network(ax)
    cw, ch, gap = 55.0, 42.0, 3.5
    for c, fn in enumerate((probe_card, readout_card, fade_card)):
        fn(fig, ax, 3.0 + c * (cw + gap), Y_ROWS[0], cw, ch)
    wide = (3 * cw + gap) / 2                      # the second row: two wider cards
    y2 = Y_ROWS[1]
    for c, fn in enumerate((patch_card, retention_card)):
        fn(fig, ax, 3.0 + c * (wide + gap), y2, wide, 36.0)
    maps(fig, ax, args.data, MAPS_Y)
    st.save(fig, args.out)


if __name__ == "__main__":
    main()
