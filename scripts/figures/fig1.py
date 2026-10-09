"""Fig. 1 (Introduction): agents in their world, what is inside them, and how the study reads and changes it.

    fig1.py --data <figdata/fig1 from figdata_fig1.py: map_B.csv> --out <pdf>

One integrated, schematic panel on a real map (B, from a recorded episode; colours of the old map figure, foliage
marked with berries). Agent A walks east: a probe reads from its memory where it was 8 steps ago (a); an edit turns
that remembered past by 90 degrees, so it "came from" the south (dotted, in the cloud only), and the agent keeps going
away from it, north (b, the rotated trace of Act 2). The manipulations are drawn inside the agents (cloud, card); the
map shows only behaviour. Agent B is on a trip from its main water: shown a patched, low water level (blue)
while its true level is high (grey, behind), it turns home earlier than on its natural loop (c). The paths are schematic,
placed on open grass, and follow the measured effects. Two shapes for two targets: a white thought cloud holds A's
memory of the path, drawn as a small map (a, b act on the memory); a card linked to B's view square holds what B
observes, its 3x3 view and its body readouts as status bars marked by a cross, a berry and a drop (c acts on the
observation, not on the body).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge

import style as st

# old map figure: void, water, grass, scrub, foliage, stone
TILE_COLOURS = ["#ffffff", "#3a78c9", "#a8cf84", "#c9d6a0", "#4f7f2f", "#8f8f8f"]
TILE_CMAP = ListedColormap(TILE_COLOURS)
BERRY = "#d23c3c"
ACT = "#e8590c"          # manipulations and their effects (apart from the map colours)
NATURAL = "#4a4844"      # the unmanipulated course
AGENT = "#111111"

# schematic paths (row, col) on map_B.csv: cardinal steps only (agents move north, south, east or west), all on grass
A_HERE = (10, 9)                                             # foliage at (11, 8) is in its view
A_TRAIL = [(10, c) for c in range(1, 10)]                    # walking east, now at (10, 9): the 8 steps in the cloud
A_ARRIVED = [(10, c) for c in range(0, 10)]                  # on the map the trail comes in from the left edge
A_NATURAL = [(10, c) for c in range(9, 15)]
# the past position the probe reads, 8 steps back, is marked in the cloud only; the edit rotates that remembered position by 90 degrees (west -> south, same distance; also in the cloud only), and the
# agent then heads away from it, its course rotated by the same 90 degrees (east -> north)
A_STEERED = [(10, 9), (9, 9), (8, 9), (7, 9)]
B_HERE, B_HOME_WATER = (22, 20), (17, 16)                    # foliage at (23, 21) is in its view
B_HEADING = -90                                              # arrived walking south
B_OUT = [(17, 17), (18, 17), (19, 17), (19, 18), (20, 18), (20, 19), (21, 19), (21, 20), (22, 20)]
B_NATURAL = [(22, 20), (22, 21), (22, 22), (23, 22), (24, 22), (25, 22), (25, 23), (25, 24), (25, 25),
             (24, 25), (23, 25), (22, 25), (21, 25), (20, 25), (19, 25), (18, 25), (18, 24), (18, 23), (18, 22),
             (18, 21), (18, 20), (18, 19), (18, 18), (17, 18), (17, 17)]
B_PATCHED = [(22, 20), (21, 20), (20, 20), (20, 19), (19, 19), (19, 18), (18, 18), (17, 18), (17, 17)]

def xy(cells, off=0.0):
    a = np.array(cells, float)
    return a[:, 1] + off, a[:, 0] + off


def board(ax, tiles):
    ax.imshow(tiles, cmap=TILE_CMAP, vmin=-0.5, vmax=5.5, interpolation="nearest")
    for r, c in np.argwhere(tiles == 4):        # berries on foliage
        for dr, dc in ((-0.18, -0.15), (0.12, 0.18), (0.2, -0.2)):
            ax.add_patch(Circle((c + dc, r + dr), 0.09, fc=BERRY, ec="none", zorder=2))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():   # a thin frame, as around the key below
        s.set_visible(True)
        s.set_color(st.AXIS)
        s.set_linewidth(0.6)


def agent(ax, cell, heading):
    """A filled body with a wedge for the facing direction (heading in degrees, 0 = east; the y axis points down)."""
    r, c = cell
    ax.add_patch(Rectangle((c - 1.5, r - 1.5), 3, 3, fill=False, ec="white", lw=1.0, zorder=7))
    ax.add_patch(Circle((c, r), 0.42, fc=AGENT, ec="white", lw=0.6, zorder=8))
    ax.add_patch(Wedge((c, r), 0.42, -heading - 35, -heading + 35, fc="#f2c94c", ec="none", zorder=9))


def path(ax, cells, colour, lw=1.4, ls="-", arrow=True, zorder=6, off=0.0):
    """A path through cell centres; with arrow, the line stops where the head begins and the head ends at the last
    cell, so no line shows past the arrowhead."""
    x, y = xy(cells, off)
    if arrow and len(cells) > 1:
        head = 0.55                                     # tiles of the last segment taken by the arrowhead
        dx, dy = x[-1] - x[-2], y[-1] - y[-2]
        n = np.hypot(dx, dy)
        bx, by = x[-1] - dx / n * head, y[-1] - dy / n * head
        ax.plot(list(x[:-1]) + [bx], list(y[:-1]) + [by], color=colour, lw=lw, ls=ls, zorder=zorder,
                solid_capstyle="butt", dash_capstyle="butt")
        ax.add_patch(FancyArrowPatch((bx, by), (x[-1], y[-1]), arrowstyle="-|>", mutation_scale=7, lw=lw,
                                     color=colour, shrinkA=0, shrinkB=0, zorder=zorder))
    else:
        ax.plot(x, y, color=colour, lw=lw, ls=ls, zorder=zorder, solid_capstyle="round")


def fading(ax, cells, colour, lw, dash, tile_pt, start=None):
    """A dashed path that fades in from its oldest end (alpha 0.1 -> 1), drawn cell by cell with the dash pattern
    continued across cells (tile_pt: points per tile), so it reads as one line. start: an x to begin from, west of the
    first cell (the map's edge), for a path along a row."""
    x, y = xy(cells)
    if start is not None:
        x, y = np.concatenate([[start], x]), np.concatenate([[y[0]], y])
    period = sum(dash) * lw
    for i in range(len(x) - 1):
        alpha = 0.1 + 0.9 * (i + 1) / (len(x) - 1)
        offset = (i * tile_pt) % period
        ax.plot(x[i:i + 2], y[i:i + 2], color=colour, lw=lw, ls=(offset, dash), alpha=alpha, zorder=6,
                solid_capstyle="butt", dash_capstyle="butt")


def trail(ax, cells):
    x, y = xy(cells)
    ax.scatter(x, y, s=np.linspace(2, 9, len(cells)), color="white", ec="none", alpha=0.95, zorder=5)


def turn(ax, centre, radius, zorder):
    """The edit's 90-degree turn, west to south about the agent (in the cloud), its radius a fixed share of the 8-step
    trail (TURN)."""
    x, y = centre
    ax.add_patch(FancyArrowPatch((x - radius, y), (x, y + radius), arrowstyle="-|>", mutation_scale=6, lw=1.0,
                                 color=ACT, connectionstyle="arc3,rad=0.41", shrinkA=0, shrinkB=0, zorder=zorder))


def ring(ax, cell, colour, ls="-", lw=1.1, radius=0.62):
    r, c = cell
    ax.add_patch(Circle((c, r), radius, fill=False, ec=colour, lw=lw, ls=ls, zorder=7))


def badge(ax, x, y, k, r=0.45):
    """A letter marker (a read, b write, c patch), referred to by the caption: white with a dark rim, so orange stays
    the change. The letter is centred on its x-height, not on its box."""
    ax.add_patch(Circle((x, y), r, fc="white", ec=AGENT, lw=0.7, zorder=20))
    fs = 6.5
    ax.annotate(str(k), (x, y), xytext=(0, -0.27 * fs), textcoords="offset points", ha="center", va="baseline",
                fontsize=fs, color=AGENT, fontweight="bold", zorder=21)


def label(ax, x, y, text, ha="left", va="center", colour=None):
    ax.text(x, y, text, ha=ha, va=va, fontsize=5.8, color=colour or st.INK, zorder=14, linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def map_panel(ax, tiles, tile_pt):
    board(ax, tiles)
    # agent A: its past is read (a) and rewritten (b) in the cloud; the map shows only what it does
    fading(ax, A_ARRIVED, "white", 1.2, (2.5, 1.5), tile_pt, start=-0.5)   # from the map's edge, fading into the past
    path(ax, A_NATURAL, NATURAL, lw=1.0, ls=(0, (2.5, 1.5)))
    path(ax, A_STEERED, ACT, lw=1.2, ls=(0, (2.5, 1.5)))   # the course after the change
    agent(ax, A_HERE, 0)
    # agent B: shown thirst (3), turns home earlier
    path(ax, B_NATURAL, NATURAL, lw=1.0, ls=(0, (2.5, 1.5)), off=0.2)
    path(ax, B_OUT, "white", lw=1.2, ls=(0, (2.5, 1.5)), arrow=False)
    path(ax, B_PATCHED, ACT, lw=1.2, ls=(0, (2.5, 1.5)), off=-0.2)   # the course after the change
    ring(ax, B_HOME_WATER, "white", lw=1.2)
    agent(ax, B_HERE, B_HEADING)


TRUE_LEVEL = "#c4c3bd"   # the true water level, beside the level shown to the agent
BODY = [("health", 0.85, "#008300"), ("food", 0.65, "#e34948"), ("water", 0.15, "#86b6ef")]   # water bar lighter than water tiles


def water_bar(ax, x, y_bottom, width=0.7, height=2.6, true=0.85, patched=0.15):
    """Agent B's water: the patched level (blue) in front of the true level (grey); the arrow is the patch."""
    ax.add_patch(Rectangle((x, y_bottom - height), width, height, fc="white", ec=AGENT, lw=0.6, zorder=16))
    ax.add_patch(Rectangle((x, y_bottom - height * true), width, height * true, fc=TRUE_LEVEL, ec="none", zorder=17))
    ax.add_patch(Rectangle((x, y_bottom - height * patched), width, height * patched, fc=BODY[2][2], ec="none",
                           zorder=18))
    ax.add_patch(FancyArrowPatch((x + width / 2, y_bottom - height * true + 0.15),
                                 (x + width / 2, y_bottom - height * patched - 0.05), arrowstyle="-|>",
                                 mutation_scale=6, lw=1.0, color=ACT, shrinkA=0, shrinkB=0, zorder=19))


def glyph(ax, centre, radius, zorder=17, heading=0):
    """The agent symbol of the map, at a smaller size (heading as in agent())."""
    ax.add_patch(Circle(centre, radius, fc=AGENT, ec="white", lw=0.5, zorder=zorder))
    ax.add_patch(Wedge(centre, radius, -heading - 35, -heading + 35, fc="#f2c94c", ec="none", zorder=zorder + 1))


def cloud(ax, centre, radius, start, fc):
    """A thought cloud (scalloped rim) with three growing dots from start, beside the agent's head, towards it: the
    mind. Map coordinates: x = column, y = row, y down."""
    c = np.asarray(centre, float)
    lobes = [c + 0.78 * radius * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 11)[:-1]]
    for z, grow, ec in ((15, 0.0, AGENT), (15.5, -0.06, "none")):   # rims, then fills that hide the inner arcs
        for p in lobes:
            ax.add_patch(Circle(p, 0.3 * radius + grow, fc=fc, ec=ec, lw=1.0, zorder=z))
    ax.add_patch(Circle(c, 0.8 * radius, fc=fc, ec="none", zorder=15.6))
    start = np.asarray(start, float)
    u = (start - c) / np.hypot(*(start - c))
    end = c + u * (radius + 0.4)
    for f, rad in zip((0.0, 0.5, 1.0), (0.16, 0.26, 0.38)):
        ax.add_patch(Circle(start + f * (end - start), rad, fc=fc, ec=AGENT, lw=0.8, zorder=15))


def memory_bubble(ax, tiles):
    """Agent A's memory as a small map in a thought cloud: the walked trail (white) to the read past position (a), the
    cells its views took in along the trail (in their map colours; the rest, never seen, is fog; the white square is
    what it sees now), and the past the edit
    writes in, turned 90 degrees to the south (orange, b), which lies in the fog."""
    cx, cy, rad = THOUGHT_A
    cloud(ax, (cx, cy), rad, (A_HERE[1] + 1.7, A_HERE[0] - 1.4), "white")   # from just outside the view square
    disc = Circle((cx, cy), rad * 0.8, fc=FOG, ec="none", zorder=16)    # never seen: fog
    ax.add_patch(disc)
    k = 0.3                                                     # tiles of the small map per tile of the map
    hx, hy = cx + 0.55, cy - 0.55                               # the agent, slightly off centre
    px, py = hx - 8 * k, hy                                     # 8 steps west: the past read out
    wx, wy = hx, hy + 8 * k                                     # 8 steps south: the past written in
    seen = {(r + dr, c + dc) for r, c in A_TRAIL for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
    for r, c in sorted(seen):                                   # what the views took in, in place
        x, y = hx + (c - A_HERE[1]) * k, hy + (r - A_HERE[0]) * k
        cell = Rectangle((x - k * 0.51, y - k * 0.51), k * 1.02, k * 1.02, fc=TILE_COLOURS[tiles[r, c]], ec="none",
                         zorder=16.5)
        ax.add_patch(cell)
        cell.set_clip_path(disc)
        if tiles[r, c] == 4:                                    # the map's three berries, scaled
            for dr, dc in ((-0.18, -0.15), (0.12, 0.18), (0.2, -0.2)):
                ax.add_patch(Circle((x + dc * k, y + dr * k), 0.11 * k, fc=BERRY, ec="none", zorder=16.6))
    ax.plot([px, hx], [py, hy], color="white", lw=1.1, ls=(0, (2.2, 1.3)), zorder=17)
    ax.add_patch(Circle((px, py), 0.3, fill=False, ec="white", lw=0.9, ls=(0, (1.5, 1)), zorder=17))
    ax.plot([hx, wx], [hy, wy], color=ACT, lw=1.0, ls=(0, (1, 1.2)), zorder=17)
    ax.add_patch(Circle((wx, wy), 0.3, fill=False, ec=ACT, lw=1.0, zorder=17))
    turn(ax, (hx, hy), TURN * 8 * k, zorder=17)
    ax.add_patch(Rectangle((hx - 1.5 * k, hy - 1.5 * k), 3 * k, 3 * k, fill=False, ec="white", lw=0.8,
                           zorder=17.5))                        # what A sees now; the rest of the strip is memory
    glyph(ax, (hx, hy), 0.32, zorder=18)
    gap = 0.3 + 0.2 + 0.45                                     # ring, air, badge radius (tiles)
    badge(ax, px, py - gap, "a")                                # above its ring, centred on it                  # beside what each letter marks
    badge(ax, wx - gap, wy, "b")                                # left of its ring, centred on it


def icon(ax, kind, x, y, s=0.26):
    """What each body bar is: a cross (health), a berry (food), a drop (water)."""
    if kind == "health":
        for w, h in ((s * 1.6, s * 0.55), (s * 0.55, s * 1.6)):
            ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=BODY[0][2], ec="none", zorder=17))
    elif kind == "food":
        ax.add_patch(Circle((x, y + 0.04), s * 0.7, fc=BERRY, ec="none", zorder=17))
        ax.add_patch(Wedge((x + 0.05, y - s * 0.6), s * 0.55, 200, 290, fc=TILE_COLOURS[4], ec="none", zorder=17))
    else:   # a drop, its tip up (y points down on the map)
        ax.add_patch(Circle((x, y + s * 0.3), s * 0.62, fc=TILE_COLOURS[1], ec="none", zorder=17))
        ax.add_patch(Polygon([(x - s * 0.58, y + s * 0.12), (x + s * 0.58, y + s * 0.12), (x, y - s * 1.0)],
                             closed=True, fc=TILE_COLOURS[1], ec="none", zorder=17))


def observation_card(ax, tiles):
    """What agent B observes, as a card linked to its view square: the 3x3 view around it and its body readouts as
    status bars (health, food, water, marked by a cross, a berry and a drop). The patch changes only the water readout:
    shown low (blue) in front of the true level (grey) (c)."""
    x0, y0, w, h = CARD
    r, c = B_HERE
    for sx, sy in ((c - 1.5, r - 1.5), (c - 1.5, r + 1.5)):     # callout from the view square, under the paths
        ax.plot([sx, x0 + w], [sy, y0 + (0.12 if sy < r else h - 0.12)], color=st.MUTED, lw=0.5, zorder=5)
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.35", fc="white", ec=AGENT,
                                lw=1.1, zorder=15))
    cell, vx, vy = 1.0, x0 + 0.5, y0 + (h - 3 * 1.0) / 2   # the view, top-left cell first
    for dr in range(3):
        for dc in range(3):
            t = tiles[r - 1 + dr, c - 1 + dc]
            ax.add_patch(Rectangle((vx + dc * cell, vy + dr * cell), cell, cell, fc=TILE_COLOURS[t], ec="none",
                                   zorder=16))
            if t == 4:
                for ddr, ddc in ((-0.15, -0.12), (0.1, 0.15), (0.17, -0.17)):
                    ax.add_patch(Circle((vx + (dc + 0.5 + ddc) * cell, vy + (dr + 0.5 + ddr) * cell), 0.07,
                                        fc=BERRY, ec="none", zorder=17))
    ax.add_patch(Rectangle((vx, vy), 3 * cell, 3 * cell, fill=False, ec="white", lw=0.9, zorder=17))
    glyph(ax, (vx + 1.5 * cell, vy + 1.5 * cell), 0.32, zorder=18, heading=B_HEADING)
    bl, bh = 2.1, 0.5                                          # status bars: length and height
    ix = vx + 3 * cell + 0.55
    bx = ix + 0.45
    for k, (name, level, colour) in enumerate(BODY):
        y = y0 + h * (k + 1) / 4
        icon(ax, name, ix, y, s=0.25)
        ax.add_patch(Rectangle((bx, y - bh / 2), bl, bh, fc="white", ec=AGENT, lw=0.6, zorder=16))
        if name == "water":
            ax.add_patch(Rectangle((bx, y - bh / 2), bl * 0.85, bh, fc=TRUE_LEVEL, ec="none", zorder=17))
            ax.add_patch(FancyArrowPatch((bx + bl * 0.85 - 0.05, y), (bx + bl * level + 0.08, y), arrowstyle="-|>",
                                         mutation_scale=6, lw=1.0, color=ACT, shrinkA=0, shrinkB=0, zorder=19))
            water = (bx + bl, y)
        ax.add_patch(Rectangle((bx, y - bh / 2), bl * level, bh, fc=colour, ec="none", zorder=18))
    badge(ax, water[0] + LETTER * 0.8, water[1], "c")       # beside the water readout


def key(fig, rect):
    """Below the map, unframed (Nature style): what the marks and tiles are, as a grid (columns: tiles, paths,
    positions, the agent's view and water). The letters are explained by the caption."""
    k = fig.add_axes(rect)
    k.set_axis_off()
    k.set_xlim(0, 1)
    k.set_ylim(0, 1)
    cols, rows = (0.02, 0.27, 0.52, 0.74), (0.77, 0.5, 0.23)
    sw = 0.018                          # swatch width; height to match at the key's aspect

    def grass(x, y, w=sw):              # white marks are shown on a grass swatch, as on the map
        k.add_patch(Rectangle((x + 0.0125 - w / 2, y - 0.11), w, 0.22, fc=TILE_COLOURS[2], ec="none"))

    def walked(x, y):
        grass(x, y, 0.03)
        k.plot([x, x + 0.025], [y, y], color="white", lw=1.3, ls=(0, (2.5, 1.5)))

    def line(colour):
        return lambda x, y: k.plot([x, x + 0.025], [y, y], color=colour, lw=1.3, ls=(0, (2.5, 1.5)))

    def read(x, y):
        grass(x, y)
        k.scatter([x + 0.0125], [y], s=22, marker="o", facecolor="none", edgecolor="white", lw=0.9, ls=(0, (1.5, 1)))

    def written(x, y):                  # a dotted path ending in a ring, as on the map
        k.plot([x, x + 0.018], [y, y], color=ACT, lw=1.1, ls=(0, (1, 1.3)))
        k.scatter([x + 0.024], [y], s=18, marker="o", facecolor="none", edgecolor=ACT, lw=1.0)

    def main_water(x, y):
        grass(x, y)
        k.add_patch(Rectangle((x + 0.0125 - 0.0055, y - 0.065), 0.011, 0.13, fc=TILE_COLOURS[1], ec="none"))
        k.scatter([x + 0.0125], [y], s=30, marker="o", facecolor="none", edgecolor="white", lw=0.8)

    def tile(colour):
        return lambda x, y: k.scatter([x + 0.0125], [y], s=40, marker="s", color=colour)

    def view(x, y):
        grass(x, y)
        k.scatter([x + 0.0125], [y], s=22, marker="s", facecolor="none", edgecolor="white", lw=0.8)

    def level(colour):                  # horizontal, as the readouts in the card
        return lambda x, y: k.add_patch(Rectangle((x, y - 0.045), 0.025, 0.09, fc=colour, ec="none"))

    grid = [[(tile(TILE_COLOURS[2]), "grass"), (tile(TILE_COLOURS[1]), "water"), (tile(TILE_COLOURS[4]), "foliage (food)")],
            [(walked, "walked so far"), (line(NATURAL), "own course ahead"), (line(ACT), "course after the change")],
            [(read, "past read out"), (written, "past written in"), (main_water, "main water")],
            [(view, "what an agent sees"), (level(BODY[2][2]), "patched water level"),
             (level(TRUE_LEVEL), "true water level")]]
    for x, column in zip(cols, grid):
        for y, (mark, name) in zip(rows, column):
            mark(x, y)
            k.text(x + 0.036, y, name, va="center", fontsize=5.8, color=st.INK)

THOUGHT_A = (17.0, 7.0, 2.9)   # the thought cloud (A) and the enlarged agent (B): centre column, centre row, radius
CARD = (9.55, B_HERE[0] - 2.2, 7.8, 4.4)  # the observation card: left, top, width, height (tiles); centred on B's row
FOG = "#e6e4de"                # parts of the small map the agent has never seen
TURN = 0.3                     # radius of the turn arcs, as a share of the trail length
LETTER = 0.75                  # offset of a letter from what it marks (tiles)
ROWS, COLS = 27, 27         # the part of the map the agents use, from the top left
TOP = 4                     # first row shown (rows 0-3 hold no content); row and column numbers stay those of map_B.csv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    tiles = np.loadtxt(os.path.join(args.data, "map_B.csv"), delimiter=",", dtype=int)
    for cells in (A_ARRIVED, A_NATURAL, A_STEERED, B_OUT, B_NATURAL, B_PATCHED):
        bad = [c for c in cells if tiles[c] != 2]
        if bad:
            raise SystemExit(f"schematic path crosses non-grass cells {bad}")
    tiles = tiles[:ROWS, :COLS]
    side, key_h, gap, pad = 0.98 * st.DOUBLE, 0.68, 0.08, 0.04   # the map spans the page width; the key sits below
    height = side * (ROWS - TOP) / COLS
    fh = pad + key_h + gap + height + pad
    fig = plt.figure(figsize=(st.DOUBLE, fh))
    ax = fig.add_axes([0.01, (pad + key_h + gap) / fh, 0.98, height / fh])
    map_panel(ax, tiles, side * 72 / COLS)
    extent = (-0.5, tiles.shape[1] - 0.5, tiles.shape[0] - 0.5, -0.5)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], TOP - 0.5)
    memory_bubble(ax, tiles)
    observation_card(ax, tiles)
    key(fig, [0.01, pad / fh, 0.98, key_h / fh])
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
