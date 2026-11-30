"""Supplementary figure: the network, as the Methods describe it (the NMMO baseline without its inventory, market and task
encoders; agent_zoo/basic/baseline_policy.py with crop 3 and 64 units).

    figS_network.py --out <pdf>

Schematic, no data. Inputs (the observation's parts as in the observation table) -> tile encoder (embedding 32, two
3x3 convolutions with 32 and 8 kernels, linear 64) and entity encoder (own row, found by the agent ID, linear 64; every
row linear 64, averaged) -> concatenation (3 x 64) and projection (linear 64) -> LSTM (64 units, h and c carried to the
next step) -> linear heads on h: value, movement (5), attack style (3), attack target (linear 64, scored against each
row's embedding, no target 0) -> action mask, softmax, sample. The entity encoder (two separate linear layers, own
row and each row, as PlayerEncoder) and the action decoder (ActionDecoder) are framed and named, as the old draft's
figure grouped them; inputs are rounded, outputs plain (Mathis, 29 Nov). Drawn in the boxes and ink of Fig. 5b (Mathis, 29 Nov 2026:
replaces the old draft's draw.io architecture figure, which predates the 3x3 crop and gave no sizes).
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import style as st
from fig5_methods import arrow, block, text

# Drawn in millimetres as Fig. 5b, but printed 1.25 times larger: the figure is narrower than the page, and at Fig. 5's
# sizes its text printed at under 6 pt in the supplement (Mathis, 29 Nov). The fonts grow with it, slightly more.
SCALE = 1.25
FS, FS_SMALL = 8.4, 7.6

W_MM, H_MM = 140.0, 125.0
LW = 0.6


def line(ax, xs, ys, colour=st.INK2):
    ax.plot(xs, ys, color=colour, lw=LW, solid_capstyle="butt", zorder=2)


def unit(ax, x, y, w, h, title, body=None, fc=None):
    """A block with a bold title and, below it, its layers in small type."""
    block(ax, x, y, w, h, fc=fc or "#f1f0ec")
    if body is None:
        text(ax, x + w / 2, y + h / 2, title, fs=FS, ha="center", weight="bold")
        return
    text(ax, x + w / 2, y + 3.0, title, fs=FS, ha="center", weight="bold")
    text(ax, x + w / 2, (y + 5.5 + y + h) / 2, body, fs=FS_SMALL, ha="center", linespacing=1.35)   # below the title


def frame(ax, x, y, w, h, title, tx=None):
    """A named part of the network (encoder, decoder): a light frame with its name, like the cards of Fig. 5; the name
    at tx when the left corner is crossed by an arrow."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=st.GRID,
                                lw=0.6, zorder=0))
    text(ax, x + 2.5 if tx is None else tx, y + 3.2, title, fs=FS, weight="bold")


def output(ax, cx, w, y, label):
    """What the network gives: a plain box, set apart from the rounded inputs."""
    block(ax, cx - w / 2, y, w, 6.0, label, fc="white", ec=st.INK2, fs=FS_SMALL, round_=0.2)


def source(ax, cx, w, label):
    block(ax, cx - w / 2, 1.0, w, 6.0, label, fc="white", ec=st.INK2, fs=FS_SMALL, round_=3.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    fig = plt.figure(figsize=(W_MM * SCALE * st.MM, H_MM * SCALE * st.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(H_MM, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    # the observation's parts (episode step: in the observation, not read by the network)
    TX, IDX, EX, MX = 20.0, 56.0, 88.0, 128.0
    source(ax, TX, 26.0, "tile view (3 × 3)")
    source(ax, IDX, 16.0, "agent ID")
    source(ax, EX, 26.0, "entity rows (10 × 15)")
    source(ax, MX, 20.0, "action masks")

    # tile encoder, and the entity encoder: two separate linear layers (own row with its own weights) and the mean
    EY = 11.5
    RY = EY + 6.0
    frame(ax, TX - 17.0, EY, 34.0, 25.5, "tile encoder", tx=TX + 2.0)
    block(ax, TX - 14.0, RY, 28.0, 18.0, "embedding, 32\nconv 3 × 3, 32 kernels\nconv 3 × 3, 8 kernels\nlinear, 64",
          fs=FS_SMALL)
    frame(ax, IDX - 15.0, EY, EX - IDX + 30.0, 25.5, "entity encoder", tx=IDX + 8.5)
    unit(ax, IDX - 12.0, RY, 24.0, 10.5, "own row", "linear, 64")
    unit(ax, EX - 12.0, RY, 24.0, 10.5, "each row", "linear, 64")
    block(ax, EX - 12.0, RY + 13.0, 24.0, 5.0, "mean over rows", fs=FS_SMALL)
    arrow(ax, (TX, 7.0), (TX, RY))
    arrow(ax, (IDX, 7.0), (IDX, RY))
    arrow(ax, (EX, 7.0), (EX, RY))
    line(ax, [EX, EX, IDX + 6.0], [9.5, 9.5, 9.5])                        # the entity rows also reach the own row
    arrow(ax, (IDX + 6.0, 9.5), (IDX + 6.0, RY))
    text(ax, IDX - 1.0, 10.2, "finds own row", fs=FS_SMALL, ha="right", colour=st.MUTED)   # by its ID
    arrow(ax, (EX, RY + 10.5), (EX, RY + 13.0))

    # concatenation and projection
    CY = 42.0
    unit(ax, IDX - 21.0, CY, 42.0, 10.0, "projection", "concatenate 3 × 64, linear 64")
    line(ax, [TX, TX], [EY + 25.5, CY + 5.0])
    arrow(ax, (TX, CY + 5.0), (IDX - 21.0, CY + 5.0))
    arrow(ax, (IDX, RY + 10.5), (IDX, CY))
    line(ax, [EX, EX], [RY + 18.0, CY + 5.0])
    arrow(ax, (EX, CY + 5.0), (IDX + 21.0, CY + 5.0))

    # the LSTM, its state carried to the next step
    LY = 59.0
    block(ax, IDX - 15.0, LY, 30.0, 8.0, fc="white", ec=st.INK2, lw=0.7)
    text(ax, IDX, LY + 4.0, "LSTM, 64 units", fs=FS, ha="center", weight="bold")
    arrow(ax, (IDX, CY + 10.0), (IDX, LY))
    dash = (0, (2, 1.5))                                                   # the state carried over, dashed
    ax.plot([IDX + 15.0, IDX + 21.0, IDX + 21.0, IDX + 8.0], [LY + 4.0, LY + 4.0, LY - 2.5, LY - 2.5], color=st.INK2,
            lw=LW, ls=dash, zorder=2)
    arrow(ax, (IDX + 8.0, LY - 2.5), (IDX + 8.0, LY))
    text(ax, IDX + 22.5, LY + 0.75, "h, c to the next step", fs=FS_SMALL, colour=st.MUTED)

    # h to the value head and to the action decoder (a linear layer per action; the target scored against the rows)
    VX, MOX, SX, AX = 14.0, 40.0, 66.0, 96.0
    BUS, FY = 72.0, 75.0
    line(ax, [IDX, IDX], [LY + 8.0, BUS])
    line(ax, [VX, AX], [BUS, BUS])
    text(ax, IDX + 1.0, LY + 10.5, "h", fs=FS)
    frame(ax, MOX - 13.0, FY, AX + 17.0 - (MOX - 13.0), 28.5, "action decoder", tx=SX + 3.5)
    HY = FY + 6.0
    for x in (MOX, SX, AX):
        arrow(ax, (x, BUS), (x, HY))
    arrow(ax, (VX, BUS), (VX, HY))
    unit(ax, VX - 10.0, HY, 20.0, 10.0, "value head", "linear, 1")
    unit(ax, MOX - 11.0, HY, 22.0, 10.0, "movement", "linear, 5")
    unit(ax, SX - 11.0, HY, 22.0, 10.0, "attack style", "linear, 3")
    unit(ax, AX - 12.0, HY, 24.0, 10.0, "attack target", "linear, 64")
    DY = HY + 13.0
    block(ax, AX - 15.0, DY, 30.0, 7.5, fc="white")
    text(ax, AX, DY + 3.75, "dot product with each\nrow's embedding; none: 0", fs=FS_SMALL, ha="center",
         linespacing=1.3)
    arrow(ax, (AX, HY + 10.0), (AX, DY))
    line(ax, [EX + 12.0, 117.0, 117.0], [RY + 5.25, RY + 5.25, DY + 3.75])
    arrow(ax, (117.0, DY + 3.75), (AX + 15.0, DY + 3.75))
    text(ax, 116.2, CY + 3.0, "row\nembeddings", fs=FS_SMALL, ha="right", colour=st.MUTED, linespacing=1.2)   # left of
    # its line, clear of the masks' line

    # mask, softmax and sample, then the actions and the value estimate
    BY = 107.0
    block(ax, MOX - 11.0, BY, AX + 15.0 - (MOX - 11.0), 6.0, "action mask, softmax, sample", fs=FS_SMALL)
    for x in (MOX, SX):
        arrow(ax, (x, HY + 10.0), (x, BY))
    arrow(ax, (AX, DY + 7.5), (AX, BY))
    line(ax, [MX, MX], [7.0, BY + 3.0])
    arrow(ax, (MX, BY + 3.0), (AX + 15.0, BY + 3.0))
    OY = 118.0
    for x, w, label in ((VX, 20.0, "value estimate"), (MOX, 22.0, "movement"), (SX, 22.0, "attack style"),
                        (AX, 24.0, "attack target")):
        output(ax, x, w, OY, label)
    arrow(ax, (VX, HY + 10.0), (VX, OY))
    for x in (MOX, SX, AX):
        arrow(ax, (x, BY + 6.0), (x, OY))
    st.save(fig, args.out)


if __name__ == "__main__":
    main()
