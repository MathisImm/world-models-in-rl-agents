"""Supplementary figure for the opening of the Results: what the agents do - trips from the main water, trained against
the memoryless control (9 October; moved out of Fig. 2 when the returns became the Results' opening, not an Act 1 claim).

    figS_behaviour.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

  (a) returns: share of trips returning to the main water, efficiency of the way back (shortest path over path taken)
      and share retracing the way out;
  (b) survival on a trip: share of trips ending in death, and trips per life.

From d_returns.csv (excursion summaries of the five B seeds and the five memoryless seeds at update 2,000). Trained in
blue, memoryless in grey; seeds as open dots, means as bars. A draft for the supplement.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

BLUE = st.MAP_COLOURS["B"]
GROUPS = (("B", -0.17, BLUE), ("memoryless", 0.17, st.CONTROL))
RETURNS = [("share_returned", "returned"), ("efficiency", "efficiency"), ("retrace_share", "retraced")]


def paired(ax, values, labels):
    """Two groups side by side per measure: seed dots and a mean bar."""
    for i, per_group in enumerate(values):
        for (g, dx, col), v in zip(GROUPS, per_group):
            v = np.asarray(v, float)
            if not len(v):
                raise SystemExit(f"no values for {g} on '{labels[i]}'")
            ax.scatter(np.full(len(v), i + dx) + np.linspace(-0.05, 0.05, len(v)), v, s=6, facecolor="none",
                       edgecolor=col, lw=0.6, zorder=3)
            ax.plot([i + dx - 0.12, i + dx + 0.12], [v.mean()] * 2, color=col, lw=1.4, zorder=4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, len(labels) - 0.45)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    d = pd.read_csv(os.path.join(args.data, "d_returns.csv"))
    get = lambda g, m, col="value": d[(d["map"] == g) & (d.metric == m)][col].tolist()
    fig = plt.figure(figsize=(st.DOUBLE, 55 * st.MM))
    gs = fig.add_gridspec(1, 3, wspace=0.45, width_ratios=[1.6, 0.75, 0.75], left=0.075, right=0.94, top=0.88,
                          bottom=0.15)
    ax = fig.add_subplot(gs[0])
    paired(ax, [[get(g, m) for g, _, _ in GROUPS] for m, _ in RETURNS], [n for _, n in RETURNS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction")
    ax.set_title("returns", color=st.INK)
    ax.text(-0.45, 0.93, "trained", color=BLUE, fontsize=5.5)
    ax.text(-0.45, 0.85, "memoryless", color=st.INK2, fontsize=5.5)
    st.panel_label(ax, "a")
    ax = fig.add_subplot(gs[1])
    paired(ax, [[get(g, "share_ended") for g, _, _ in GROUPS]], ["ended in death"])
    ax.set_ylim(0, 0.35)
    ax.set_ylabel("share of trips")
    ax.set_title("survival on a trip", color=st.INK)
    st.panel_label(ax, "b")
    ax = fig.add_subplot(gs[2])
    paired(ax, [[get(g, "share_returned", "per_life") for g, _, _ in GROUPS]], ["trips per life"])
    ax.set_ylim(0, None)
    ax.set_ylabel("trips")
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
