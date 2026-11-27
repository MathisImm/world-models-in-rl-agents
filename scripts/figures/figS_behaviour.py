"""Supplementary figure for the returns: trained agents against the memoryless control (9 October; slimmed 26 November
to the three measures the main text states).

    figS_behaviour.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

  (a) the share of trips returning to the main water;
  (b) the efficiency of the way back (Manhattan distance at the apex over return steps);
  (c) the median life.

From d_returns.csv (excursion summaries and survival of the five B seeds and the five memoryless seeds at update
2,000). Trained in blue, memoryless in grey; seeds as open dots, means as bars.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

BLUE = st.MAP_COLOURS["B"]
GROUPS = (("B", -0.17, BLUE), ("memoryless", 0.17, st.CONTROL))
PANELS = [("share_returned", "trips returned to the\nmain water (%)", 100, (0, 60)),
          ("efficiency", "efficiency of the way back", 1, (0, 1)),
          ("median_life", "median life (steps)", 1, (0, 120))]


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
    fig = plt.figure(figsize=(st.DOUBLE, 50 * st.MM))
    gs = fig.add_gridspec(1, 3, wspace=0.6, left=0.08, right=0.98, top=0.9, bottom=0.12)
    for k, (metric, label, scale, ylim) in enumerate(PANELS):
        ax = fig.add_subplot(gs[k])
        paired(ax, [[[v * scale for v in get(g, metric)] for g, _, _ in GROUPS]], ["trained   memoryless"])
        ax.set_xticks([GROUPS[0][1], GROUPS[1][1]])
        ax.set_xticklabels(["trained", "memoryless"])
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(*ylim)
        ax.set_ylabel(label)
        st.panel_label(ax, "abc"[k])
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
