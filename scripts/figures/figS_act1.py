"""Supplementary figure for Act 1: the panels that left the compact Fig. 2 (9 October), kept ready for the supplement.

    figS_act1.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

Drawn from the same figure data as Fig. 2 (figdata_act1.py), with the code of the earlier Fig. 2:

  (a) the spawn cell by age (the anchor target), B against the memoryless control;
  (b) the path offsets 8, 16 and 32 steps back beyond buffers of the last 8, 16 and 32 views, by age (the bound of
      the longer lags: the 32-step offset at age 32 against 64);
  (c) over training, the within-bin gain in every bin of true distance for 8 steps back at age 16 and 16 steps back
      at age 32, B and unstructured 64 (mean over three seeds; bins under 100 test records at some checkpoint faded):
      every bin from 5 tiles up shows the shape of Fig. 2d, straight 8-step runs keep more of their peak, and the
      0-2-tile bins are an edge effect of a probe fitted across distances (negative gains).

The between-map comparison went back into Fig. 2 (panel e) on 9 October.

A draft: the panel set and the layout are settled when the supplement is written. Seeds as open dots, means as lines
or bars.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

LAGS = [("past_offset_8", "8 steps back"), ("past_offset_16", "16 steps back"), ("past_offset_32", "32 steps back")]
RAMP = {"buffer8": st.BLUE_RAMP[1], "buffer16": st.BLUE_RAMP[2], "buffer32": st.BLUE_RAMP[4]}


def by_age(ax, d, colour):
    ages = sorted(d.age.unique())
    vals = {a: d[d.age == a].gain.dropna().tolist() for a in ages}
    for a in ages:
        ax.scatter([a] * len(vals[a]), vals[a], s=5, facecolor="none", edgecolor=colour, lw=0.5, zorder=3)
    ax.plot(ages, [np.mean(vals[a]) for a in ages], color=colour, lw=1.0, marker="o", ms=2.5, zorder=4)


def age_axis(ax, ages=(8, 16, 32, 64)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ages))
    ax.set_xticklabels([str(a) for a in ages])
    ax.set_xlim(ages[0] / 1.3, ages[-1] * 1.3)
    ax.minorticks_off()
    ax.set_xlabel("age (steps)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, c, eb = (read(x) for x in ("b_age.csv", "c_bound.csv", "e_gain_bins.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 115 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.55, left=0.075, right=0.9, top=0.94, bottom=0.09)

    r1 = outer[0].subgridspec(1, 4, wspace=0.5)
    ax = fig.add_subplot(r1[0])
    by_age(ax, b[(b["map"] == "memoryless") & (b.target == "spawn_position")], st.CONTROL)
    by_age(ax, b[(b["map"] == "B") & (b.target == "spawn_position")], st.MAP_COLOURS["B"])
    age_axis(ax)
    ax.set_ylim(-0.02, 0.65)
    ax.set_title("spawn cell", color=st.INK)
    ax.set_ylabel("gain beyond the view")
    st.panel_label(ax, "a")
    for k, (t, name) in enumerate(LAGS):
        ax = fig.add_subplot(r1[k + 1])
        for base, col in RAMP.items():
            sub = c[(c.target == t) & (c.baseline == base)]
            ages = sorted(sub.age.unique())
            mean = [sub[sub.age == a].gain.mean() for a in ages]
            lo = [sub[sub.age == a].gain.min() for a in ages]
            hi = [sub[sub.age == a].gain.max() for a in ages]
            ax.errorbar(ages, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)], color=col, lw=1.0,
                        marker="o", ms=2.5, capsize=0, elinewidth=0.6, label=f"{base[6:]} views")
        age_axis(ax, (16, 32, 64))
        ax.set_ylim(-0.02, 0.5)
        ax.set_title(name, color=st.INK)
        if k == 0:
            ax.set_ylabel("gain beyond the buffer")
            st.panel_label(ax, "b")
        if k == 2:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=0.9,
                      borderaxespad=0.0, fontsize=5.2, labelspacing=0.15, title="beyond", title_fontsize=5.2)

    r2 = outer[1].subgridspec(1, 4, wspace=0.35)
    k = 0
    for t, lag in (("past_offset_8", "8 steps back at 16"), ("past_offset_16", "16 steps back at 32")):
        sub = eb[(eb.target == t) & (eb.ckp > 0) & (eb.ckp <= 2000)]
        bins = sorted(set(sub.bin), key=lambda v: float(v.split("-")[0]))
        ramp = st.BLUE_RAMP[-len(bins):] if len(bins) <= len(st.BLUE_RAMP) else st.BLUE_RAMP
        for m, name in (("B", st.MAP_NAMES["B"]), ("u64", st.MAP_NAMES["u64"])):
            ax = fig.add_subplot(r2[k])
            for col, bn in zip(ramp, bins):
                g = sub[(sub["map"] == m) & (sub.bin == bn)]
                mean = g.groupby("ckp").gain.mean()
                thin = (g.groupby("ckp").n.min() < 100).any()
                ax.plot(mean.index, mean.values, color=col, lw=1.0, alpha=0.35 if thin else 1.0,
                        label=f"{bn} tiles" + (" (<100)" if thin else ""))
            ax.axhline(0, color=st.AXIS, lw=0.6)
            ax.set_xscale("log")
            ax.set_xticks([25, 100, 400, 2000])
            ax.set_xticklabels(["25", "100", "400", "2,000"])
            ax.minorticks_off()
            ax.set_ylim(-0.6, 0.65)
            ax.set_xlabel("training update")
            ax.set_title(f"{name}: {lag}", color=st.INK, fontsize=5.8)
            ax.legend(frameon=False, fontsize=4.8, loc="lower left", handlelength=1.4, labelspacing=0.15)
            if k == 0:
                ax.set_ylabel("gain beyond 8 views\n(within the bin)")
                st.panel_label(ax, "c")
            k += 1
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
