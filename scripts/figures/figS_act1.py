"""Supplementary figures for Act 1: the bound on memory, and memory and behaviour over training (9 October; rebuilt
13 October; cut to four panels and split in two 26 November, the bound in the section on the bound, the training
panels in the section on training length).

    figS_act1.py --data <figdata/act1 from figdata_act1.py> --out-bound <pdf> --out-training <pdf>

Drawn from the same figure data as Fig. 2 (figdata_act1.py); maps by hue as in Fig. 2d-e.

The bound (--out-bound), structured 64 at 2,000, five seeds, by age: the offsets 8, 16 and 32 steps back, each beyond
buffers of the last 8, 16 and 32 views (Fig. 2c draws 8 and 32 steps back beyond their own number of views); bars the
seed range; grey the memoryless control beyond the last 32 views.
Over training (--out-training), seeds 1-3, mean +- s.d.:
  (a) 16 steps back at age 32 beyond 16 views, within the bin of true distance common to every checkpoint and network,
      on the four maps (Fig. 2d draws 8 steps back at 16);
  (b) the share of trips that return to the main water, on the four maps;
  (c) the median life on the four maps;
  (d) the share of predictions within 45 degrees of the true direction, 16 steps back at age 32 on straight paths with
      an 8-12-tile true offset, the state with the last 8 views against its shuffled control (seed 1; e_direction).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style as st

LAGS = [("past_offset_8", "8 steps back"), ("past_offset_16", "16 steps back"), ("past_offset_32", "32 steps back")]
RAMP = {"buffer8": st.BLUE_RAMP[1], "buffer16": st.BLUE_RAMP[2], "buffer32": st.BLUE_RAMP[4]}
MAPS = ("B", "s45", "u64", "u45")
LAST = 2000   # 3,000 and 5,000 exist for seed 1 only (the longer-training check)
LEG = dict(frameon=False, fontsize=5.2, handlelength=1.6, labelspacing=0.2, borderaxespad=0.3)


def age_axis(ax, ages=(8, 16, 32, 64)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ages))
    ax.set_xticklabels([str(a) for a in ages])
    ax.set_xlim(ages[0] / 1.3, ages[-1] * 1.3)
    ax.minorticks_off()
    ax.set_xlabel("age (steps)")


def training_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([25, 100, 400, 2000])
    ax.set_xticklabels(["25", "100", "400", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(20, LAST * 1.15)
    ax.set_xlabel("training update")


def band(ax, g, colour, ls="-"):
    """Mean +- s.d. over seeds of a series indexed by checkpoint (g: groupby on ckp of one value column)."""
    m, sd = g.mean(), g.std(ddof=1)
    ax.fill_between(m.index, (m - sd).values, (m + sd).values, color=colour, alpha=0.15, lw=0)
    ax.plot(m.index, m.values, color=colour, lw=1.0, ls=ls, marker="o", ms=2.0, mew=0)


def map_key(ax, maps, loc):
    ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, label=st.MAP_SHORT[m])
                       for m in maps], loc=loc, **LEG)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-bound", required=True)
    ap.add_argument("--out-training", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    c, eg, er, es, ed = (read(x) for x in ("c_bound.csv", "e_gain.csv", "e_returns.csv", "e_survival.csv",
                                           "e_direction.csv"))
    # the bound, structured 64 at 2,000, by age
    fig = plt.figure(figsize=(st.DOUBLE, 52 * st.MM))
    r1 = fig.add_gridspec(1, 3, wspace=0.45, left=0.075, right=0.9, top=0.88, bottom=0.2)
    for k, (t, name) in enumerate(LAGS):
        ax = fig.add_subplot(r1[k])
        for base, col in RAMP.items():
            sub = c[(c["map"] == "B") & (c.target == t) & (c.baseline == base)]
            ages = sorted(sub.age.unique())
            mean = [sub[sub.age == a].gain.mean() for a in ages]
            lo = [sub[sub.age == a].gain.min() for a in ages]
            hi = [sub[sub.age == a].gain.max() for a in ages]
            ax.errorbar(ages, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)], color=col, lw=1.0,
                        marker="o", ms=2.5, capsize=0, elinewidth=0.6, label=f"{base[6:]} views")
        # the memoryless control beyond the last 32 views, the buffer the text reads (26 Nov)
        ctl = c[(c["map"] == "memoryless") & (c.target == t) & (c.baseline == "buffer32") & c.age.isin([16, 32, 64])]
        if ctl.empty:
            raise SystemExit(f"no memoryless {t} beyond 32 views")
        ca = sorted(ctl.age.unique())
        ax.plot(ca, [ctl[ctl.age == a].gain.mean() for a in ca], color=st.CONTROL, lw=1.0, marker="o", ms=2.5,
                label="memoryless,\n32 views")
        age_axis(ax, (16, 32, 64))
        ax.set_ylim(-0.02, 0.5)
        ax.set_title(name, color=st.INK)
        if k == 0:
            ax.set_ylabel("gain beyond the buffer")
        if k == 2:
            hs, ls_ = ax.get_legend_handles_labels()
            order = sorted(range(len(ls_)), key=lambda i: ls_[i].startswith("memoryless"))   # the control last
            ax.legend([hs[i] for i in order], [ls_[i] for i in order],
                      frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=0.9,
                      borderaxespad=0.0, fontsize=5.2, labelspacing=0.15, title="beyond", title_fontsize=5.2)

    st.save(fig, args.out_bound)
    print(f"wrote {args.out_bound}")

    # over training, seeds 1-3
    fig = plt.figure(figsize=(st.DOUBLE, 55 * st.MM))
    r2 = fig.add_gridspec(1, 4, wspace=0.55, left=0.065, right=0.98, top=0.88, bottom=0.2)
    ax = fig.add_subplot(r2[0])
    sub = eg[(eg.target == "past_offset_16") & (eg.age == 32) & (eg.ckp > 0) & (eg.ckp <= LAST)]
    for m in MAPS:
        band(ax, sub[sub["map"] == m].dropna(subset=["gain"]).groupby("ckp").gain, st.MAP_COLOURS[m])
    ax.axhline(0, color=st.AXIS, lw=0.6)
    training_axis(ax)
    ax.set_ylabel("gain beyond 16 views")
    ax.set_title(f"16 steps back at 32 ({sub.bins.iloc[0]} tiles)", color=st.INK, fontsize=5.8)
    map_key(ax, MAPS, "upper right")
    st.panel_label(ax, "a")

    ax = fig.add_subplot(r2[1])
    sub = er[(er.ckp > 0) & (er.ckp <= LAST)]
    for m in MAPS:
        g = sub[sub["map"] == m]
        band(ax, (g.value * 100).groupby(g.ckp), st.MAP_COLOURS[m])
    training_axis(ax)
    ax.set_ylabel("trips returned to the\nmain water (%)")
    st.panel_label(ax, "b")

    ax = fig.add_subplot(r2[2])
    sub = es[(es.ckp > 0) & (es.ckp <= LAST)]
    for m in MAPS:
        band(ax, sub[sub["map"] == m].groupby("ckp")["median"], st.MAP_COLOURS[m])
    training_axis(ax)
    ax.set_ylabel("median life (steps)")
    st.panel_label(ax, "c")   # maps keyed once, in a

    ax = fig.add_subplot(r2[3])
    for inp, ls, name in (("c+obs_hist8", "-", "memory + 8 views"), ("c_shuffled+obs_hist8", "--", "shuffled + 8 views")):
        g = ed[ed.input == inp].sort_values("ckp")
        ax.plot(g.ckp, g.within45, color=st.MAP_COLOURS["B"], lw=1.0, ls=ls, marker="o", ms=2.0, mew=0, label=name)
    training_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("predictions within 45\u00b0")
    ax.set_title("16 steps back at 32 (8-12 tiles, straight)", color=st.INK, fontsize=5.8)
    ax.legend(loc="lower left", **LEG)
    st.panel_label(ax, "d")
    st.save(fig, args.out_training)
    print(f"wrote {args.out_training}")


if __name__ == "__main__":
    main()
