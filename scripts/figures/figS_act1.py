"""Supplementary figure for Act 1: what left Fig. 2, in full (9 October; rebuilt 13 October as the supplement's Act 1
figure - every series cut from a main figure is shown here).

    figS_act1.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

Drawn from the same figure data as Fig. 2 (figdata_act1.py). Seeds as open dots and means as lines (top row), means
+- s.d. over seeds 1-3 (bands, middle row), maps by hue as in Fig. 2d-e.

Top, structured 64 at 2,000, five seeds, by age:
  (a) the spawn cell (the anchor target), against the memoryless control (grey);
  (b) the nearest water out of view, beyond the current view (Fig. 2b draws the main water and the nearest foliage);
  (c) the bound: the offsets 8, 16 and 32 steps back, each beyond buffers of the last 8, 16 and 32 views (Fig. 2c
      draws 8 and 32 steps back beyond their own number of views); bars the seed range.
Middle, over training (seeds 1-3):
  (d) 16 steps back at age 32 beyond 16 views, within the bin of true distance common to every checkpoint and network,
      on the four maps (Fig. 2d draws 8 steps back at 16);
  (e) the absolute errors behind a gain over training, where the baseline moves: c plus 8 views against the shuffled
      control, 16 steps back at age 32 within the 12-20-tile bin, structured 64 and unstructured 64;
  (f) the share of trips that return to the main water, on the four maps;
  (g) the median life on the four maps (17 Oct; structured 64 and unstructured 64 until then).
Bottom (h), over training within every bin of true distance, 8 steps back at age 16 and 16 steps back at age 32,
structured 64 and unstructured 64 (mean over three seeds; bins under 100 test records at some checkpoint faded): every
bin from 2 tiles up shows the rise and fall of Fig. 2d, and the 0-2-tile bins stay near zero.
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, c, cv, eg, eb, er, es, et = (read(x) for x in ("b_age.csv", "c_bound.csv", "c_view.csv", "e_gain.csv",
                                                       "e_gain_bins.csv", "e_returns.csv", "e_survival.csv",
                                                       "e_training.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 165 * st.MM))
    outer = fig.add_gridspec(3, 1, hspace=0.62, left=0.075, right=0.9, top=0.96, bottom=0.06)

    # top: structured 64 at 2,000, by age
    r1 = outer[0].subgridspec(1, 5, wspace=0.55)
    for slot, (target, frame, title, letter) in enumerate((("spawn_position", b, "spawn cell", "a"),
                                                           ("nearest_water", cv, "nearest water", "b"))):
        ax = fig.add_subplot(r1[slot])
        for m, col in (("memoryless", st.CONTROL), ("B", st.MAP_COLOURS["B"])):
            sub = frame[(frame["map"] == m) & (frame.target == target)]
            if sub.empty:
                raise SystemExit(f"no {target} rows for {m}")
            by_age(ax, sub, col)
        age_axis(ax)
        ax.set_ylim(-0.02, 0.65)
        ax.set_title(title, color=st.INK)
        if slot == 0:
            ax.set_ylabel("gain beyond the view")
        else:
            ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS["B"], lw=1.0, marker="o", ms=2.5, label="trained"),
                               Line2D([], [], color=st.CONTROL, lw=1.0, marker="o", ms=2.5, label="memoryless")],
                      loc="upper right", **LEG)
        st.panel_label(ax, letter)
    for k, (t, name) in enumerate(LAGS):
        ax = fig.add_subplot(r1[k + 2])
        for base, col in RAMP.items():
            sub = c[(c["map"] == "B") & (c.target == t) & (c.baseline == base)]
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
            st.panel_label(ax, "c")
        if k == 2:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=0.9,
                      borderaxespad=0.0, fontsize=5.2, labelspacing=0.15, title="beyond", title_fontsize=5.2)

    # middle: over training, seeds 1-3
    r2 = outer[1].subgridspec(1, 4, wspace=0.5)
    ax = fig.add_subplot(r2[0])
    sub = eg[(eg.target == "past_offset_16") & (eg.age == 32) & (eg.ckp > 0) & (eg.ckp <= LAST)]
    for m in MAPS:
        band(ax, sub[sub["map"] == m].dropna(subset=["gain"]).groupby("ckp").gain, st.MAP_COLOURS[m])
    ax.axhline(0, color=st.AXIS, lw=0.6)
    training_axis(ax)
    ax.set_ylabel("gain beyond 16 views")
    ax.set_title(f"16 steps back at 32 ({sub.bins.iloc[0]} tiles)", color=st.INK, fontsize=5.8)
    map_key(ax, MAPS, "upper right")
    st.panel_label(ax, "d")

    ax = fig.add_subplot(r2[1])
    sub = et[(et.ckp > 0) & (et.ckp <= LAST)]
    for m in ("B", "u64"):
        for inp, ls in (("c+obs_hist8", "-"), ("c_shuffled+obs_hist8", "--")):
            band(ax, sub[(sub["map"] == m) & (sub.input == inp)].groupby("ckp").error, st.MAP_COLOURS[m], ls)
    training_axis(ax)
    ax.set_ylabel("probe error (tiles)")
    ax.set_title("16 steps back at 32 (12-20 tiles)", color=st.INK, fontsize=5.8)
    ax.legend(handles=[Line2D([], [], color=st.INK2, lw=1.0, ls="-", label="memory + 8 views"),
                       Line2D([], [], color=st.INK2, lw=1.0, ls="--", label="shuffled + 8 views")],
              loc="upper left", **LEG)
    ax.set_ylim(2, 15.5)   # room for the key above the curves
    st.panel_label(ax, "e")

    ax = fig.add_subplot(r2[2])
    sub = er[(er.ckp > 0) & (er.ckp <= LAST)]
    for m in MAPS:
        g = sub[sub["map"] == m]
        band(ax, (g.value * 100).groupby(g.ckp), st.MAP_COLOURS[m])
    training_axis(ax)
    ax.set_ylabel("trips returned to the\nmain water (%)")
    st.panel_label(ax, "f")

    ax = fig.add_subplot(r2[3])
    sub = es[(es.ckp > 0) & (es.ckp <= LAST)]
    for m in MAPS:   # the four maps since 17 Oct (survival_2fc3e9c adds structured and unstructured 45)
        band(ax, sub[sub["map"] == m].groupby("ckp")["median"], st.MAP_COLOURS[m])
    training_axis(ax)
    ax.set_ylabel("median life (steps)")
    map_key(ax, MAPS, "upper left")
    st.panel_label(ax, "g")

    # bottom: within every bin of true distance, structured 64 and unstructured 64
    r3 = outer[2].subgridspec(1, 4, wspace=0.35)
    k = 0
    for t, lag in (("past_offset_8", "8 steps back at 16"), ("past_offset_16", "16 steps back at 32")):
        sub = eb[(eb.target == t) & (eb.ckp > 0) & (eb.ckp <= LAST)]
        bins = sorted(set(sub.bin), key=lambda v: float(v.split("-")[0]))
        ramp = st.BLUE_RAMP[-len(bins):] if len(bins) <= len(st.BLUE_RAMP) else st.BLUE_RAMP
        for m in ("B", "u64"):
            ax = fig.add_subplot(r3[k])
            for col, bn in zip(ramp, bins):
                g = sub[(sub["map"] == m) & (sub.bin == bn)]
                mean = g.groupby("ckp").gain.mean()
                thin = (g.groupby("ckp").n.min() < 100).any()
                ax.plot(mean.index, mean.values, color=col, lw=1.0, alpha=0.35 if thin else 1.0,
                        label=f"{bn} tiles" + (" (<100)" if thin else ""))
            ax.axhline(0, color=st.AXIS, lw=0.6)
            training_axis(ax)
            ax.set_ylim(-0.1, 1.0)
            ax.set_title(f"{st.MAP_NAMES[m]}: {lag}", color=st.INK, fontsize=5.8)
            ax.legend(frameon=False, fontsize=4.8, loc="upper right", ncol=2, handlelength=1.2, labelspacing=0.15,
                      columnspacing=0.6)
            if k == 0:
                ax.set_ylabel("gain beyond the path views\n(within the bin)")
                st.panel_label(ax, "h")
            k += 1
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
