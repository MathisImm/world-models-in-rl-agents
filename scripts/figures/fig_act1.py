"""Fig. 2 (Act 1): what the state holds - a bounded memory beyond the view, whose reach changes with training and
between maps.

    fig_act1.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

Probes only (9 October, results tiers): three questions on one scale in the top row, training and maps below.
The gain is defined in the caption (the share of the baseline probe's error that the state removes); the probe and the
architecture are shown in Fig. 1 and the Methods figure. The returns, trained against memoryless, open the Results and
are drawn by figS_behaviour.py.

  (a) where it is: gain of c beyond the current view by age, position and spawn offset (the spawn cell is in
      figS_act1.py);
  (b) what it has seen: the main water and the nearest foliage out of view, beyond the current view (one gain axis
      with a);
  (c) where it has been: the offsets 8 and 32 steps back, each beyond the record of the views since then (the last 8
      and the last 32 views), on its own axis (a gain beyond another baseline is a share of another error);
  in a-c every line of B has the memoryless control fitted against the same baseline (grey, same marker), and the
  keys sit in the empty top of each panel; the other baselines are in figS_act1.py;
  (d) over training: the gain beyond 8 views for 8 steps back at age 16, within the bin common to every checkpoint and
      network (balanced refit, refit_summary.bin_mean_gain, figdata_act1.common_bins), on B, structured 45 and
      unstructured 64 (hue), mean +- s.d. over three seeds (refit per map across its checkpoints, so its level at
      2,000 need not equal e's age-16 point, which is refitted across the 20 networks). 16 steps back and the
      share of trips returned over training are in the supplement (11 Oct);
  (e) between maps: the 8-step offset beyond 8 views at ages 16, 32 and 64, within the bin of d's 8-step line (the bins
      with 100 test records in every network, from 2 tiles up; balanced refit across the 20 networks at 2,000), on B,
      structured 45 and unstructured 64 and 45 (hue), mean +- s.d. over five seeds (each map's share of trips returned
      is stated in the text; f_env.csv keeps it).

Means +- s.d. over seeds.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

BLUE = st.MAP_COLOURS["B"]
LAST = 2000   # the training panel ends at update 2,000: 3,000 and 5,000 exist for seed 1 only (the longer-training check)
TARGETS = [("position", "position"), ("spawn_offset", "spawn offset")]
MAPS = ["B", "s45", "u64", "u45"]
NAMES = st.MAP_NAMES
PATH_GAIN = (-0.01, 0.55)   # y range of d (8 steps back, gain beyond path views)
BUFFERS = [("buffer8", "8 views", st.BLUE_RAMP[1]), ("buffer16", "16 views", st.BLUE_RAMP[2]),
           ("buffer32", "32 views", st.BLUE_RAMP[4])]


def age_axis(ax, ages=(8, 16, 32, 64)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ages))
    ax.set_xticklabels([str(a) for a in ages])
    ax.set_xlim(ages[0] / 1.3, ages[-1] * 1.3)
    ax.minorticks_off()
    ax.set_xlabel("age (steps)")


def seeds_line(ax, d, colour, value="gain"):
    ages = sorted(d.age.unique())
    for a in ages:
        v = d[d.age == a][value].dropna()
        ax.scatter([a] * len(v), v, s=5, facecolor="none", edgecolor=colour, lw=0.5, zorder=3)
    ax.plot(ages, [d[d.age == a][value].mean() for a in ages], color=colour, lw=1.1, marker="o", ms=2.5, zorder=4)


def band(ax, d, colour, value="gain", alpha=0.22):
    g = d.groupby("age")[value]
    ax.fill_between(g.min().index, g.min().values, g.max().values, color=colour, alpha=alpha, lw=0, zorder=1)
    ax.plot(g.mean().index, g.mean().values, color=colour, lw=0.7, zorder=2)


def control(ax, d, marker, dodge=1.0, ls="-"):
    """The memoryless control of one target against one baseline: grey, thin, the target's marker and the baseline's
    line style, mean +- s.d."""
    if d.empty:
        raise SystemExit("memoryless control missing for a drawn target")
    g = d.groupby("age").gain
    ax.errorbar([a * dodge for a in g.mean().index], g.mean().values, yerr=g.std(ddof=1).values, color=st.CONTROL,
                lw=0.8, ls=ls, marker=marker, ms=1.8, elinewidth=0.5, capsize=0.8, capthick=0.5, zorder=2)


def seeds(ax, d, colour, ls, label, marker="o", dodge=1.0):
    """The mean +- s.d. over seeds of one target (the line carries the legend entry; no seed dots since 9 Oct). Targets of one network differ
    by shade, line style and marker, never by hue: hue marks the network (panels d, e)."""
    ages = sorted(d.age.unique())
    mean = [d[d.age == a].gain.mean() for a in ages]
    sd = [d[d.age == a].gain.std(ddof=1) for a in ages]          # over seeds: the replicates are trained networks
    ax.errorbar([a * dodge for a in ages], mean, yerr=sd, color=colour, lw=1.1, ls=ls, marker=marker, ms=2.4,
                elinewidth=0.7, capsize=1.2, capthick=0.7, zorder=4, label=label)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, c, v, eg, f = (read(x) for x in ("b_age.csv", "c_bound.csv", "c_view.csv", "e_gain.csv", "f_env.csv"))   # survival over training: supplement (10 Oct)
    fig = plt.figure(figsize=(st.DOUBLE, 120 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.45, height_ratios=[1, 1.05], left=0.075, right=0.985, top=0.94,
                             bottom=0.09)

    # row 1: where it is and what it has seen, beyond the current view (a, b: one gain axis), then where it has been,
    # beyond a record of the last 32 views (c: its own axis - a gain beyond another baseline is a share of another error).
    # Each line of B has the memoryless control fitted against the same baseline (grey, same marker).
    r1 = outer[0].subgridspec(1, 4, wspace=0.12, width_ratios=[1, 1, 0.16, 1])   # a gap where c's own axis starts
    leg = dict(frameon=False, fontsize=5.3, handlelength=2.6, labelspacing=0.25, columnspacing=1.0, borderaxespad=0.3)
    AGES = (8, 16, 32, 64, 128, 256)
    from matplotlib.lines import Line2D
    CTRL = Line2D([], [], color=st.CONTROL, lw=0.8, label="memoryless control")

    def panel(ax_, targets, d, ages, **where):
        """targets: (target, name, colour, marker, dodge); d: the gains against this panel's baseline."""
        handles = []
        for t, name, col, mk, dg in targets:
            control(ax_, d[(d["map"] == "memoryless") & (d.target == t)], mk, dg)
            seeds(ax_, d[(d["map"] == "B") & (d.target == t)], col, "-", None, mk, dg)
            handles.append(Line2D([], [], color=col, lw=1.1, marker=mk, ms=2.4, label=name))
        ax_.legend(handles=handles + [CTRL], **leg, **where)   # in the empty top of each panel
        age_axis(ax_, ages)

    ax_a = fig.add_subplot(r1[0])
    panel(ax_a, (("position", "position", st.BLUE_RAMP[4], "o", 0.93),
                 ("spawn_offset", "spawn offset", st.BLUE_RAMP[2], "s", 1.07)), b, AGES, loc="upper right")
    ax_a.set_ylim(-0.03, 0.66)
    ax_a.set_yticks([0, 0.2, 0.4, 0.6])
    ax_a.set_ylabel("gain beyond view")
    st.panel_label(ax_a, "a")
    ax_b = fig.add_subplot(r1[1], sharey=ax_a)
    panel(ax_b, (("home_water", "main water", st.BLUE_RAMP[4], "o", 0.93),
                 ("nearest_foliage", "nearest foliage", st.BLUE_RAMP[2], "s", 1.07)), v, AGES[1:], loc="upper left")
    ax_b.tick_params(labelleft=False)
    st.panel_label(ax_b, "b", x=-0.08)   # no tick labels: the letter sits at the axis
    ax_c = fig.add_subplot(r1[3])
    # each lag beyond the record of the views since then: 8 steps back beyond the last 8 views, 32 beyond 32 (11 Oct)
    matched = c[((c.target == "past_offset_8") & (c.baseline == "buffer8"))
                | ((c.target == "past_offset_32") & (c.baseline == "buffer32"))]
    panel(ax_c, (("past_offset_8", "8 steps back", st.BLUE_RAMP[2], "o", 0.93),
                 ("past_offset_32", "32 steps back", st.BLUE_RAMP[4], "s", 1.07)),
          matched, AGES[1:], loc="upper right")
    ax_c.set_ylim(-0.015, 0.46)
    ax_c.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax_c.set_ylabel("gain beyond path views")   # the views of the last k steps, k the lag
    st.panel_label(ax_c, "c")

    # row 2: d over training (8 steps back on three maps; 16 steps back and the returns in the supplement, 11 Oct), e
    # between maps
    r2 = outer[1].subgridspec(1, 2, wspace=0.3, width_ratios=[1.6, 1])
    ax = fig.add_subplot(r2[0])
    TRAIN_MAPS = ("B", "s45", "u64", "u45")
    LAG = ("past_offset_8", 16)   # the lag of c and e (11 Oct); 16 steps back over training is in the supplement

    def mean_sd(ax_, g, col, ls="-"):
        """Mean +- s.d. over seeds; small dots mark the checkpoints measured (lines only connect them)."""
        m, sd = g.mean(), g.std(ddof=1)
        ax_.fill_between(m.index, (m - sd).values, (m + sd).values, color=col, alpha=0.15, lw=0)
        ax_.plot(m.index, m.values, color=col, lw=1.1, ls=ls, marker="o", ms=2.4, mew=0)

    sub = eg[(eg.target == LAG[0]) & (eg.age == LAG[1])]
    b_ = sorted(set(sub.bins))
    if len(b_) != 1 or set(sub["map"]) != set(TRAIN_MAPS):
        raise SystemExit(f"e_gain.csv: {LAG[0]} averaged over bins {b_} on maps {sorted(set(sub['map']))}")
    for m in TRAIN_MAPS:
        mean_sd(ax, sub[(sub["map"] == m) & (sub.ckp > 0) & (sub.ckp <= LAST)].dropna(subset=["gain"]).groupby("ckp").gain,
                st.MAP_COLOURS[m])
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, label=NAMES[m])
                       for m in TRAIN_MAPS], loc="upper right", frameon=False, fontsize=5.3, handlelength=2.2,
              labelspacing=0.25)   # the lag is named on the y axis, its bin in the caption
    ax.set_xscale("log")
    ax.set_ylim(*PATH_GAIN)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("gain beyond path views")   # the offset (8 steps back) is named in the caption
    ax.set_xlabel("training update")
    ax.set_xticks([25, 100, 400, 1000, 2000])
    ax.set_xticklabels(["25", "100", "400", "1,000", "2,000"])
    ax.set_xlim(20, LAST * 1.15)
    ax.minorticks_off()
    st.panel_label(ax, "d", x=-0.11)

    # e: between maps - the 8-step offset beyond 8 views at ages 16, 32 and 64 (the bin rule and line style of d's 8-step
    # line), one line per map (hue, as in d), mean +- s.d. over five seeds (the share of trips returned per map is in
    # the text: d's strip already shows B against unstructured 64)
    ax = fig.add_subplot(r2[1])
    g8 = f[f.measure == "8 steps back"]
    eb = sorted(set(g8.bins))
    if len(eb) != 1:
        raise SystemExit(f"f_env.csv: the maps were averaged over different bins {eb}")
    for i, m in enumerate(MAPS):
        d_ = g8[g8["map"] == m].groupby("age").gain
        dg = 1 + 0.035 * (i - 1.5)
        ax.errorbar([a_ * dg for a_ in d_.mean().index], d_.mean().values, yerr=d_.std(ddof=1).values,
                    color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, elinewidth=0.7, capsize=1.2, capthick=0.7,
                    label=NAMES[m])
    age_axis(ax, (16, 32, 64))
    ax.set_ylim(-0.01, 0.3)   # its own range, d's tick spacing (11 Oct: a shared range compressed the split at 64)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_ylabel("gain beyond path views")
    ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, label=NAMES[m]) for m in MAPS],
              loc="upper right", frameon=False, fontsize=5.3, handlelength=2.2, labelspacing=0.25)
    st.panel_label(ax, "e", x=-0.22)
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
