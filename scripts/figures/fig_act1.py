"""Fig. 2 (Act 1): what the state holds - a bounded memory beyond the view, whose reach changes with training and
between maps.

    fig_act1.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

Probes only (9 October, results tiers): three questions on one scale in the top row, training and maps below.
The gain is defined in the caption (the share of the baseline probe's error that the state removes); the probe and the
architecture are shown in Fig. 1 and the Methods figure. The returns, trained against memoryless, open the Results and
are drawn by figS_behaviour.py.

  (a) where it is: gain of c over the current view by age, position and spawn offset (the spawn cell is in
      figS_act1.py);
  (b) where it has been: the offsets 8 and 32 steps back, beyond the current view (solid) and beyond the last 32 views
      (dashed);
  (c) what it has seen: the main water and the nearest foliage out of view, beyond the current view (beyond the
      buffers in figS_act1.py);
  in a-c every line of B has the memoryless control fitted against the same baseline (grey, same marker and line
  style), and the keys sit below the panels;
  (d) over training: the gain beyond 8 views within the best-sampled distance bin common to every checkpoint and
      network (balanced refit, refit_summary.bin_mean_gain), for 8 steps back at age 16 (solid) and 16 steps back at
      age 32 (dashed), B and unstructured 64 (hue), mean +- s.d. over three seeds; below, the share of trips returning
      to the main water and the median life (survival.py) on the same checkpoints;
  (e) between maps at matched distance: within-bin gain at age 64 (8-step path at 2-8 tiles; spawn offset) on B,
      structured 45 and unstructured 64 and 45, next to each map's share of trips returning to the main water.

Seeds as open dots, means as lines or bars.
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
ENV = [("8-step path (2-8 tiles)", "8 steps back\nat age 64"), ("spawn offset", "spawn offset\nat age 64"),
       ("returned", "returned\n(share of trips)")]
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
    b, c, v, eg, er, es, f = (read(x) for x in ("b_age.csv", "c_bound.csv", "c_view.csv", "e_gain.csv", "e_returns.csv",
                                                "e_survival.csv", "f_env.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 126 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.66, height_ratios=[1, 1.05], left=0.075, right=0.985, top=0.94,
                             bottom=0.09)

    # row 1: three questions - where it is, where it has been, what it has seen (titles are in the caption). One gain
    # scale for the row; each line of B is paired with the memoryless control fitted against the same baseline (grey,
    # same line style), so no line invites a comparison the data do not make. Keys sit below each panel.
    r1 = outer[0].subgridspec(1, 3, wspace=0.12)
    leg = dict(frameon=False, fontsize=5.3, handlelength=2.6, labelspacing=0.25, columnspacing=1.0, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.25), borderaxespad=0)
    AGES = (8, 16, 32, 64, 128, 256)
    from matplotlib.lines import Line2D
    VIEW = Line2D([], [], color=st.INK2, lw=1.1, ls="-", label="beyond the view")
    BUF32 = Line2D([], [], color=st.INK2, lw=1.1, ls="--", label="beyond the last 32 views")
    CTRL = Line2D([], [], color=st.CONTROL, lw=0.8, label="memoryless control")
    GAP = Line2D([], [], alpha=0, label=" ")

    def pair(ax_, d, t, col, mk, dg, ls):
        """B and its matched memoryless control for one target against one baseline."""
        control(ax_, d[(d["map"] == "memoryless") & (d.target == t)], mk, dg, ls)
        seeds(ax_, d[(d["map"] == "B") & (d.target == t)], col, ls, None, mk, dg)

    def panel(ax_, targets, view, buf32, ages):
        """targets: (target, name, colour, marker, dodge); view, buf32: the gains beyond the view and beyond the last
        32 views (None: that baseline is not drawn in this panel)."""
        handles = []
        for t, name, col, mk, dg in targets:
            pair(ax_, view, t, col, mk, dg, "-")
            if buf32 is not None:
                pair(ax_, buf32, t, col, mk, dg, "--")
            handles.append(Line2D([], [], color=col, lw=1.1, marker=mk, ms=2.4, label=name))
        styles = [VIEW] + ([BUF32] if buf32 is not None else []) + [CTRL]
        handles += [GAP] * (len(styles) - len(handles))
        ax_.legend(handles=handles + styles, **leg)
        age_axis(ax_, ages)
        ax_.set_ylim(-0.03, 0.66)
        ax_.set_yticks([0, 0.2, 0.4, 0.6])

    ax_a = fig.add_subplot(r1[0])
    panel(ax_a, (("position", "position", st.BLUE_RAMP[4], "o", 0.93),
                 ("spawn_offset", "spawn offset", st.BLUE_RAMP[2], "s", 1.07)), b, None, AGES)
    ax_a.set_ylabel("gain")
    st.panel_label(ax_a, "a")
    ax_b = fig.add_subplot(r1[1], sharey=ax_a)
    panel(ax_b, (("past_offset_8", "8 steps back", st.BLUE_RAMP[2], "o", 0.93),
                 ("past_offset_32", "32 steps back", st.BLUE_RAMP[4], "s", 1.07)),
          v, c[c.baseline == "buffer32"], AGES[1:])
    ax_b.tick_params(labelleft=False)
    st.panel_label(ax_b, "b")
    ax_c = fig.add_subplot(r1[2], sharey=ax_a)
    panel(ax_c, (("home_water", "main water", st.BLUE_RAMP[4], "o", 0.93),
                 ("nearest_foliage", "nearest foliage", st.BLUE_RAMP[2], "s", 1.07)), v, None, AGES[1:])
    ax_c.tick_params(labelleft=False)
    st.panel_label(ax_c, "c")

    # row 2: d over training (two lags, the return strip below), e between maps
    r2 = outer[1].subgridspec(1, 2, wspace=0.3, width_ratios=[1.45, 1.2])
    rd = r2[0].subgridspec(3, 1, hspace=0.15, height_ratios=[2.2, 0.85, 0.85])
    ax = fig.add_subplot(rd[0])
    strip_r = fig.add_subplot(rd[1], sharex=ax)
    strip_s = fig.add_subplot(rd[2], sharex=ax)
    lags = (("past_offset_8", "-", "8 steps back at age 16"), ("past_offset_16", "--", "16 steps back at age 32"))

    def mean_sd(ax_, g, col, ls="-"):
        """Mean +- s.d. over seeds; small dots mark the checkpoints measured (lines only connect them)."""
        m, sd = g.mean(), g.std(ddof=1)
        ax_.fill_between(m.index, (m - sd).values, (m + sd).values, color=col, alpha=0.15, lw=0)
        ax_.plot(m.index, m.values, color=col, lw=1.1, ls=ls, marker="o", ms=2.4, mew=0)

    bins = {}
    for t, ls, _ in lags:
        sub = eg[eg.target == t]
        b_ = sorted(set(sub.bins))
        if len(b_) != 1:
            raise SystemExit(f"e_gain.csv: {t} averaged over different bins {b_}")
        bins[t] = b_[0]
        for m in ("B", "u64"):
            mean_sd(ax, sub[(sub["map"] == m) & (sub.ckp > 0) & (sub.ckp <= LAST)].dropna(subset=["gain"]).groupby("ckp").gain,
                    st.MAP_COLOURS[m], ls)
    for m in ("B", "u64"):
        mean_sd(strip_r, er[(er["map"] == m) & (er.ckp > 0) & (er.ckp <= LAST)].groupby("ckp").value, st.MAP_COLOURS[m])
        mean_sd(strip_s, es[(es["map"] == m) & (es.ckp > 0) & (es.ckp <= LAST)].groupby("ckp")["median"],
                st.MAP_COLOURS[m])
    from matplotlib.lines import Line2D
    nets = [Line2D([], [], color=st.MAP_COLOURS[m], lw=1.1, label=n) for m, n in (("B", "B"), ("u64", "unstructured 64"))]
    lag_h = [Line2D([], [], color=st.INK2, lw=1.1, ls=ls, label=f"{name} ({bins[t]} tiles)") for t, ls, name in lags]
    first_leg = ax.legend(handles=nets, loc="upper right", frameon=False, fontsize=5.5, handlelength=2.2)
    ax.add_artist(first_leg)
    ax.legend(handles=lag_h, loc="upper left", frameon=False, fontsize=5.5, handlelength=2.6)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("gain beyond 8 views")
    ax.tick_params(labelbottom=False)
    st.panel_label(ax, "d", x=-0.11)
    strip_r.set_ylim(0, 0.55)
    strip_r.set_yticks([0, 0.5])
    strip_r.set_ylabel("returned")
    strip_r.tick_params(labelbottom=False)
    strip_s.set_ylim(30, 115)
    strip_s.set_yticks([40, 100])
    strip_s.set_ylabel("median\nlife")
    strip_s.set_xlabel("training update")
    strip_s.set_xticks([25, 100, 400, 1000, 2000])
    strip_s.set_xticklabels(["25", "100", "400", "1,000", "2,000"])
    strip_s.set_xlim(20, LAST * 1.15)
    strip_s.minorticks_off()
    for a in (ax, strip_r, strip_s):
        a.yaxis.set_label_coords(-0.085, 0.5)

    # e: between maps at matched distance, with each map's return share
    re_ = r2[1].subgridspec(1, 3, wspace=0.35)
    first = None
    for k, (t, name) in enumerate(ENV):
        ax = fig.add_subplot(re_[k], sharey=first if k == 1 else None)
        first = ax if k == 0 else first
        for i, m in enumerate(MAPS):
            v = f[(f["map"] == m) & (f.target == t)].gain.to_numpy(float)
            if not len(v):
                raise SystemExit(f"f_env.csv has no '{t}' rows for {m}")
            ax.scatter(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)), v, s=5, facecolor="none",
                       edgecolor=st.MAP_COLOURS[m], lw=0.5, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=st.MAP_COLOURS[m], lw=1.3, zorder=4)
        ax.set_xticks(range(len(MAPS)))
        ax.set_xticklabels(MAPS, rotation=90, fontsize=5.3)
        ax.set_xlim(-0.6, len(MAPS) - 0.4)
        ax.set_ylim(0, 0.55)
        ax.set_title(name, color=st.INK, fontsize=5.8)
        if k == 0:
            ax.set_ylabel("gain at matched distance")
            st.panel_label(ax, "e", x=-0.7)
        if k == 1:
            ax.tick_params(labelleft=False)
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
