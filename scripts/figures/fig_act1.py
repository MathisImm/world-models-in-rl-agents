"""Fig. 2 (Act 1): a bounded memory beyond the view that serves returns, and how its reach changes with training.

    fig_act1.py --data <figdata/act1 from figdata_act1.py> --out <pdf>

Compact layout (9 October, results tiers): the core results in the top row at full size, the training curve below.
The gain is defined in the caption (the share of the baseline probe's error that the state removes); the probe and the
architecture are shown in Fig. 1 and the Methods figure, not here.

  (a) beyond the view: gain of c over the current view by age, position and spawn offset, B against the memoryless
      control (its seed range as a grey band);
  (b) beyond a buffer: the 8-step path offset beyond the last 8, 16 and 32 views, by age (one hue, light -> dark);
  (c) returns: share of trips returning to the main water, efficiency of the way back and share retracing the way
      out, trained against memoryless;
  (d) over training: error within the 12-20-tile bin of the 16-step offset at age 32 for the state with 8 views
      (B, unstructured 64; seed ranges as bands) against the shuffled control (grey band, both maps), with the share of
      trips returning to the main water as a strip below;
  (e) between maps at matched distance: within-bin gain at age 64 (8-step path at 2-8 tiles; spawn offset) on B,
      structured 45 and unstructured 64 and 45, next to each map's share of trips returning to the main water (back
      in the main figure 9 October, as the qualification of the environment framing).

Seeds as open dots, means as lines or bars.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

BLUE = st.MAP_COLOURS["B"]
TARGETS = [("position", "position"), ("spawn_offset", "spawn offset")]
MAPS = ["B", "s45", "u64", "u45"]
ENV = [("8-step path (2-8 tiles)", "8 steps back\nat age 64"), ("spawn offset", "spawn offset\nat age 64"),
       ("returned", "returned\n(share of trips)")]
RETURNS = [("share_returned", "returned"), ("efficiency", "efficiency"), ("retrace_share", "retraced")]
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, c, d, e, er, f = (read(x) for x in ("b_age.csv", "c_bound.csv", "d_returns.csv", "e_training.csv",
                                            "e_returns.csv", "f_env.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 112 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.55, height_ratios=[1, 1.05], left=0.075, right=0.985, top=0.94,
                             bottom=0.09)

    # row 1: a (two targets), b
    r1 = outer[0].subgridspec(1, 3, wspace=0.42, width_ratios=[1, 1, 1.25])
    for k, (t, name) in enumerate(TARGETS):
        ax = fig.add_subplot(r1[k])
        band(ax, b[(b["map"] == "memoryless") & (b.target == t)], st.CONTROL)
        seeds_line(ax, b[(b["map"] == "B") & (b.target == t)], BLUE)
        age_axis(ax)
        ax.set_ylim(-0.02, 0.65)
        ax.set_title(name, color=st.INK)
        if k == 0:
            ax.set_ylabel("gain beyond the view")
            st.panel_label(ax, "a")
            ax.text(8.6, 0.47, "trained", color=BLUE, fontsize=5.5)
            ax.text(8.6, 0.10, "memoryless", color=st.INK2, fontsize=5.5)
    ax = fig.add_subplot(r1[2])
    sub8 = c[c.target == "past_offset_8"]
    for base, name, col in BUFFERS:
        sub = sub8[sub8.baseline == base]
        ages = sorted(sub.age.unique())
        mean = np.array([sub[sub.age == a].gain.mean() for a in ages])
        lo = np.array([sub[sub.age == a].gain.min() for a in ages])
        hi = np.array([sub[sub.age == a].gain.max() for a in ages])
        ax.fill_between(ages, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(ages, mean, color=col, lw=1.1, marker="o", ms=2.5, label=name)
    age_axis(ax, (16, 32, 64))
    ax.set_xlim(16 / 1.3, 64 * 1.15)
    ax.set_ylim(-0.02, 0.5)
    ax.set_title("8 steps back", color=st.INK)
    ax.legend(frameon=False, loc="upper right", title="beyond the last", title_fontsize=5.5, fontsize=5.5,
              handlelength=1.2, labelspacing=0.2)
    ax.set_ylabel("gain beyond the buffer")
    st.panel_label(ax, "b")

    # row 2: c returns, d over training (with the return strip)
    r2 = outer[1].subgridspec(1, 3, wspace=0.36, width_ratios=[0.9, 1.45, 1.45])
    ax = fig.add_subplot(r2[0])
    for i, (m, name) in enumerate(RETURNS):
        for g, dx, col in (("B", -0.17, BLUE), ("memoryless", 0.17, st.CONTROL)):
            v = d[(d["map"] == g) & (d.metric == m)].value.to_numpy(float)
            ax.scatter(np.full(len(v), i + dx) + np.linspace(-0.05, 0.05, len(v)), v, s=6, facecolor="none",
                       edgecolor=col, lw=0.6, zorder=3)
            ax.plot([i + dx - 0.12, i + dx + 0.12], [v.mean()] * 2, color=col, lw=1.4, zorder=4)
    ax.set_xticks(range(len(RETURNS)))
    ax.set_xticklabels([n for _, n in RETURNS])
    ax.set_xlim(-0.55, len(RETURNS) - 0.45)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction")
    ax.set_title("returns", color=st.INK)
    ax.text(-0.45, 0.93, "trained", color=BLUE, fontsize=5.5)
    ax.text(-0.45, 0.85, "memoryless", color=st.INK2, fontsize=5.5)
    st.panel_label(ax, "c")

    rd = r2[1].subgridspec(2, 1, hspace=0.1, height_ratios=[2.2, 1])
    ax = fig.add_subplot(rd[0])
    ax2 = fig.add_subplot(rd[1], sharex=ax)
    shuffled = e[(e.input == "c_shuffled+obs_hist8") & (e.ckp > 0)].groupby("ckp").error
    ax.fill_between(shuffled.min().index, shuffled.min().values, shuffled.max().values, color=st.CONTROL, alpha=0.22,
                    lw=0)
    ax.text(30, shuffled.mean().loc[shuffled.mean().index >= 30].iloc[0] + 1.4, "shuffled control", fontsize=5.5,
            color=st.INK2)
    for m, name in (("B", "B"), ("u64", "unstructured 64")):
        col = st.MAP_COLOURS[m]
        g = e[(e["map"] == m) & (e.input == "c+obs_hist8") & (e.ckp > 0)].groupby("ckp").error
        ax.fill_between(g.min().index, g.min().values, g.max().values, color=col, alpha=0.15, lw=0)
        ax.plot(g.mean().index, g.mean().values, color=col, lw=1.1)
        x_lab = 1800
        y_lab = np.interp(np.log(x_lab), np.log(g.mean().index), g.mean().values)
        ax.text(x_lab, y_lab + (1.9 if m == "u64" else -1.4), name, color=col, fontsize=5.5, ha="center",
                va="center")
        s = er[(er["map"] == m) & (er.ckp > 0)].groupby("ckp").value
        ax2.fill_between(s.min().index, s.min().values, s.max().values, color=col, alpha=0.15, lw=0)
        ax2.plot(s.mean().index, s.mean().values, color=col, lw=1.1)
    ax.set_xscale("log")
    ax.set_ylim(0, 14)
    ax.set_ylabel("error (tiles)")
    ax.tick_params(labelbottom=False)
    ax.set_title("over training: 16 steps back at age 32, 12–20 tiles away", color=st.INK, loc="left")
    st.panel_label(ax, "d", x=-0.1)
    ax2.set_ylim(0, 0.55)
    ax2.set_yticks([0, 0.5])
    ax2.set_ylabel("returned")
    ax2.set_xlabel("training update")
    ax2.set_xticks([25, 100, 400, 1000, 5000])
    ax2.set_xticklabels(["25", "100", "400", "1,000", "5,000"])
    ax2.minorticks_off()
    for a in (ax, ax2):
        a.yaxis.set_label_coords(-0.1, 0.5)

    # e: between maps at matched distance, with each map's return share
    re_ = r2[2].subgridspec(1, 3, wspace=0.35)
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
