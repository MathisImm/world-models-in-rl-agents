"""Fig. 3 (Act 2): the policy uses the trace.

    fig_act2.py --data <figdata/act2 from figdata_act2.py> --out <pdf>

Panels: (a) the fade, held against an unedited shadow copy of the state, and the position edit; (b) path fade: forward
progress over 8 steps against the share alpha of the trace removed, with the scrambled trace as the floor, hungry and
thirsty walking agents; (c) water fade: drinking against alpha and with the scrambled memory, thirsty agents
approaching a remembered water out of view; (d) position edit: walk back against the false 12-cell shift, by follow
step, after one write (released) and held for 16 steps, against a same-size placebo and a sham hold; (e) over
training: share of forward progress the trace accounts for, and the slope of drinking on alpha, at updates 200, 400
and 2,000. B, five seeds; thin lines or open dots seeds, thick lines or bars the mean.
"""
import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

BLUE = st.MAP_COLOURS["B"]
SCR_X = 1.35


def alpha(arm):
    m = re.fullmatch(r"fade_(\d{3})", arm)
    return int(m.group(1)) / 100 if m else np.nan


def schematic(ax):
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    t = np.linspace(0, 6, 50)
    shadow = 7.5 + 0.9 * np.cos(t * 0.8)
    x0 = 0.4 + t
    ax.plot(x0, shadow, color=st.CONTROL, lw=0.8)
    ax.plot(x0, shadow + 0.5 * (4.8 - shadow), color=BLUE, lw=0.8)
    ax.plot(x0, np.full_like(t, 4.8), color=st.BLUE_RAMP[4], lw=0.8)
    for y, text in ((shadow[-1], "unedited copy"), ((shadow[-1] + 4.8) / 2, "α = 0.5"), (4.8, "α = 1: the mean")):
        ax.text(6.6, y, text, fontsize=5, va="center", color=st.INK2)
    ax.text(0.4, 9.3, "fade: decoded offset held for 16 steps", fontsize=5.5, color=st.INK)
    ax.text(0.4, 2.3, "position edit: decoded position\nmoved 12 cells, once or held", fontsize=5.5, color=st.INK)
    ax.annotate("", xy=(8.6, 1.0), xytext=(5.6, 1.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=BLUE, mutation_scale=6))
    ax.scatter([5.6], [1.0], s=10, color=st.CONTROL, zorder=3)
    ax.text(5.6, 0.0, "true", fontsize=5, ha="center", color=st.INK2)
    ax.text(8.6, 0.0, "written", fontsize=5, ha="center", color=st.INK2)


def ladder(ax, d, metric_scale, styles):
    for need, ls in styles:
        sub = d[(d.need == need) & (d.arm.str.startswith("fade_") | (d.arm == "scramble"))].copy()
        sub["x"] = [alpha(a) if a != "scramble" else SCR_X for a in sub.arm]
        for s, g in sub.groupby("seed"):
            lad = g[g.x <= 1].sort_values("x")
            ax.plot(lad.x, lad.value * metric_scale, color=BLUE, lw=0.4, ls=ls, alpha=0.35)
            sc = g[g.x == SCR_X]
            ax.scatter(sc.x, sc.value * metric_scale, s=5, facecolor="none", edgecolor=st.CONTROL, lw=0.5)
        m = sub.groupby("x").value.mean() * metric_scale
        ax.plot(m[m.index <= 1].index, m[m.index <= 1].values, color=BLUE, lw=1.2, ls=ls, marker="o", ms=2.5)
        ax.plot([SCR_X - 0.08, SCR_X + 0.08], [m[SCR_X]] * 2, color=st.CONTROL, lw=1.4)
    ax.set_xticks([0, 0.5, 1, SCR_X])
    ax.set_xticklabels(["0", "0.5", "1", "scr."])
    ax.set_xlabel("share of the content removed (α)")
    ax.set_xlim(-0.1, SCR_X + 0.15)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, c, d, e = (read(x) for x in ("b_path.csv", "c_water.csv", "d_edit.csv", "e_training.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 105 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.62, left=0.075, right=0.985, top=0.95, bottom=0.11)
    r1 = outer[0].subgridspec(1, 3, wspace=0.45, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(r1[0])
    schematic(ax)
    st.panel_label(ax, "a", x=0.0, y=1.0)

    ax = fig.add_subplot(r1[1])
    ladder(ax, b[b.step == 8], 1.0, [("thirsty", "-"), ("hungry", "--")])
    ax.set_ylabel("forward progress per move")
    ax.set_title("path trace, walking agents", color=st.INK)
    ax.text(0.02, 0.03, "thirsty (solid), hungry (dashed)", transform=ax.transAxes, fontsize=5.2, color=st.INK2)
    st.panel_label(ax, "b")

    ax = fig.add_subplot(r1[2])
    ladder(ax, c[c.step == 8], 100.0, [("thirsty", "-")])
    ax.set_ylabel("drank within the window (%)")
    ax.set_title("remembered water, thirsty agents", color=st.INK)
    st.panel_label(ax, "c")

    r2 = outer[1].subgridspec(1, 4, wspace=0.5, width_ratios=[1.0, 1.0, 0.8, 0.8])
    for k, hold in enumerate(("released", "held")):
        ax = fig.add_subplot(r2[k])
        for arm, col, lw in (("treated", BLUE, 1.2), ("placebo", st.CONTROL, 1.0)):
            sub = d[(d.hold == hold) & (d.arm == arm)]
            for s, g in sub.groupby("seed"):
                ax.plot(g.step, g.walk, color=col, lw=0.4, alpha=0.35)
            m = sub.groupby("step").walk.mean()
            ax.plot(m.index, m.values, color=col, lw=lw, marker="o", ms=2.2)
        if hold == "held":
            ax.axvspan(0, 16, color="#f0efec", zorder=0, lw=0)
            ax.text(8, 4.3, "held", fontsize=5.2, ha="center", color=st.INK2)
        ax.set_ylim(-0.3, 4.6)
        ax.set_xlabel("steps after the write")
        ax.set_title(f"position edit, {hold}", color=st.INK)
        if k == 0:
            ax.set_ylabel("walked back against\nthe false shift (tiles)")
            ax.text(31, 0.3, "placebo", fontsize=5.2, ha="right", color=st.INK2)
            st.panel_label(ax, "d")
    for k, (metric, arm, title, ylab, scale) in enumerate((
            ("forward", "share accounted (scramble floor)", "path trace", "share of forward\nprogress accounted for", 1),
            ("drank", "slope on alpha", "remembered water", "drinking per unit α\n(points)", 100))):
        ax = fig.add_subplot(r2[k + 2])
        sub = e[(e.metric == metric) & (e.arm == arm)]
        if metric == "forward":
            sub = sub[sub.need.isin(["thirsty", "hungry"])]
        ckps = [200, 400, 2000]
        for i, ck in enumerate(ckps):
            v = sub[sub.ckp == ck].value.to_numpy() * scale
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=6, facecolor="none",
                       edgecolor=BLUE, lw=0.6, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=BLUE, lw=1.4, zorder=4)
        ax.set_xticks(range(len(ckps)))
        ax.set_xticklabels(["200", "400", "2,000"])
        ax.set_xlabel("training update")
        ax.set_title(title, color=st.INK)
        ax.set_ylabel(ylab)
        ax.axhline(0, color=st.AXIS, lw=0.6)
        if k == 0:
            ax.axhline(1, color=st.AXIS, lw=0.6, ls=":")
            st.panel_label(ax, "e")
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
