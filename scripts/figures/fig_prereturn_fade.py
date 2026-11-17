"""The main-water fade at the turn home (results tree II.2.h): draft panels for the supplement (16 Nov).

    fig_prereturn_fade.py --data <figdata/prereturn_fade from figdata_prereturn_fade.py> --out <pdf>

In Fig. 3's style (needs by shade and marker, the blind write grey at the left of alpha = 0, mean +- s.d. over seeds):
  (a-c) by follow step 32, change from the intact agent against alpha: reached the main water (a), first drink taken
        at the main water (b), drunk from any water (c);
  (d-f) per need, the change in having reached the main water over the 32 follow steps, with the memory removed
        (alpha = 1), rotated and the blind write; the natural turn is at step 12, the edit is held for steps 1-16.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style as st
from fig_act2 import FED, LEG, NEEDS, ladder
from figS_act2 import change_from_unedited

ALL = NEEDS + (FED,)
TURN, HOLD = 12, 16


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    lad = pd.read_csv(os.path.join(args.data, "ladder.csv"))
    course = pd.read_csv(os.path.join(args.data, "course.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.5, left=0.075, right=0.985, top=0.95, bottom=0.09)
    key = lambda items: [Line2D([], [], color=c_, lw=1.1, ls=l_, marker=m_, ms=2.4, label=n_) for n_, c_, m_, l_ in items]
    need_h = key([(n_, c_, m_, "-") for _, n_, c_, m_ in ALL])
    blind_h = Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="blind write")

    r1 = outer[0].subgridspec(1, 3, wspace=0.35)
    for i, (metric, ylabel, letter) in enumerate((("reached", "reached main water\nby step 32 (Δ points)", "a"),
                                                  ("drank_at_home", "first drink at main water\nby step 32 (Δ points)", "b"),
                                                  ("drank", "drank from any water\nby step 32 (Δ points)", "c"))):
        ax = fig.add_subplot(r1[i])
        sub = lad[(lad.metric == metric) & (lad.step == 32)]
        ladder(ax, change_from_unedited(sub, ALL), 1.0, ALL, control="blind")
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_ylabel(ylabel)
        if letter == "a":
            ax.legend(handles=need_h + [blind_h], loc="lower left", bbox_to_anchor=(0.16, 0.0), **LEG)
        st.panel_label(ax, letter)

    r2 = outer[1].subgridspec(1, 3, wspace=0.35)
    axes = []
    for i, ((need, name, col, mk), letter) in enumerate(zip(ALL, "def")):
        ax = fig.add_subplot(r2[i], sharey=axes[0] if axes else None)
        axes.append(ax)
        g = course[course.need == need].pivot_table(index=["seed", "step"], columns="arm", values="value")
        ax.axvspan(0.5, HOLD + 0.5, color=st.GRID, alpha=0.5, lw=0, zorder=0)
        ax.axvline(TURN, color=st.MUTED, lw=0.7, ls=":", zorder=1)
        for arm, c_, ls in (("fade_100", col, "-"), ("scramble", col, "--"), ("blind", st.CONTROL, "-")):
            diff = ((g[arm] - g["fade_000"]) * 100).rename("v").reset_index()
            if (diff.groupby("step").seed.nunique() != 5).any():
                raise SystemExit(f"course {need} {arm}: expected five seeds per step")
            mu, sd = diff.groupby("step").v.mean(), diff.groupby("step").v.std(ddof=1)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=c_, alpha=0.15, lw=0)
            ax.plot(mu.index, mu.values, color=c_, lw=1.1, ls=ls)
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_xlim(0.5, 32.5)
        ax.set_xticks([1, 8, 12, 16, 24, 32])
        ax.set_xlabel("follow step")
        if i == 0:
            ax.set_ylabel("reached main water (Δ points)")
        else:
            ax.tick_params(labelleft=False)
        ax.text(0.03, 0.95, name, transform=ax.transAxes, fontsize=6, color=st.INK, va="top")
        if i == 0:
            ax.legend(handles=key([("removed (α = 1)", st.INK2, "", "-"), ("rotated", st.INK2, "", "--"),
                                   ("blind write", st.CONTROL, "", "-")]), loc="lower left", **LEG)
        st.panel_label(ax, letter)
    axes[1].text(TURN + 0.3, axes[1].get_ylim()[1], "natural turn", fontsize=5.3, color=st.MUTED, va="top", ha="left")
    axes[2].text(HOLD - 0.3, axes[2].get_ylim()[1], "edit held", fontsize=5.3, color=st.MUTED, va="top", ha="right")
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
