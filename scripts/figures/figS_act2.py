"""Supplementary figure for Act 2: what left Fig. 3, in full (13 October; the supplement shows every series cut from
a main figure).

    figS_act2.py --data <figdata/act2 from figdata_act2.py> --out <pdf>

Drawn from the same figure data as Fig. 3 (figdata_act2.py), in its style (needs by shade and marker, the rotated arm
grey, maps by hue, mean +- s.d. over seeds); the control is the blind write, except in d and e, which show the
rotated trace as an arm of its own:

  (a) the main-water fade, all three needs: change in drinking from any water within the 16 follow steps (the drank
      column) against alpha, with the blind write (c_home.csv; Fig. 3c draws the first drink at the main water);
  (b, 27 Nov: all three windows) the same events: reached the main water by 4, 8 and 16 follow steps, fully removed
      and the blind write against the unedited agent, per need (c_home_arrival.csv);
  (c) the position edit: walk-back toward the true position against the step after the write, released (one write)
      and held (re-installed for 16 steps), with the blind write (the placebo arm) and the sham (d_edit.csv);
  (d) over training on the four maps, seeds 1-3: forward progress with the trace intact, removed and rotated - the
      behaviour behind Fig. 3d's difference (d_maps_training.csv);
  (e) forward progress intact, removed and rotated at 2,000 on the four maps, five seeds (f_maps.csv).
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import style as st
from fig_act2 import FED, LEG, NEEDS, ladder, mean_sd, needs_mean

MAPS = ("B", "s45", "u64", "u45")
TRAIN_CKPS = [25, 50, 100, 200, 400, 500, 750, 1000, 2000]
WINDOWS = ((4, st.BLUE_RAMP[1]), (8, st.BLUE_RAMP[3]), (16, st.BLUE_RAMP[4]))   # as Fig. S6a, b   # 500, 750: fill_500_750_1e21be6 (21 Nov), as Fig. 3d


def change_from_unedited(d, needs):
    """Value minus the unedited arm (fade_000) of the same seed and need, in points."""
    d = d[d.need.isin([n for n, *_ in needs])].copy()
    base = d[d.arm == "fade_000"].set_index(["seed", "need"]).value
    if base.index.duplicated().any() or len(base) != 5 * len(needs):
        raise SystemExit(f"expected one unedited arm per seed and need, got {len(base)}")
    d["value"] = (d.value - [base[(s_, n_)] for s_, n_ in zip(d.seed, d.need)]) * 100
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    ch, ed, fm, dm, ca = (read(x) for x in ("c_home.csv", "d_edit.csv", "f_maps.csv", "d_maps_training.csv",
                                             "c_home_arrival.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 112 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.55, left=0.11, right=0.985, top=0.95, bottom=0.09)
    r1 = outer[0].subgridspec(1, 3, wspace=0.45)
    key = lambda items: [Line2D([], [], color=c_, lw=1.1, ls=l_, marker=m_, ms=2.4, label=n_) for n_, c_, m_, l_ in items]
    blind_h = Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="blind write")
    all_needs = NEEDS + (FED,)

    # a: the main-water fade for all three needs - drinking from any water, against alpha
    for i, (frame, metric, ylabel, letter) in enumerate(((ch, "drank", "change in drinking (points)", "a"),)):
        ax = fig.add_subplot(r1[i])
        ladder(ax, change_from_unedited(frame[(frame.step == 8) & (frame.metric == metric)], all_needs), 1.0, all_needs,
               control="blind")
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_ylabel(ylabel)
        ax.text(0.0, 1.02, "main water", transform=ax.transAxes, fontsize=6, color=st.INK, ha="left", va="bottom")
        if letter == "a":
            ax.legend(handles=key([(n_, c_, m_, "-") for _, n_, c_, m_ in all_needs]) + [blind_h], loc="lower left",
                      bbox_to_anchor=(0.16, 0.0), **LEG)   # right of the divider, clear of the control points
        st.panel_label(ax, letter)

    # b (27 Nov): reaching the main water by 4, 8 and 16 steps, fully removed (blue, light to dark) and the blind write
    # (grey) against the unedited agent, per need - the fade moves hungry and sated agents' arrival earlier
    ax = fig.add_subplot(r1[1])
    for i, (need, label, _, marker) in enumerate(all_needs):
        for side, arm in ((-0.2, "fade_100"), (0.2, "blind")):
            for j, (k, colour) in enumerate(WINDOWS):
                sub = ca[(ca.metric == "reached") & (ca.step == k) & (ca.need == need)]
                p = sub.pivot_table(index="seed", columns="arm", values="value")
                if len(p) != 5 or p[["fade_000", arm]].isna().any().any():
                    raise SystemExit(f"c_home_arrival {need} {k} {arm}: expected five seeds")
                v = (p[arm] - p.fade_000).to_numpy() * 100
                ax.errorbar(i + side + 0.09 * (j - 1), v.mean(), yerr=v.std(ddof=1), color=colour if arm == "fade_100"
                            else st.CONTROL, marker=marker, ms=2.4, lw=0, elinewidth=0.7, capsize=1.2, capthick=0.7)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(all_needs)))
    ax.set_xticklabels([label for _, label, _, _ in all_needs])
    ax.set_xlim(-0.55, len(all_needs) - 0.45)
    ax.set_ylabel("change in reaching the\nmain water (points)")
    ax.text(0.0, 1.02, "main water, fully removed and blind", transform=ax.transAxes, fontsize=6, color=st.INK,
            ha="left", va="bottom")
    ax.legend(handles=[Line2D([], [], color=c_, lw=0, marker="o", ms=2.4, label=f"within {k} steps") for k, c_ in WINDOWS]
              + [Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="blind write")], loc="lower left", **LEG)
    st.panel_label(ax, "b")

    # d: the position edit - walk-back toward the true position after one write (released) or a held one, with the
    # placebo (a write of the same size the read-out cannot see) and the sham (the held writing of the true position)
    ax = fig.add_subplot(r1[2])
    for hold, ls in (("released", "-"), ("held", "--")):
        for arm, col in (("treated", st.BLUE_RAMP[4]), ("placebo", st.CONTROL), ("sham", st.BLUE_RAMP[1])):
            sub = ed[(ed.hold == hold) & (ed.arm == arm)]
            if sub.empty:
                continue
            groups = {k: g.walk.to_numpy() for k, g in sub.groupby("step")}
            if any(len(v) != 5 for v in groups.values()):
                raise SystemExit(f"d_edit {hold} {arm}: expected five seeds per step")
            mean_sd(ax, "add", groups, col, "o", ls=ls)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks([0, 8, 16, 24, 32])
    ax.set_xlabel("steps after the write")
    ax.set_ylabel("walked back toward the\ntrue position (tiles)")
    ax.legend(handles=key([("edit, released", st.BLUE_RAMP[4], "o", "-"), ("edit, held", st.BLUE_RAMP[4], "o", "--"),
                           ("blind write", st.CONTROL, "o", "-"), ("sham, held", st.BLUE_RAMP[1], "o", "--")]),
              loc="upper left", **{**LEG, "handlelength": 3.2})
    ax.set_ylim(-0.3, 5.2)   # room for the key above the curves
    st.panel_label(ax, "c")

    r2 = outer[1].subgridspec(1, 2, wspace=0.3, width_ratios=[1.4, 1])
    # d: forward progress with the trace intact, removed (alpha = 1) and rotated over training, one small panel per map,
    # thirsty and hungry averaged per seed, seeds 1-3
    t = needs_mean(dm[dm.arm.isin(["fade_000", "fade_100", "scramble"])], ["map", "ckp", "arm"])
    fg = r2[0].subgridspec(2, 2, wspace=0.16, hspace=0.25)
    axes = []
    for i, m in enumerate(MAPS):
        ax = fig.add_subplot(fg[i // 2, i % 2], sharey=axes[0] if axes else None)
        axes.append(ax)
        for arm, col, ls in (("fade_000", st.MAP_COLOURS[m], "-"), ("fade_100", st.MAP_COLOURS[m], "--"),
                             ("scramble", st.CONTROL, "-")):
            g = t[(t["map"] == m) & (t.arm == arm)]
            if sorted(set(g.ckp)) != TRAIN_CKPS or (g.groupby("ckp").seed.nunique() != 3).any():
                raise SystemExit(f"d_maps_training {m} {arm}: expected seeds 1-3 at {TRAIN_CKPS}")
            mu, sd = g.groupby("ckp").value.mean(), g.groupby("ckp").value.std(ddof=1)
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=col, alpha=0.12, lw=0)
            ax.plot(mu.index, mu.values, color=col, lw=0.9, ls=ls, marker="o", ms=1.8, mew=0)
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([25, 100, 1000])
        ax.set_xticklabels(["25", "100", "1,000"] if i >= 2 else [])
        ax.minorticks_off()
        ax.set_xlim(20, 2300)
        ax.tick_params(labelleft=i % 2 == 0)
        ax.text(0.04, 0.95, st.MAP_SHORT[m], transform=ax.transAxes, fontsize=5.5, color=st.INK, va="top")
    axes[2].set_xlabel("training update")
    axes[2].xaxis.set_label_coords(1.06, -0.3)   # one label centred under the pair
    axes[0].set_ylabel("forward progress per move")
    axes[0].yaxis.set_label_coords(-0.42, -0.1)
    axes[0].legend(handles=key([("path intact", st.INK2, "o", "-"), ("path removed", st.INK2, "o", "--"),
                                ("rotated", st.CONTROL, "o", "-")]), loc="lower left", bbox_to_anchor=(0.0, 1.02),
                   ncol=3, **{**LEG, "fontsize": 5.0, "columnspacing": 1.0, "handlelength": 1.8})   # above the block
    st.panel_label(axes[0], "d", x=-0.55)

    # e: forward progress intact, removed and rotated at 2,000 on the four maps, five seeds, thirsty and hungry
    # averaged per seed
    ax = fig.add_subplot(r2[1])
    f = needs_mean(fm[(fm.metric == "forward") & fm.arm.isin(["fade_000", "fade_100", "scramble"])], ["map", "arm"])
    if set(f["map"]) != set(MAPS) or f.groupby(["map", "arm"]).seed.nunique().min() < 5:
        raise SystemExit("f_maps.csv: five seeds of each arm on each of the four maps needed")
    for i, m in enumerate(MAPS):
        for arm, dx, fill in (("fade_000", -0.15, True), ("fade_100", 0.0, False), ("scramble", 0.15, True)):
            v = f[(f["map"] == m) & (f.arm == arm)].value.to_numpy()
            col = st.CONTROL if arm == "scramble" else st.MAP_COLOURS[m]
            ax.errorbar([i + dx], [v.mean()], yerr=[v.std(ddof=1)], color=col, marker="o", ms=2.8, lw=0, elinewidth=0.7,
                        capsize=1.2, capthick=0.7, mfc=col if fill else "white", mec=col)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax.set_xlim(-0.6, len(MAPS) - 0.4)
    ax.set_xlabel("map type")
    ax.set_ylabel("forward progress per move")
    ax.legend(handles=[Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.8, label="path intact"),
                       Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.8, mfc="white", label="path removed"),
                       Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.8, label="rotated")],
              loc="upper left", **LEG)
    st.panel_label(ax, "e")

    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
