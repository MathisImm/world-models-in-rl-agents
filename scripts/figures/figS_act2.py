"""Supplementary figure for Act 2: what left Fig. 3, in full (13 October; the supplement shows every series cut from
a main figure).

    figS_act2.py --data <figdata/act2 from figdata_act2.py> --out <pdf>

Drawn from the same figure data as Fig. 3 (figdata_act2.py), in its style (needs by shade and marker, the rotated arm
grey, maps by hue, mean +- s.d. over seeds):

  (a) the nearest-water fade on structured 64 at 2,000 (Fig. 3c until 13 Oct): change in drinking of thirsty agents
      against alpha, with the memory rotated (c_water.csv);
  (b) the main-water fade, all three needs: change in drinking from any water within the 16 follow steps (the drank
      column) against alpha (as Fig. 3c drew it 14-19 Oct; Fig. 3c now draws the first drink at the main water);
  (c) the same events: change in the heading toward the main water (cosine, points) against alpha (c_home.csv);
  (d) the position edit: walk-back toward the true position against the step after the write, released (one write)
      and held (re-installed for 16 steps), with the placebo and the sham (d_edit.csv);
  (e) the nearest-water fade over training: drinking per unit alpha at updates 200, 400, 1,000 and 2,000, per seed
      (e_training.csv);
  (f) over training on the four maps, seeds 1-3: forward progress with the trace intact, removed and rotated - the
      behaviour behind Fig. 3d's share (d_maps_training.csv; on structured 64 at 200-2,000, Fig. 3d until 14 Oct);
  (g) forward progress intact, removed and rotated at 2,000 on the four maps, five seeds (f_maps.csv; Fig. 3f until
      14 Oct);
  (h-j) the share of forward progress the trace accounts for: over training on structured 64 by need (h,
      e_training.csv), over training on the four maps from update 100 (i, d_maps_training.csv; undefined before in
      some cells), at 2,000 on the four maps by need (j, f_maps.csv);
  (k, l) the main-water fade's events: reached the main water by 8 (k) and 16 follow steps (l), change from the
      unedited agent against alpha, all three needs, with the blind write (c_home_arrival.csv; 18 Oct).
Panels a-c keep the rotated memory as their grey reference (the supplement's shares use it); k, l and Fig. 3 show the
blind write.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style as st
from fig_act2 import FED, LEG, NEEDS, ladder, mean_sd, needs_mean

CKPS = [200, 400, 1000, 2000]
MAPS = ("B", "s45", "u64", "u45")
TRAIN_CKPS = [25, 50, 100, 200, 400, 500, 750, 1000, 2000]   # 500, 750: fill_500_750_1e21be6 (21 Nov), as Fig. 3d
SHARE = "share accounted (scramble floor)"


def change_from_unedited(d, needs):
    """Value minus the unedited arm (fade_000) of the same seed and need, in points."""
    d = d[d.need.isin([n for n, *_ in needs])].copy()
    base = d[d.arm == "fade_000"].set_index(["seed", "need"]).value
    if base.index.duplicated().any() or len(base) != 5 * len(needs):
        raise SystemExit(f"expected one unedited arm per seed and need, got {len(base)}")
    d["value"] = (d.value - [base[(s_, n_)] for s_, n_ in zip(d.seed, d.need)]) * 100
    return d


def training_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(CKPS)
    ax.set_xticklabels(["200", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(160, 2500)
    ax.set_xlabel("training update")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    cw, ch, ed, et, fm, dm, ca = (read(x) for x in ("c_water.csv", "c_home.csv", "d_edit.csv", "e_training.csv",
                                                    "f_maps.csv", "d_maps_training.csv", "c_home_arrival.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 215 * st.MM))   # four rows since 18 Oct (k, l: arrival at the main water)
    outer = fig.add_gridspec(4, 1, hspace=0.6, left=0.07, right=0.985, top=0.972, bottom=0.05)
    r1 = outer[0].subgridspec(1, 4, wspace=0.45)
    key = lambda items: [Line2D([], [], color=c_, lw=1.1, ls=l_, marker=m_, ms=2.4, label=n_) for n_, c_, m_, l_ in items]
    rot_h = Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="rotated")
    all_needs = NEEDS + (FED,)

    # a: the nearest-water fade (thirsty agents), as Fig. 3c drew it until 13 Oct
    ax = fig.add_subplot(r1[0])
    ladder(ax, change_from_unedited(cw[cw.step == 8], NEEDS[:1]), 1.0, NEEDS[:1], control="scramble")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_ylabel("change in drinking (points)")
    ax.legend(handles=key([(n_, c_, m_, "-") for _, n_, c_, m_ in NEEDS[:1]]) + [rot_h], loc="upper right", **LEG)
    ax.text(0.0, 1.02, "nearest water", transform=ax.transAxes, fontsize=6, color=st.INK, ha="left", va="bottom")
    st.panel_label(ax, "a")

    # b, c: the main-water fade for all three needs - drinking and the heading toward the main water
    for i, (metric, ylabel, letter) in enumerate((("drank", "change in drinking (points)", "b"),
                                                   ("toward_own", "change in heading to the\nmain water (points)", "c"))):
        ax = fig.add_subplot(r1[1 + i])
        ladder(ax, change_from_unedited(ch[(ch.step == 8) & (ch.metric == metric)], all_needs), 1.0, all_needs,
               control="scramble")   # the supplement keeps the rotated reference of its shares
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_ylabel(ylabel)
        ax.text(0.0, 1.02, "main water", transform=ax.transAxes, fontsize=6, color=st.INK, ha="left", va="bottom")
        if letter == "b":
            ax.legend(handles=key([(n_, c_, m_, "-") for _, n_, c_, m_ in all_needs]) + [rot_h], loc="lower left",
                      bbox_to_anchor=(0.16, 0.0), **LEG)   # right of the divider, clear of the rotated points
        st.panel_label(ax, letter)

    # d: the position edit - walk-back toward the true position after one write (released) or a held one, with the
    # placebo (a write of the same size the read-out cannot see) and the sham (the held writing of the true position)
    ax = fig.add_subplot(r1[3])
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
                           ("placebo", st.CONTROL, "o", "-"), ("sham, held", st.BLUE_RAMP[1], "o", "--")]),
              loc="upper left", **{**LEG, "handlelength": 3.2})
    ax.set_ylim(-0.3, 5.2)   # room for the key above the curves
    st.panel_label(ax, "d")

    r2 = outer[1].subgridspec(1, 3, wspace=0.4)
    # e: the nearest-water fade over training - drinking per unit alpha, one line per seed and their mean
    ax = fig.add_subplot(r2[0])
    sub = et[(et.metric == "drank") & (et.arm == "slope on alpha")]
    groups = {k: sub[sub.ckp == k].value.to_numpy() * 100 for k in CKPS}
    if any(len(v) != 5 for v in groups.values()):
        raise SystemExit("e_training drinking slope: expected five seeds per checkpoint")
    for s in sorted(set(sub.seed)):
        g = sub[sub.seed == s].set_index("ckp").value.reindex(CKPS) * 100
        ax.plot(CKPS, g.values, color=st.BLUE_RAMP[1], lw=0.6, zorder=2)
    mean_sd(ax, "mul", groups, st.BLUE_RAMP[4], "o")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    training_axis(ax)
    ax.set_ylabel("drinking per unit α (points),\nnearest water, thirsty")
    st.panel_label(ax, "e")

    # f (14 Oct): forward progress with the trace intact, removed (alpha = 1) and rotated over training, one small panel
    # per map (Fig. 3d until 14 Oct, now on the four maps of Fig. 3d), thirsty and hungry averaged per seed, seeds 1-3
    t = needs_mean(dm[dm.arm.isin(["fade_000", "fade_100", "scramble"])], ["map", "ckp", "arm"])
    fg = r2[1].subgridspec(2, 2, wspace=0.16, hspace=0.25)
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
    axes[0].legend(handles=key([("trace intact", st.INK2, "o", "-"), ("trace removed", st.INK2, "o", "--"),
                                ("rotated", st.CONTROL, "o", "-")]), loc="lower left", bbox_to_anchor=(0.0, 1.02),
                   ncol=3, **{**LEG, "fontsize": 5.0, "columnspacing": 1.0, "handlelength": 1.8})   # above the block
    st.panel_label(axes[0], "f", x=-0.55)

    # g (14 Oct; Fig. 3f until then): forward progress intact, removed and rotated at 2,000 on the four maps, five
    # seeds, thirsty and hungry averaged per seed
    ax = fig.add_subplot(r2[2])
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
    ax.legend(handles=[Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.8, label="trace intact"),
                       Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.8, mfc="white", label="trace removed"),
                       Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.8, label="rotated")],
              loc="upper left", **LEG)
    st.panel_label(ax, "g")

    # bottom row (14 Oct): the share of forward progress the trace accounts for (rotated trace as the floor) - over
    # training on structured 64 by need (h, five seeds), over training on the four maps (i, seeds 1-3, from update 100:
    # before it the share is undefined in some cells), at 2,000 on the four maps by need (j)
    r3 = outer[2].subgridspec(1, 3, wspace=0.4)
    share_axis = lambda ax_: (ax_.axhline(1, color=st.AXIS, lw=0.6, ls=":"), ax_.axhline(0, color=st.AXIS, lw=0.6),
                              ax_.set_ylim(0, 1.3), ax_.set_ylabel("share accounted for by the path"))
    ax = fig.add_subplot(r3[0])
    for k, (need, name, col, mk) in enumerate(NEEDS):
        sub = et[(et.metric == "forward") & (et.arm == SHARE) & (et.need == need)]
        groups = {c_: sub[sub.ckp == c_].value.to_numpy() for c_ in CKPS}
        if any(len(v) != 5 or np.isnan(v).any() for v in groups.values()):
            raise SystemExit(f"e_training share {need}: expected five seeds per checkpoint")
        mean_sd(ax, "mul", groups, col, mk, dodge=0.03 * (k - 0.5), label=name)
    share_axis(ax)
    training_axis(ax)
    ax.legend(handles=key([(n_, c_, m_, "-") for _, n_, c_, m_ in NEEDS]), loc="lower right", **LEG)
    ax.text(0.0, 1.02, "s64", transform=ax.transAxes, fontsize=6, color=st.INK, ha="left", va="bottom")
    st.panel_label(ax, "h")

    ax = fig.add_subplot(r3[1])
    share_ckps = [k for k in TRAIN_CKPS if k >= 100]
    t = needs_mean(dm[(dm.arm == SHARE) & (dm.ckp >= 100)], ["map", "ckp"])
    for m in MAPS:
        g = t[t["map"] == m]
        if sorted(set(g.ckp)) != share_ckps or (g.groupby("ckp").seed.nunique() != 3).any():
            raise SystemExit(f"d_maps_training share {m}: expected seeds 1-3 at {share_ckps}")
        mu, sd = g.groupby("ckp").value.mean(), g.groupby("ckp").value.std(ddof=1)
        ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=st.MAP_COLOURS[m], alpha=0.13, lw=0)
        ax.plot(mu.index, mu.values, color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, mew=0)
    share_axis(ax)
    ax.set_xscale("log")
    ax.set_xticks([100, 400, 1000, 2000])
    ax.set_xticklabels(["100", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(85, 2300)
    ax.set_xlabel("training update")
    ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, label=st.MAP_SHORT[m])
                       for m in MAPS], loc="lower right", ncol=2, columnspacing=0.8, **LEG)
    st.panel_label(ax, "i")

    # j: the share at 2,000 on the four maps, by need (five seeds)
    ax = fig.add_subplot(r3[2])
    for i, m in enumerate(MAPS):
        for k, (need, name, col, mk) in enumerate(NEEDS):
            v = fm[(fm["map"] == m) & (fm.metric == "forward") & (fm.arm == SHARE) & (fm.need == need)].value.dropna()
            if len(v) != 5:
                raise SystemExit(f"f_maps {m} {need}: expected five seeds, got {len(v)}")
            ax.errorbar([i + 0.15 * (2 * k - 1)], [v.mean()], yerr=[v.std(ddof=1)], color=st.MAP_COLOURS[m], marker=mk,
                        ms=2.8, lw=0, elinewidth=0.7, capsize=1.2, capthick=0.7,
                        mfc=st.MAP_COLOURS[m] if need == "thirsty" else "white", mec=st.MAP_COLOURS[m])
    ax.axhline(1, color=st.AXIS, lw=0.6, ls=":")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax.set_xlim(-0.6, len(MAPS) - 0.4)
    ax.set_xlabel("map type")
    ax.set_ylabel("share accounted for by the path")
    ax.legend(handles=[Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.6, label="thirsty"),
                       Line2D([], [], color=st.INK2, lw=0, marker="s", ms=2.6, mfc="white", label="hungry")],
              loc="lower right", **LEG)
    st.panel_label(ax, "j")

    # k, l (18 Oct): the main-water fade's events, reached the main water by 8 and 16 follow steps (first passage, as
    # Fig. 4b, d), change from the unedited agent against alpha, all three needs, the blind write as the control
    r4 = outer[3].subgridspec(1, 4, wspace=0.45)
    blind_h = Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="blind write")
    for i, (k, letter) in enumerate(((8, "k"), (16, "l"))):
        ax = fig.add_subplot(r4[i])
        ladder(ax, change_from_unedited(ca[(ca.step == k) & (ca.metric == "reached")], all_needs), 1.0, all_needs,
               control="blind")
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_ylabel(f"change in reaching the main\nwater by {k} steps (points)")
        ax.text(0.0, 1.02, "main water", transform=ax.transAxes, fontsize=6, color=st.INK, ha="left", va="bottom")
        if letter == "k":
            ax.legend(handles=key([(n_, c_, m_, "-") for _, n_, c_, m_ in all_needs]) + [blind_h], loc="lower left",
                      bbox_to_anchor=(0.16, 0.0), **LEG)
        st.panel_label(ax, letter)

    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
