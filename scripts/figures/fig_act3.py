"""Fig. 4 (Act 3): the body steers what the agent does with its memory.

    fig_act3.py --data <figdata/act3 from figdata_act3.py> --out <pdf>

Layout of 12 October, mirroring Figs 2-3: the trained structured-64 agents at 2,000 in the top row, the same patch over
training and across maps below, with retention. The design is in Fig. 1c and the Methods figure, so no schematic.
Patches by shade, marker and line style (thirst: dark circles, solid; satiety: dark, dashed, open; hunger: light
squares), maps by hue (as in Figs 2d-e and 3f), the food-patch control grey, means +- s.d. over five seeds, keys
inside, no titles.

  (a) pre-return: how much closer to the main water than in the agent's own unpatched run, by step from the turn
      home in that run, for thirst patched from 12 steps before the turn and satiety from 4 steps before, each over
      the 16 steps it is held (prereturn.summarise);
  (b) observation patch at any moment with a remembered water out of view, held for 8 steps: per arm (satiety shown to
      thirsty agents, thirst and hunger shown to fed agents; the food value set high for thirsty agents in grey), the
      change in drinking over 16 steps (obs_patch.summarise) and, at the end of the patch, tiles toward the main water
      (the nearest remembered foliage for hunger) and outward from the explored area (patch_destination.table);
  (c) retention: the share of a perturbation of each memory kept over 8 steps at a low (needy) minus a high (sated)
      body level, mean +- s.d. of the paired difference, by memory and body variable; 38 of 40 seed cells keep more
      when needy (the true level and both levels in full: supplement);
  (d) over training: thirst before the turn, closer to the main water at 8 steps, at updates 200, 400, 1,000, 2,000;
  (e) across maps: thirst before the turn at 16 steps on structured 64 and the neighbours (design A), toward the main
      water (filled) and outward (open).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style as st

DARK, LIGHT = st.BLUE_RAMP[4], st.BLUE_RAMP[2]
LEG = dict(frameon=False, fontsize=5.3, handlelength=2.2, labelspacing=0.25, borderaxespad=0.3)
B_STEP = 8   # the observation patch is held for 8 steps (followed for 16): b reads its end
TURN_STEP = {"water_thirst_lead12": 12, "water_satiety_lead4": 4}   # the patch's lead before the agent's own turn
MEMORIES = (("nearest_water", "remembered water"), ("nearest_foliage", "remembered foliage"),
            ("past_offset_8", "8-step path"), ("position", "position"))


def ebar(ax, x, v, colour, marker, filled=True):
    v = np.asarray(v, float)
    ax.errorbar([x], [v.mean()], yerr=[v.std(ddof=1)], color=colour, marker=marker, ms=2.8, lw=0, elinewidth=0.7,
                capsize=1.2, capthick=0.7, mfc=colour if filled else "white", mec=colour)


def line(ax, xs, groups, colour, marker, ls="-", filled=True, label=None):
    m = [np.mean(groups[x]) for x in xs]
    sd = [np.std(groups[x], ddof=1) for x in xs]
    ax.errorbar(xs, m, yerr=sd, color=colour, ls=ls, lw=1.1, marker=marker, ms=2.4, elinewidth=0.7, capsize=1.2,
                capthick=0.7, mfc=colour if filled else "white", mec=colour, label=label)


def need_five(values, what):
    if len(values) != 5 or not np.isfinite(np.asarray(values, float)).all():
        raise SystemExit(f"{what}: {len(values)} seeds or missing values, expected 5 finite")
    return values


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, mv, c, r, dt, em = (read(x) for x in ("b_obs.csv", "b_move.csv", "c_prereturn.csv", "e_retention.csv",
                                              "d_training.csv", "e_maps.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.5, left=0.075, right=0.985, top=0.95, bottom=0.1)
    r1 = outer[0].subgridspec(1, 3, wspace=0.62, width_ratios=[1, 0.95, 1])
    key = lambda items: [Line2D([], [], color=c_, ls=l_, lw=1.1 if l_ != "none" else 0, marker=m_, ms=2.6,
                                mfc=c_ if f_ else "white", mec=c_, label=n_) for n_, c_, m_, l_, f_ in items]

    # a: pre-return, closer to the main water than the unpatched run, by step from the agent's own turn in that run;
    # each curve spans the 16 steps the patch is held
    ax = fig.add_subplot(r1[0])
    for patch, name, ls, filled in (("water_thirst_lead12", "thirst", "-", True),
                                    ("water_satiety_lead4", "satiety", "--", False)):
        sub = c[(c.patch == patch) & (c.arm == "treated") & c.measure.str.startswith("closer_")]
        sub = sub.assign(step=sub.measure.str.replace("closer_", "").astype(int))
        sub = sub[sub.step <= 16]
        lead = TURN_STEP[patch]   # the agent's own turn in its unpatched run, steps after the patch starts
        if lead not in set(sub.step):
            raise SystemExit(f"c_prereturn {patch}: no step {lead}")
        groups = {k_ - lead: need_five(g.minus_noop.to_numpy(), f"c_prereturn {patch} step {k_}")
                  for k_, g in sub.groupby("step")}
        line(ax, sorted(groups), groups, DARK, "o", ls=ls, filled=filled, label=name)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.axvline(0, color=st.INK2, lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("steps from the turn home in the unpatched run")
    ax.set_ylabel("closer to the main water (tiles)")
    ax.set_xticks([-12, -8, -4, 0, 4, 8, 12])
    ax.set_xlim(-12.8, 12.8)
    ax.set_ylim(-1.6, 6.2)   # room for the key above the curves
    ax.legend(loc="upper left", **LEG)
    st.panel_label(ax, "a")

    # b: the observation patch at any moment, one column per arm, three stacked tiers sharing the arms: change in
    # drinking over the 16 followed steps, and tiles gained toward the arm's target (the main water; the nearest
    # remembered foliage for hunger) and outward from the explored area at 8 steps, the end of the 8-step patch; the
    # food value patched for thirsty agents as the control (grey)
    tiers = r1[1].subgridspec(3, 1, hspace=0.18, height_ratios=[1.15, 1, 1])
    ARMS = (("satiety\nto thirsty", "obs_thirsty_shown95", "thirsty", "treated", DARK, "o", False, "closer_home"),
            ("thirst\nto fed", "obs_fed_shown10", "fed", "treated", DARK, "o", True, "closer_home"),
            ("hunger\nto fed", "obs_fed_shown10", "fed", "food", LIGHT, "s", True, "closer_foliage"))
    CONTROL = ("obs_thirsty_shown95", "thirsty", "food", "closer_home")   # food value set high for thirsty agents
    drank = lambda patch, need, arm: need_five(b[(b.patch == patch) & (b.need == need) &
                                                 (b.contrast == f"{arm} - noop")].value.to_numpy() * 100,
                                               f"b_obs {patch} {arm}")
    moved = lambda patch, arm, measure: need_five(mv[(mv.patch == patch) & (mv.arm == arm) & (mv.step == B_STEP) &
                                                     (mv.measure == measure)].minus_noop.to_numpy(),
                                                  f"b_move {patch} {arm} {measure}")
    axes = []
    for t, (ylabel, get) in enumerate((("drinking\n(points)", lambda p_, n_, a_, m_: drank(p_, n_, a_)),
                                        ("toward\ntarget (tiles)", lambda p_, n_, a_, m_: moved(p_, a_, m_)),
                                        ("outward\n(tiles)", lambda p_, n_, a_, m_: moved(p_, a_, "outward")))):
        ax = fig.add_subplot(tiers[t], sharex=axes[0] if axes else None)
        for i, (_, patch, need, arm, col, mk, filled, toward) in enumerate(ARMS):
            ebar(ax, i, get(patch, need, arm, toward), col, mk, filled=filled)
        ebar(ax, 0.28, get(*CONTROL), st.CONTROL, "s")
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.tick_params(axis="x", length=0 if t < 2 else 2.5, labelbottom=(t == 2))
        axes.append(ax)
    axes[-1].set_xticks(range(len(ARMS)))
    axes[-1].set_xticklabels([a[0] for a in ARMS])
    axes[-1].set_xlim(-0.45, len(ARMS) - 0.55)
    lo = min(a.get_ylim()[0] for a in axes[1:])
    hi = max(a.get_ylim()[1] for a in axes[1:])
    for a in axes[1:]:
        a.set_ylim(lo, hi)   # the two tile tiers on one scale
    axes[0].set_yticks([-20, 0])
    axes[0].legend(handles=key([("food value patched", st.CONTROL, "s", "none", True)]), loc="lower center", **LEG)
    st.panel_label(axes[0], "b")

    # c: retention by body variable and memory - the share of a perturbation surviving 8 steps at the low (needy)
    # minus the high (sated) body level, paired within seed, mean +- s.d. over seeds; rows per memory and body
    ax = fig.add_subplot(r1[2])
    rows = [(body, target) for target, _ in MEMORIES for body in ("water", "food")]
    ax.axvline(0, color=st.AXIS, lw=0.7, zorder=1)
    for i, (body, target) in enumerate(rows):
        g = r[(r.body == body) & (r.target == target)].sort_values("seed")
        low, high = (need_five(g[c_].to_numpy(), f"e_retention {body} {target} {c_}") for c_ in ("gain_low", "gain_high"))
        diff = low - high
        col, mk = (DARK, "o") if body == "water" else (LIGHT, "s")
        ax.errorbar([diff.mean()], [i], xerr=[diff.std(ddof=1)], color=col, marker=mk, ms=2.8, lw=0, elinewidth=0.7,
                    capsize=1.2, capthick=0.7, zorder=3)
    ax.set_yticks([2 * m + 0.5 for m in range(len(MEMORIES))])
    ax.set_yticklabels([n for _, n in MEMORIES])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-0.15, 0.7)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("share kept over 8 steps, needy − sated")
    ax.legend(handles=key([("water level", DARK, "o", "none", True), ("food level", LIGHT, "s", "none", True)]),
              loc="lower right", **LEG)
    st.panel_label(ax, "c", x=-0.45)
    # d: over training
    r2 = outer[1].subgridspec(1, 2, wspace=0.3, width_ratios=[2.1, 1])
    ax = fig.add_subplot(r2[0])
    ckps = [200, 400, 1000, 2000]
    sub = dt[dt.measure == "closer_8"]
    groups = {k: need_five(sub[sub.ckp == k].minus_noop.to_numpy(), f"d_training {k}") for k in ckps}
    line(ax, ckps, groups, st.MAP_COLOURS["B"], "o")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(ckps)
    ax.set_xticklabels(["200", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(160, 2500)
    ax.set_xlabel("training update")
    ax.set_ylabel("closer to the main water at\n8 steps, thirst (tiles)")
    st.panel_label(ax, "d", x=-0.1)

    # e: across maps
    ax = fig.add_subplot(r2[1])
    MAPS = ("B", "s45", "u64")
    sub = em[em.step == 16]
    for i, m in enumerate(MAPS):
        for k, (measure, filled) in enumerate((("closer_home", True), ("outward", False))):
            v = sub[(sub["map"] == m) & (sub.measure == measure)].minus_noop.to_numpy()
            ebar(ax, i + 0.15 * (2 * k - 1), need_five(v, f"e_maps {m} {measure}"), st.MAP_COLOURS[m], "o", filled=filled)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax.set_xlim(-0.6, len(MAPS) - 0.4)
    ax.set_xlabel("map (update 2,000)")
    ax.set_ylabel("tiles at 16 steps, thirst\nminus unpatched")
    ax.legend(handles=key([("toward the main water", st.INK2, "o", "none", True),
                           ("outward", st.INK2, "o", "none", False)]), loc="lower left", **LEG)
    st.panel_label(ax, "e", x=-0.3)

    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
