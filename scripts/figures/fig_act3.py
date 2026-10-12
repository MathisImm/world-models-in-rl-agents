"""Fig. 4 (Act 3): the body steers what the agent does with its memory.

    fig_act3.py --data <figdata/act3 from figdata_act3.py> --out <pdf>

Layout of 12 October, mirroring Figs 2-3: the trained structured-64 agents at 2,000 in the top row, the same patch over
training and across maps below, with retention. The design is in Fig. 1c and the Methods figure, so no schematic.
Patches by shade, marker and line style (thirst: dark circles, solid; satiety: dark, dashed, open; hunger: light
squares), maps by hue (as in Figs 2d-e and 3f), the food-patch control grey, means +- s.d. over five seeds, keys
inside, no titles.

  (a) pre-return: how much closer to the main water than in the agent's own unpatched run, by step from the turn
      home in that run, for thirst and satiety patched from 4 steps before the turn (triangles, as e's lead 4), each
      over the 16 steps it is held (prereturn.summarise; thirst 12 steps before, and satiety 12 before for seed 1, in
      the supplement);
  (b) observation patch at any moment with a remembered water out of view, held for 8 steps: per arm (satiety shown to
      thirsty agents, thirst and hunger shown to fed agents, and the food value set high for thirsty agents as the
      control, grey), the change in drinking and eating against the noop replay of the same event (obs_patch.summarise);
      where the agents go is in the supplement (b_move.csv, patch_destination.table);
  (c) retention: the share of a perturbation of each memory kept over 8 steps at a low (needy) minus a high (sated)
      body level, mean +- s.d. of the paired difference, by memory and body variable; 38 of 40 seed cells keep more
      when needy (the true level and both levels in full: supplement);
  (d) over training: thirst before the turn, closer to the main water at 8 steps, at updates 200, 400, 1,000, 2,000;
  (e) across maps: thirst 12 and 4 steps before the turn (circles, triangles), closer to the main water at
      the turn, on structured 64 and the neighbours (design A); outward, and both measures 4 steps after the turn
      (e_maps.csv): supplement.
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
TURN_STEP = {"water_thirst_lead12": 12, "water_thirst_lead4": 4, "water_satiety_lead4": 4}   # the patch's lead before the agent's own turn
LEAD_MARKER = {12: "o", 4: "^"}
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
    b, c, r, dt, em = (read(x) for x in ("b_obs.csv", "c_prereturn.csv", "e_retention.csv", "d_training.csv",
                                          "e_maps.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.5, left=0.075, right=0.985, top=0.95, bottom=0.1)
    r1 = outer[0].subgridspec(1, 3, wspace=0.62, width_ratios=[1, 0.95, 1])
    key = lambda items: [Line2D([], [], color=c_, ls=l_, lw=1.1 if l_ != "none" else 0, marker=m_, ms=2.6,
                                mfc=c_ if f_ else "white", mec=c_, label=n_) for n_, c_, m_, l_, f_ in items]

    # a: pre-return, closer to the main water than the unpatched run, by step from the agent's own turn in that run;
    # thirst and satiety patched at the same step, 4 before the turn (triangles, e's marker for that lead), each curve
    # spanning the 16 held steps; thirst 12 before (e and the supplement) and satiety 12 before (seed 1) are not drawn
    ax = fig.add_subplot(r1[0])
    for patch, name, ls, filled in (("water_thirst_lead4", "thirst", "-", True),
                                    ("water_satiety_lead4", "satiety", "--", False)):
        sub = c[(c.patch == patch) & (c.arm == "treated") & c.measure.str.startswith("closer_")]
        sub = sub.assign(step=sub.measure.str.replace("closer_", "").astype(int))
        sub = sub[sub.step <= 16]
        lead = TURN_STEP[patch]   # the agent's own turn in its unpatched run, steps after the patch starts
        if lead not in set(sub.step):
            raise SystemExit(f"c_prereturn {patch}: no step {lead}")
        groups = {k_ - lead: need_five(g.minus_noop.to_numpy(), f"c_prereturn {patch} step {k_}")
                  for k_, g in sub.groupby("step")}
        line(ax, sorted(groups), groups, DARK, LEAD_MARKER[lead], ls=ls, filled=filled, label=name)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.axvline(0, color=st.INK2, lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("steps from the turn home in the unpatched run")
    ax.set_ylabel("closer to the main water (tiles)")
    ax.set_xticks([-4, 0, 4, 8, 12])
    ax.set_xlim(-4.8, 12.8)
    ax.set_ylim(-1.6, 3.6)
    ax.legend(handles=key([("thirst", DARK, "^", "-", True), ("satiety", DARK, "^", "--", False)]),
              loc="upper right", **LEG)
    st.panel_label(ax, "a")

    # b: the observation patch at any moment, one column per arm: change in drinking (dark circles) and eating (light
    # squares) against the noop replay of the same event, in points; the food value set high for thirsty agents is the
    # control (grey). Over the 16 followed steps until the per-step consumption run lands, then within the patch
    ax = fig.add_subplot(r1[1])
    ARMS = (("satiety\nto thirsty", "obs_thirsty_shown95", "thirsty", "treated", None),
            ("thirst\nto fed", "obs_fed_shown10", "fed", "treated", None),
            ("hunger\nto fed", "obs_fed_shown10", "fed", "food", None),
            ("control", "obs_thirsty_shown95", "thirsty", "food", st.CONTROL))
    for i, (_, patch, need, arm, grey) in enumerate(ARMS):
        for k, (metric, col, mk) in enumerate((("drank", DARK, "o"), ("ate", LIGHT, "s"))):
            v = b[(b.patch == patch) & (b.need == need) & (b.metric == metric) & (b.contrast == f"{arm} - noop")]
            ebar(ax, i + 0.13 * (2 * k - 1), need_five(v.value.to_numpy() * 100, f"b_obs {patch} {arm} {metric}"),
                 grey or col, mk)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([a[0] for a in ARMS])
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_ylabel("change in consumption (points)")
    ax.legend(handles=key([("drinking", DARK, "o", "none", True), ("eating", LIGHT, "s", "none", True)]),
              loc="lower right", **LEG)
    st.panel_label(ax, "b")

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
    ax.grid(False, axis="y")   # one band per memory: separators between the water-food pairs, not through them
    for m in range(1, len(MEMORIES)):
        ax.axhline(2 * m - 0.5, color=st.GRID, lw=0.4, zorder=0)
    ax.set_ylim(len(rows) - 0.5, -0.5)   # top row first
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

    # e: across maps, thirst patched 12 and 4 steps before the turn (markers as in a), closer to the main water at the
    # turn (a's peak); outward and the read 4 steps after the turn go to the supplement
    ax = fig.add_subplot(r2[1])
    MAPS = ("B", "s45", "u64")
    for i, m in enumerate(MAPS):
        for k, lead in enumerate((12, 4)):
            v = em[(em.lead == lead) & (em.step == lead) & (em["map"] == m) & (em.measure == "closer_home")]
            ebar(ax, i + 0.15 * (2 * k - 1), need_five(v.minus_noop.to_numpy(), f"e_maps {m} lead {lead}"),
                 st.MAP_COLOURS[m], LEAD_MARKER[lead])
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax.set_xlim(-0.6, len(MAPS) - 0.4)
    ax.set_xlabel("map (update 2,000)")
    ax.set_ylabel("closer to the main water\nat the turn, thirst (tiles)")
    ax.legend(handles=key([("12 before", st.INK2, "o", "none", True), ("4 before", st.INK2, "^", "none", True)]),
              loc="upper right", **LEG)
    st.panel_label(ax, "e", x=-0.3)

    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
