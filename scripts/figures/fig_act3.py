"""Fig. 4 (Act 3): the body steers what the agent does with its memory.

    fig_act3.py --data <figdata/act3 from figdata_act3.py> --out <pdf>

Layout of 12 October, mirroring Figs 2-3: the trained structured-64 agents at 2,000 in the top row, the same patch over
training and across maps below, with retention. The design is in Fig. 1c and the Methods figure, so no schematic.
Patches by shade, marker and line style (thirst: dark circles, solid; satiety: dark, dashed, open; hunger: light
squares), maps by hue (as in Figs 2d-e and 3f), the food-patch control grey, means +- s.d. over five seeds, keys
inside, no titles.

  (a) observation patch (b until 15 Oct) at any moment with a remembered water out of view, held for 8 steps: per
      arm (satiety shown to thirsty agents, thirst and hunger shown to fed agents, and the food value set high for thirsty agents as the
      control, grey), the change in drinking and eating within the 8 patched steps against the noop replay of the same
      event (obs_patch.summarise drank_8/ate_8, per-step consumption run of 12 Oct); within 4 and 16 steps and where
      the agents go are in the supplement (b_obs.csv, b_move.csv);
  (b) pre-return (15 Oct; a until then): at every follow step, the share of events that have reached the main
      water (its cell among the four neighbours, where the agent drinks; first arrival, so agents that drink and leave do not pull it down) and that have drunk,
      patched against unpatched, thirst 12 steps before the turn, x from the agent's own turn in its unpatched run,
      the 16 patched steps shaded (prereturn.curves, a_arrival.csv; thirst 4 before, satiety and the distance curve of
      13 Oct in the supplement);
  (c) retention: the share of a perturbation of each memory kept over 8 steps at a low (needy) minus a high (sated)
      body level, mean +- s.d. of the paired difference, by memory and body variable, the main water first (as Figs 2b
      and 4a); the count of seed cells keeping more when needy is printed by figdata_act3.py (the nearest water, the
      true level and both levels in full: supplement);
  (d) across maps (15 Oct, b's measure): reached the main water by 4 steps after the turn, unpatched (open) and
      patched (filled) mean +- s.d., thirst 12 steps before the turn as in b, on structured 64 and the three
      neighbours (e_arrival_maps.csv); thirst 4 and satiety 4 before, closer at the turn, outward and the later steps
      (e_maps.csv): supplement;
  (e) retention of the 8-step path over training (15 Oct; wide, as Fig. 3d): water level, needy minus sated, on the
      four maps at updates 25-2,000, mean +- s.d. over seeds 1-3 (the main water and the other memories over training,
      the satiety patch over training: supplement).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

import style as st

DARK, LIGHT = st.BLUE_RAMP[4], st.BLUE_RAMP[2]
LEG = dict(frameon=False, fontsize=5.3, handlelength=2.2, labelspacing=0.25, borderaxespad=0.3)
LEAD_MARKER = {12: "o", 4: "^"}   # the supplement's pre-return panels (figS_act3.py)
MEMORIES = (("home_water", "main water"), ("nearest_foliage", "remembered foliage"),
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


ARRIVAL_MAPS = ("B", "s45", "u64", "u45")


def arrival_panel(ax, arr, lead, patch="thirst"):
    """The pre-return at every follow step (a_arrival.csv): reached the main water (solid) and drunk (dashed), patched
    (dark) and unpatched (light), x from the agent's own turn in its unpatched run, the 16 patched steps shaded."""
    sub = arr[arr.patch == f"water_{patch}_lead{lead}"]
    if sorted(sub.step.unique()) != list(range(1, 25)):
        raise SystemExit(f"a_arrival {patch} {lead}: steps {sorted(sub.step.unique())}, expected 1-24")
    ax.axvspan(1 - lead, 16 - lead, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    for arm, colour in (("noop", LIGHT), ("treated", DARK)):
        for measure, ls in (("reached", "-"), ("drank", "--")):
            g = sub[sub.arm == arm].groupby("step")[measure]
            v = g.apply(lambda x: need_five(x.to_numpy(), f"a_arrival {patch} {lead} {arm} {measure}") * 100)
            m = np.array([np.mean(x) for x in v]); sd = np.array([np.std(x, ddof=1) for x in v])
            xs = np.array(v.index) - lead
            ax.fill_between(xs, m - sd, m + sd, color=colour, alpha=0.25, lw=0)
            ax.plot(xs, m, color=colour, ls=ls, lw=1.1)
    ax.axvline(0, color=st.INK2, lw=0.6, ls=":", zorder=1)
    ax.set_xlim(1 - lead, 24 - lead)
    ax.set_xticks([-8, -4, 0, 4, 8, 12] if lead == 12 else [0, 4, 8, 12, 16, 20])
    ax.set_ylim(0, 100)


def map_pairs(ax, am, patch, lead, start=0.0, marker="o", offset=0.0, half=0.13, measure="reached"):
    """Across maps (e_arrival_maps.csv): reached the main water (or, measure "drank", drunk from any water; 17 Oct) by
    4 steps after the turn, unpatched (open) and patched (filled) side by side per map from x = start, mean +- s.d.
    over five seeds, maps by hue."""
    for i, m in enumerate(ARRIVAL_MAPS):
        v = am[(am.patch == patch) & (am.lead == lead) & (am.step == lead + 4) & (am["map"] == m)
               & (am.measure == measure)]
        for dx, col, filled in ((-half, "noop", False), (half, "treated", True)):
            x = need_five(v[col].to_numpy() * 100, f"e_arrival_maps {m} {patch} {lead} {measure} {col}")
            ebar(ax, start + i + offset + dx, x, st.MAP_COLOURS[m], marker, filled)


def paired_maps(ax, am, patch, lead, marker="o", offset=0.0, half=0.13):
    """One block of map_pairs, reached the main water, with its axis (the supplement's 4-before panel)."""
    map_pairs(ax, am, patch, lead, marker=marker, offset=offset, half=half)
    ax.set_xticks(range(len(ARRIVAL_MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in ARRIVAL_MAPS])
    ax.set_xlim(-0.6, len(ARRIVAL_MAPS) - 0.4)
    ax.set_ylim(0, 70)
    ax.set_xlabel("map type")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, arr, r, am, rt = (read(x) for x in ("b_obs.csv", "a_arrival.csv", "e_retention.csv", "e_arrival_maps.csv",
                                            "f_retention_training.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    # two row grids (18 Oct): the bottom row starts further right, room for d's memory labels left of its axis
    row_top = fig.add_gridspec(1, 1, left=0.075, right=0.975, top=0.95, bottom=0.61)[0]
    row_bottom = fig.add_gridspec(1, 1, left=0.155, right=0.975, top=0.44, bottom=0.1)[0]
    # 18 Oct: one row per experiment - the patch on top (a observation patch, b pre-return, c pre-return across map
    # types, next to b), retention below (d per memory, e over training, wide)
    r1 = row_top.subgridspec(1, 3, wspace=0.62, width_ratios=[0.95, 1.05, 1])
    r2 = row_bottom.subgridspec(1, 2, wspace=0.3, width_ratios=[1, 1.6])
    key = lambda items: [Line2D([], [], color=c_, ls=l_, lw=1.1 if l_ != "none" else 0, marker=m_, ms=2.6,
                                mfc=c_ if f_ else "white", mec=c_, label=n_) for n_, c_, m_, l_, f_ in items]

    # b (a until 15 Oct): pre-return, every follow step - the share of events that have reached the main water (solid) and
    # that have drunk (dashed), patched (dark) and unpatched (light), thirst 12 steps before the agent's own turn (the
    # 4-before half moved to the supplement on 15 Oct: same pattern); x from that turn, the 16 patched steps shaded, 8
    # after release. First passage, so agents that drink and leave do not pull the curve down
    ax = fig.add_subplot(r1[1])
    arrival_panel(ax, arr, 12)
    ax.set_ylabel("share of events (%)")
    ax.set_xlabel("steps from the unpatched turn")
    ax.legend(handles=key([("drank (any water)", st.INK2, "", "--", True), ("reached main water", st.INK2, "", "-", True),
                           ("patched", DARK, "", "-", True), ("unpatched", LIGHT, "", "-", True)]),
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0,
              **{**LEG, "handlelength": 1.8})   # above the panel: every corner inside holds a curve; line styles left, colours right, each in the order the curves stack
    st.panel_label(ax, "b")

    # a (b until 15 Oct): the observation patch at any moment, one column per arm: change in drinking (dark circles) and eating (light
    # squares) against the noop replay of the same event, in points; the food value set high for thirsty agents is the
    # control (grey); within the 8 patched steps (drank_8, ate_8: per-step consumption, 13 Oct)
    ax = fig.add_subplot(r1[0])
    ARMS = (("thirsty\n→ sated", "obs_thirsty_shown95", "thirsty", "treated", None),   # true need, then the need shown
            ("sated\n→ thirsty", "obs_fed_shown10", "fed", "treated", None),
            ("sated\n→ hungry", "obs_fed_shown10", "fed", "food", None),
            ("control", "obs_thirsty_shown95", "thirsty", "food", st.CONTROL))   # thirsty shown food 95 (already >= 70)
    for i, (_, patch, need, arm, grey) in enumerate(ARMS):
        for k, (metric, col, mk) in enumerate((("drank_8", DARK, "o"), ("ate_8", LIGHT, "s"))):
            v = b[(b.patch == patch) & (b.need == need) & (b.metric == metric) & (b.contrast == f"{arm} - noop")]
            ebar(ax, i + 0.13 * (2 * k - 1), need_five(v.value.to_numpy() * 100, f"b_obs {patch} {arm} {metric}"),
                 grey or col, mk)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([a[0] for a in ARMS], fontsize=5.6)   # four two-line labels in a narrow panel
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_ylabel("change in consumption (points)")
    ax.legend(handles=key([("drinking", DARK, "o", "none", True), ("eating", LIGHT, "s", "none", True)]),
              loc="lower right", **LEG)
    st.panel_label(ax, "a")

    # d (c until 18 Oct): retention by body variable and memory - the share of a perturbation surviving 8 steps at the
    # low (needy) minus the high (sated) body level, paired within seed, mean +- s.d. over seeds; rows per memory and body
    ax = fig.add_subplot(r2[0])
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
    ax.legend(handles=key([("thirst", DARK, "o", "none", True), ("hunger", LIGHT, "s", "none", True)]),
              loc="lower right", **LEG)
    st.panel_label(ax, "d", x=-0.45)

    # c (d until 18 Oct; 17 Oct: both of b's measures): across map types, next to b, by 4 steps after the agent's own turn, the share that has
    # reached the main water (circles, left pair) and that has drunk from any water (diamonds, right pair), unpatched
    # (open) and patched (filled), thirst 12 steps before the turn as in b; the unpatched share is what the patch acts
    # on. Side by side per map so the two measures compare within a map (grouping by measure lost that, 17 Oct).
    # Thirst 4 and satiety 4 before, and closer at the turn and outward: supplement
    ax = fig.add_subplot(r1[2])
    for measure, marker, dx in (("reached", "o", -0.2), ("drank", "D", 0.2)):
        map_pairs(ax, am, "thirst", 12, marker=marker, offset=dx, half=0.08, measure=measure)
    ax.set_xticks(range(len(ARRIVAL_MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in ARRIVAL_MAPS])
    ax.set_xlim(-0.6, len(ARRIVAL_MAPS) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("map type")
    ax.set_ylabel("share at 4 steps after the turn (%)", labelpad=2)
    # measure and arm keys apart, each shown with two markers (23 Nov): a measure in both fills, an arm in both shapes,
    # so no single symbol stands for both (a lone open circle read as 'reached' and 'unpatched', 16 Nov); "drank (any
    # water)" as in b, since the diamonds are not drinks at the main water
    mk = lambda m_, f_: key([("", st.INK2, m_, "none", f_)])[0]
    pairs = [((mk("o", False), mk("o", True)), "reached main water"), ((mk("D", False), mk("D", True)), "drank (any water)"),
             ((mk("o", False), mk("D", False)), "unpatched"), ((mk("o", True), mk("D", True)), "patched")]
    ax.legend([h for h, _ in pairs], [n for _, n in pairs], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, **LEG)   # above, as b's
    st.panel_label(ax, "c")

    # e (15 Oct): retention of the 8-step path over training (the trace of Acts 1-2), water level, needy minus sated, one
    # line per map (hue, as in Fig. 2d), mean +- s.d. over seeds 1-3, the band and dots of Fig. 2d; wide, as Fig. 3d. The
    # main water over training (e until 15 Oct, with this as f) is in the supplement's retention-over-training figure
    RT_MAPS, RT_CKPS = ("B", "s45", "u64", "u45"), [25, 50, 100, 200, 400, 500, 750, 1000, 2000]
    ax = fig.add_subplot(r2[1])
    sub = rt[(rt.body == "water") & (rt.target == "past_offset_8")]
    for m in RT_MAPS:
        g = sub[sub["map"] == m]
        if sorted(set(g.ckp)) != RT_CKPS or (g.groupby("ckp").seed.nunique() != 3).any():
            raise SystemExit(f"f_retention_training {m} past_offset_8: expected seeds 1-3 at {RT_CKPS}")
        diff = (g.gain_low - g.gain_high).groupby(g.ckp)
        mu, sd = diff.mean(), diff.std(ddof=1)
        ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=st.MAP_COLOURS[m], alpha=0.15, lw=0)
        ax.plot(mu.index, mu.values, color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, mew=0)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400, 1000, 2000])
    ax.set_xticklabels(["25", "50", "100", "200", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(20, 2300)
    ax.set_xlabel("training update")
    ax.set_ylabel("path kept, needy − sated")
    ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, label=st.MAP_SHORT[m])
                       for m in RT_MAPS], loc="upper left", **LEG)
    st.panel_label(ax, "e", x=-0.11)

    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
