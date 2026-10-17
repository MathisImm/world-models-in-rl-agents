"""Supplementary figures for Act 3: what left Fig. 4, in full (13 October; the supplement shows every series cut from
a main figure).

    figS_act3.py --data <figdata/act3 from figdata_act3.py> --out <pdf> --out-training <pdf>

Drawn from the same figure data as Fig. 4 (figdata_act3.py), in its style (thirst dark and solid, satiety dashed and
open, leads by marker, maps by hue, mean +- s.d. over seeds).

--out, structured 64 at 2,000 and the neighbours:
  (a) pre-return: closer to the main water by step from the turn, thirst 12 (circles) and 4 steps before (triangles)
      and satiety 4 before (dashed), each from its patch start (c_prereturn.csv; Fig. 4a until 15 Oct);
  (b) pre-return consumption: drinking and eating in the 24 followed steps, treated minus noop, per variant;
  (c, d) the observation patch at any moment: change in drinking (c) and eating (d) within 4, 8 and 16 steps of the
      patch start, per arm (b_obs.csv; Fig. 4b draws 8);
  (e) where the observation patch sends the agent at 16 steps: outward, closer to the remembered water that made the
      event eligible, closer to the main water, per arm (b_move.csv);
  (f, g) across maps, thirst 12 and 4 steps before the turn: outward (f) and closer to the main water (g), at the turn
      and 4 steps after it (e_maps.csv; Fig. 4d drew g at the turn until 15 Oct, now arrival at the main water);
  (h) retention per seed: needy minus sated share kept over 8 steps for every memory, the nearest water included, and
      both body variables (e_retention.csv; Fig. 4c draws the mean over seeds).
--out-steps (14 Oct): the per-step reads (Fig. 4a's events with per-step consumption, thirst written into c) and the
observation patch over training on the four maps (steps_figure).
--out-training, retention over training on the four maps (f_retention_training.csv): every memory and both body
variables, needy minus sated, seeds 1-3 (Fig. 4f/g draw the main water and the 8-step path for the water level).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import style as st
from fig_act3 import DARK, LEAD_MARKER, LEG, LIGHT, arrival_panel, ebar, need_five, paired_maps

VARIANTS = (("water_thirst_lead12", "thirst, 12 before", 12, "-", True),
            ("water_thirst_lead4", "thirst, 4 before", 4, "-", True),
            ("water_satiety_lead4", "satiety, 4 before", 4, "--", False))
ARMS = (("sated\n(thirsty)", "obs_thirsty_shown95", "thirsty", "treated", None),   # state shown (true state)
        ("thirsty\n(sated)", "obs_fed_shown10", "fed", "treated", None),
        ("hungry\n(sated)", "obs_fed_shown10", "fed", "food", None),
        ("control\n(thirsty)", "obs_thirsty_shown95", "thirsty", "food", st.CONTROL))
WINDOWS = ((4, st.BLUE_RAMP[1]), (8, st.BLUE_RAMP[3]), (16, st.BLUE_RAMP[4]))
MEMORIES = (("home_water", "main water"), ("nearest_water", "nearest water"), ("nearest_foliage", "remembered foliage"),
            ("past_offset_8", "8-step path"), ("position", "position"))
MAPS3 = ("B", "s45", "u64", "u45")   # u45 since 14 Oct
TRAIN_MAPS = ("B", "s45", "u64", "u45")
TRAIN_CKPS = [25, 50, 100, 200, 400, 1000, 2000]
# diverging: needy keeps more (blue) against sated keeps more (red), a grey midpoint
DIVERGING = LinearSegmentedColormap.from_list("needy_sated", [st.MAP_COLOURS["u64"], "#ecebe6", st.BLUE_RAMP[3]])


def by_arm(ax, values, ylabel):
    """values: {(arm index, window): five seed values in points}; windows light to dark."""
    for (i, k), v in values.items():
        j = [w for w, _ in WINDOWS].index(k)
        col = dict(WINDOWS)[k] if ARMS[i][4] is None else st.CONTROL
        ebar(ax, i + 0.16 * (j - 1), v, col, "o")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([a[0] for a in ARMS], fontsize=5.6)
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("state shown (true state)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-training", required=True)
    ap.add_argument("--out-steps", required=True, help="the per-step reads and the observation patch over training")
    ap.add_argument("--textdata", required=True, help="paper_results/textdata (body_c_steps.csv, from textdata.py)")
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    c, b, mv, em, r, rt = (read(x) for x in ("c_prereturn.csv", "b_obs.csv", "b_move.csv", "e_maps.csv",
                                             "e_retention.csv", "f_retention_training.csv"))
    key = lambda items: [Line2D([], [], color=c_, ls=l_, lw=1.1 if l_ != "none" else 0, marker=m_, ms=2.6,
                                mfc=c_ if f_ else "white", mec=c_, label=n_) for n_, c_, m_, l_, f_ in items]

    fig = plt.figure(figsize=(st.DOUBLE, 118 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.55, left=0.085, right=0.965, top=0.95, bottom=0.1)
    r1 = outer[0].subgridspec(1, 4, wspace=0.5, width_ratios=[1.25, 0.8, 1, 1])

    # a: pre-return, the three variants from each one's patch start, to the end of the 24 followed steps
    ax = fig.add_subplot(r1[0])
    for patch, name, lead, ls, filled in VARIANTS:
        sub = c[(c.patch == patch) & (c.arm == "treated") & c.measure.str.startswith("closer_")]
        sub = sub.assign(step=sub.measure.str.replace("closer_", "").astype(int))
        groups = {k_ - lead: need_five(g.minus_noop.to_numpy(), f"c_prereturn {patch} {k_}") for k_, g in sub.groupby("step")}
        xs = [-lead] + sorted(groups)
        m = [0.0] + [np.mean(groups[x]) for x in sorted(groups)]
        sd = [np.nan] + [np.std(groups[x], ddof=1) for x in sorted(groups)]
        ax.errorbar(xs, m, yerr=sd, color=DARK, ls=ls, lw=1.0, marker=LEAD_MARKER[lead], ms=2.2, elinewidth=0.6,
                    capsize=1.0, capthick=0.6, mfc=DARK if filled else "white", mec=DARK)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.axvline(0, color=st.INK2, lw=0.6, ls=":", zorder=1)
    ax.set_xticks([-12, -4, 0, 4, 12, 20])
    ax.set_xlabel("steps from the turn home in the unpatched run")
    ax.set_ylabel("closer to the main water (tiles)")
    ax.legend(handles=key([(n, DARK, LEAD_MARKER[ld], ls, f) for _, n, ld, ls, f in VARIANTS]), loc="upper left",
              **{**LEG, "frameon": True, "facecolor": st.SURFACE, "edgecolor": "none", "framealpha": 1})   # masks the turn line
    ax.set_ylim(-3.2, 6.0)   # room for the key above the curves
    st.panel_label(ax, "a", x=-0.22)

    # b: pre-return consumption over the followed steps, treated minus noop, per variant
    ax = fig.add_subplot(r1[1])
    for i, (patch, _, lead, _, filled) in enumerate(VARIANTS):
        for k, (metric, col) in enumerate((("drank", DARK), ("ate", LIGHT))):
            v = c[(c.patch == patch) & (c.arm == "treated") & (c.measure == metric)].minus_noop.to_numpy() * 100
            ebar(ax, i + 0.16 * (2 * k - 1), need_five(v, f"c_prereturn {patch} {metric}"), col,
                 "o" if metric == "drank" else "s", filled)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(VARIANTS)))
    ax.set_xticklabels(["thirst\n12", "thirst\n4", "satiety\n4"], fontsize=5.6)
    ax.set_xlim(-0.5, len(VARIANTS) - 0.5)
    ax.set_xlabel("steps before the turn")
    ax.set_ylabel("change in consumption (points)")
    ax.legend(handles=key([("drinking", DARK, "o", "none", True), ("eating", LIGHT, "s", "none", True)]),
              loc="upper right", **LEG)
    st.panel_label(ax, "b")

    # c, d: the observation patch at any moment, within 4, 8 and 16 steps of the patch start
    for metric, letter, slot, ylabel in (("drank", "c", 2, "change in drinking (points)"),
                                         ("ate", "d", 3, "change in eating (points)")):
        ax = fig.add_subplot(r1[slot])
        values = {}
        for i, (_, patch, need, arm, _) in enumerate(ARMS):
            for k, _ in WINDOWS:
                v = b[(b.patch == patch) & (b.need == need) & (b.metric == f"{metric}_{k}") & (b.contrast == f"{arm} - noop")]
                values[(i, k)] = need_five(v.value.to_numpy() * 100, f"b_obs {patch} {arm} {metric}_{k}")
        by_arm(ax, values, ylabel)
        if letter == "c":
            ax.legend(handles=key([(f"within {k} steps", col, "o", "none", True) for k, col in WINDOWS]),
                      loc="lower right", **LEG)
        st.panel_label(ax, letter)

    r2 = outer[1].subgridspec(1, 4, wspace=0.55, width_ratios=[1.1, 0.85, 0.85, 1.5])
    # e: where the observation patch sends the agent, 16 steps after the patch starts (8 after release)
    ax = fig.add_subplot(r2[0])
    MEAS = (("outward", "outward", "s"), ("closer_own", "closer to the\nremembered water", "o"),
            ("closer_home", "closer to the\nmain water", "^"))
    for i, (_, patch, need, arm, grey) in enumerate(ARMS):
        for j, (meas, _, mk) in enumerate(MEAS):
            v = mv[(mv.patch == patch) & (mv.need == need) & (mv.arm == arm) & (mv.measure == meas) & (mv.step == 16)]
            ebar(ax, i + 0.18 * (j - 1), need_five(v.minus_noop.to_numpy(), f"b_move {patch} {arm} {meas}"),
                 grey or DARK, mk)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([a[0] for a in ARMS], fontsize=5.6)
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_ylabel("tiles at 16 steps, patched − noop")
    ax.set_xlabel("state shown (true state)")
    ax.set_ylim(-2.3, 2.9)
    ax.legend(handles=key([(n.replace("\n", " "), st.INK2, mk, "none", True) for _, n, mk in MEAS]), loc="upper left",
              **LEG)
    st.panel_label(ax, "e", x=-0.25)

    # f, g: across maps, thirst 12 and 4 steps before the turn, at the turn (filled) and 4 steps after it (open)
    for slot, (meas, ylabel, letter) in enumerate((("outward", "outward (tiles)", "f"),
                                                    ("closer_home", "closer to the main water (tiles)", "g"))):
        ax = fig.add_subplot(r2[1 + slot])
        for i, m in enumerate(MAPS3):
            for k, lead in enumerate((12, 4)):
                for when, filled in ((0, True), (4, False)):
                    v = em[(em.lead == lead) & (em.step == lead + when) & (em["map"] == m) & (em.measure == meas)]
                    ebar(ax, i + 0.3 * (k - 0.5) + (0.07 if when else -0.07),
                         need_five(v.minus_noop.to_numpy(), f"e_maps {m} {lead} {meas} +{when}"), st.MAP_COLOURS[m],
                         LEAD_MARKER[lead], filled)
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_xticks(range(len(MAPS3)))
        ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS3])
        ax.set_xlim(-0.6, len(MAPS3) - 0.4)
        ax.set_xlabel("map (update 2,000)")
        ax.set_ylabel(ylabel)
        if letter == "f":
            ax.set_ylim(-2.3, 4.6)
            ax.legend(handles=key([("12 before", st.INK2, "o", "none", True), ("at turn", st.INK2, "s", "none", True),
                                   ("4 before", st.INK2, "^", "none", True),
                                   ("4 after", st.INK2, "s", "none", False)]), loc="upper left", ncol=2,
                      columnspacing=0.6, **LEG)
        st.panel_label(ax, letter, x=-0.3)

    # h: retention per seed - needy minus sated share kept over 8 steps, every memory and body variable
    ax = fig.add_subplot(r2[3])
    grid = np.full((len(MEMORIES), 10), np.nan)   # columns: seeds 1-5 at the water level, then at the food level
    for i, (t, _) in enumerate(MEMORIES):
        for b_, body in enumerate(("water", "food")):
            g = r[(r.target == t) & (r.body == body)].set_index("seed").sort_index()
            if list(g.index) != [1, 2, 3, 4, 5]:
                raise SystemExit(f"e_retention {t} {body}: expected seeds 1-5")
            grid[i, 5 * b_:5 * b_ + 5] = (g.gain_low - g.gain_high).to_numpy()
    lim = np.nanmax(np.abs(grid))
    im = ax.imshow(grid, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(10):
            ax.text(j, i, f"{grid[i, j]:.2f}".replace("0.", ".").replace("-", "−"), ha="center", va="center",
                    fontsize=4.3, color=st.INK if abs(grid[i, j]) < 0.6 * lim else "white")
    ax.axvline(4.5, color=st.SURFACE, lw=2)
    ax.set_xticks(range(10))
    ax.set_xticklabels([str(s_) for s_ in range(1, 6)] * 2)
    ax.set_xlabel("seed")
    for x_, name in ((2, "water level"), (7, "food level")):
        ax.text(x_, -0.75, name, ha="center", va="bottom", fontsize=5.8, color=st.INK2)
    ax.set_yticks(range(len(MEMORIES)))
    ax.set_yticklabels([n.replace("remembered ", "") for _, n in MEMORIES], fontsize=5.6)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=5.4, length=0)
    cb.outline.set_visible(False)
    cb.set_label("kept over 8 steps, needy − sated", fontsize=5.6)
    st.panel_label(ax, "h", x=-0.42, y=1.12)
    st.save(fig, args.out)
    print(f"wrote {args.out}")

    # retention over training: every memory (rows) and body variable (columns), one line per map
    fig = plt.figure(figsize=(st.DOUBLE, 112 * st.MM))
    gs = fig.add_gridspec(2, len(MEMORIES), hspace=0.3, wspace=0.18, left=0.08, right=0.985, top=0.93, bottom=0.1)
    first = None
    for col, (t, name) in enumerate(MEMORIES):
        for row, body in enumerate(("water", "food")):
            ax = fig.add_subplot(gs[row, col], sharey=first)
            first = first or ax
            sub = rt[(rt.target == t) & (rt.body == body)]
            for m in TRAIN_MAPS:
                g = sub[sub["map"] == m]
                if sorted(set(g.ckp)) != TRAIN_CKPS or (g.groupby("ckp").seed.nunique() != 3).any():
                    raise SystemExit(f"f_retention_training {m} {t} {body}: expected seeds 1-3 at {TRAIN_CKPS}")
                diff = (g.gain_low - g.gain_high).groupby(g.ckp)
                mu, sd = diff.mean(), diff.std(ddof=1)
                ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=st.MAP_COLOURS[m], alpha=0.13, lw=0)
                ax.plot(mu.index, mu.values, color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, mew=0)
            ax.axhline(0, color=st.AXIS, lw=0.6)
            ax.set_xscale("log")
            ax.set_xticks([25, 100, 2000])
            ax.set_xticklabels(["25", "100", "2,000"])
            ax.minorticks_off()
            ax.set_xlim(20, 2300)
            if row == 0:
                ax.set_title(name, fontsize=6.5, color=st.INK)
            if col == 0:
                ax.set_ylabel(f"{body} level\nkept over 8 steps, needy − sated")
            else:
                ax.tick_params(axis="y", labelleft=False)
            if row == 1:
                ax.set_xlabel("training update")
    first.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, label=st.MAP_SHORT[m])
                          for m in TRAIN_MAPS], loc="upper left", **LEG)
    st.save(fig, args.out_training)
    print(f"wrote {args.out_training}")
    steps_figure(args, key)


def steps_figure(args, key):
    """--out-steps (14 Oct): the per-step reads and the observation patch over training.

    (a-c) Fig. 4a's events rerun with per-step consumption (a_consumption.csv): closer to the main water (a), and
          drinking (b) and eating (c) within the first k steps of the patch, treated minus noop, thirst 12 (circles)
          and 4 steps before the turn (triangles); the short ticks mark the turn in the unpatched run;
    (d)   thirst written into c of fed agents (textdata body_c_steps.csv): drinking and eating within 4, 8 and 16
          steps, the largest dose and the blind write of the same size against sigma 0, per seed;
    (e-h) the observation patch over training on the four maps, seeds 1-3 (e_obs_training.csv): satiety shown to
          thirsty agents, drinking (e; Fig. 4e until 15 Oct); thirst shown to sated agents, drinking (f); hunger shown
          to sated agents, eating (g); the control, the food value set high for thirsty agents, drinking (h); within
          the 8 patched steps;
    (i)   thirst 12 steps before the turn over training on structured 64, closer to the main water at 8 steps (Fig. 4e
          until 14 Oct; d_training.csv);
    (j)   the pre-return at every follow step with thirst patched 4 steps before the turn, as Fig. 4b (a_arrival.csv;
          Fig. 4b's right half until 15 Oct);
    (k)   the same with satiety patched 4 steps before the turn (17 Oct, prereturn_consumption_satiety_faddb0c);
    (l)   across maps, reached the main water by 4 steps after the turn, unpatched (open) and patched (filled), thirst
          (triangles up) and satiety (triangles down) patched 4 steps before the turn (e_arrival_maps.csv; Fig. 4d
          until 15 Oct, which now draws thirst 12 before)."""
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    ac, ot, dt = read("a_consumption.csv"), read("e_obs_training.csv"), read("d_training.csv")
    arr, am = read("a_arrival.csv"), read("e_arrival_maps.csv")
    bc = pd.read_csv(os.path.join(args.textdata, "body_c_steps.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 165 * st.MM))
    outer = fig.add_gridspec(3, 1, hspace=0.55, left=0.075, right=0.985, top=0.96, bottom=0.07)
    r1 = outer[0].subgridspec(1, 4, wspace=0.5)
    ks = [1, 2, 4, 6, 8, 12, 16, 24]
    for slot, (prefix, ylabel, scale, letter) in enumerate((("closer_", "closer to the main water (tiles)", 1, "a"),
                                                            ("drank_", "change in drinking within\nk steps (points)", 100, "b"),
                                                            ("ate_", "change in eating within\nk steps (points)", 100, "c"))):
        ax = fig.add_subplot(r1[slot])
        for name, lead in (("water_thirst_lead12", 12), ("water_thirst_lead4", 4)):
            sub = ac[(ac.patch == name) & (ac.arm == "treated") & ac.measure.isin([f"{prefix}{k}" for k in ks])]
            groups = {k: need_five(sub[sub.measure == f"{prefix}{k}"].minus_noop.to_numpy() * scale,
                                   f"a_consumption {name} {prefix}{k}") for k in ks}
            m = [np.mean(groups[k]) for k in ks]
            sd = [np.std(groups[k], ddof=1) for k in ks]
            ax.errorbar(ks, m, yerr=sd, color=DARK, lw=1.1, marker=LEAD_MARKER[lead], ms=2.4, elinewidth=0.7,
                        capsize=1.2, capthick=0.7)
        ax.axhline(0, color=st.AXIS, lw=0.6)
        lo, hi = ax.get_ylim()
        for lead in (4, 12):   # the turn in the unpatched run
            ax.plot([lead, lead], [lo, lo + 0.08 * (hi - lo)], color=st.INK2, lw=0.6, ls=":")
        ax.set_ylim(lo, hi)
        ax.set_xticks([1, 4, 8, 12, 16, 24])
        ax.set_xlabel("steps after the patch starts")
        ax.set_ylabel(ylabel)
        if letter == "a":
            ax.legend(handles=key([("thirst, 12 before", DARK, "o", "-", True), ("thirst, 4 before", DARK, "^", "-", True)]),
                      loc="upper right", **LEG)
        st.panel_label(ax, letter)

    ax = fig.add_subplot(r1[3])
    for j, (metric, col, mk) in enumerate((("drank_within", DARK, "o"), ("ate_within", LIGHT, "s"))):
        for i, k in enumerate((4, 8, 16)):
            for arm, fill, dx in (("sigma_2p4 - sigma_0", True, -0.09), ("blind - sigma_0", False, 0.09)):
                v = bc[(bc.metric == metric) & (bc.step == k) & (bc.arm == arm)].sort_values("seed").value.to_numpy()
                ebar(ax, i + dx + 0.3 * (j - 0.5), need_five(v * 100, f"body_c_steps {metric} {k} {arm}"),
                     col if fill else st.CONTROL, mk, fill)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["4", "8", "16"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_xlabel("within k steps of the write")
    ax.set_ylabel("change against no write (points)")
    ax.set_ylim(-24, 8)   # room for the key below the points
    ax.legend(handles=key([("drinking, thirst in c", DARK, "o", "none", True), ("eating, thirst in c", LIGHT, "s", "none", True),
                           ("blind write", st.CONTROL, "o", "none", False)]), loc="lower left", **LEG)
    st.panel_label(ax, "d")

    r2 = outer[1].subgridspec(1, 5, wspace=0.62)   # five since 15 Oct: satiety shown to thirsty agents (Fig. 4e until then)
    for slot, (patch, need, contrast, metric, ylabel, letter) in enumerate((
            ("obs_thirsty_shown95", "thirsty", "treated - noop", "drank_8", "drinking, thirsty shown\nsated (points)", "e"),
            ("obs_fed_shown10", "fed", "treated - noop", "drank_8", "drinking, sated shown\nthirst (points)", "f"),
            ("obs_fed_shown10", "fed", "food - noop", "ate_8", "eating, sated shown\nhunger (points)", "g"),
            ("obs_thirsty_shown95", "thirsty", "food - noop", "drank_8", "drinking, control\n(points)", "h"))):
        ax = fig.add_subplot(r2[slot])
        sub = ot[(ot.patch == patch) & (ot.need == need) & (ot.contrast == contrast) & (ot.metric == metric)]
        for m in TRAIN_MAPS:
            g = sub[sub["map"] == m]
            if sorted(set(g.ckp)) != TRAIN_CKPS or (g.groupby("ckp").seed.nunique() != 3).any() or g.value.isna().any():
                raise SystemExit(f"e_obs_training {patch} {contrast} {m}: expected seeds 1-3 at {TRAIN_CKPS}")
            mu, sd = g.groupby("ckp").value.mean() * 100, g.groupby("ckp").value.std(ddof=1) * 100
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=st.MAP_COLOURS[m], alpha=0.13, lw=0)
            ax.plot(mu.index, mu.values, color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, mew=0)
        ax.axhline(0, color=st.AXIS, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([25, 200, 2000])   # five narrow panels: three labels
        ax.set_xticklabels(["25", "200", "2,000"])
        ax.minorticks_off()
        ax.set_xlim(20, 2300)
        ax.set_xlabel("training update")
        ax.set_ylabel(ylabel)
        if letter == "e":
            ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, label=st.MAP_SHORT[m])
                               for m in TRAIN_MAPS], loc="lower left", **LEG)
        st.panel_label(ax, letter)

    ax = fig.add_subplot(r2[4])
    ckps = [200, 400, 1000, 2000]
    sub = dt[dt.measure == "closer_8"]
    groups = {k: need_five(sub[sub.ckp == k].minus_noop.to_numpy(), f"d_training {k}") for k in ckps}
    ax.errorbar(ckps, [np.mean(groups[k]) for k in ckps], yerr=[np.std(groups[k], ddof=1) for k in ckps],
                color=st.MAP_COLOURS["B"], lw=1.1, marker="o", ms=2.4, elinewidth=0.7, capsize=1.2, capthick=0.7)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([200, 2000])
    ax.set_xticklabels(["200", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(160, 2500)
    ax.set_xlabel("training update")
    ax.set_ylabel("closer to the main water at\n8 steps, thirst 12 before (tiles)")
    st.panel_label(ax, "i")

    # third row (15 Oct): what left Fig. 4b and 4d - thirst 4 before at every step, and the 4-before arms across maps
    r3 = outer[2].subgridspec(1, 3, wspace=0.5)
    ax = fig.add_subplot(r3[0])
    arrival_panel(ax, arr, 4)
    ax.set_ylabel("share of events (%)")
    ax.set_xlabel("steps from the turn home in the unpatched run")
    st.panel_label(ax, "j")
    # k (17 Oct): satiety 4 steps before the turn at every step (prereturn_consumption_satiety_faddb0c), as j
    ax = fig.add_subplot(r3[1])
    arrival_panel(ax, arr, 4, patch="satiety")
    ax.set_ylabel("share of events (%)")
    ax.set_xlabel("steps from the turn home in the unpatched run")
    ax.legend(handles=key([("drank (any water)", st.INK2, "", "--", True), ("reached main water", st.INK2, "", "-", True),
                           ("patched", DARK, "", "-", True), ("unpatched", LIGHT, "", "-", True)]),
              loc="upper left", **{**LEG, "handlelength": 1.8})   # j and k share it; k's upper left is empty
    st.panel_label(ax, "k")
    ax = fig.add_subplot(r3[2])
    for patch, marker, dx in (("thirst", "^", -0.17), ("satiety", "v", 0.17)):
        paired_maps(ax, am, patch, 4, marker=marker, offset=dx, half=0.07)
    ax.set_ylabel("at the main water by 4 steps\nafter the turn (%)", labelpad=2)
    ax.legend(handles=key([("thirst, 4 before", st.INK2, "^", "none", True), ("satiety, 4 before", st.INK2, "v", "none", True),
                           ("unpatched", st.INK2, "o", "none", False)]), loc="upper left", **LEG)
    st.panel_label(ax, "l")
    st.save(fig, args.out_steps)
    print(f"wrote {args.out_steps}")


if __name__ == "__main__":
    main()
