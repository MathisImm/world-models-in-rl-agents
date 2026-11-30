"""Supplementary figures for Act 3: what left Fig. 4, in full (13 October; the supplement shows every series cut from
a main figure).

    figS_act3.py --data <figdata/act3 from figdata_act3.py> --out <pdf> --out-training <pdf>

Drawn from the same figure data as Fig. 4 (figdata_act3.py), in its style (thirst dark and solid, satiety dashed and
open, leads by marker, maps by hue, mean +- s.d. over seeds).

--out, structured 64 at 2,000 (26 Nov: the former step figure merged in, panels nobody cites dropped):
  (a, b) the observation patch at any moment: change in drinking (a) and eating (b) within 4, 8 and 16 steps of the
      patch start, per arm (b_obs.csv; Fig. 4a draws 8);
  (c) where the observation patch sends the agent at 16 steps: outward, closer to the remembered water that made the
      event eligible, closer to the main water, per arm (b_move.csv);
  (d) thirst 12 steps before the turn over training, closer to the main water at 8 steps (d_training.csv);
  (e, 27 Nov) Fig. 4b's events: the share whose first drink was taken at another water than the trip's main water, at
      every follow step, patched and unpatched (a_arrival.csv: drank - drank_at_home);
  (f, g) thirst (f) and satiety (g) patched 4 steps before the turn, as Fig. 4b: reached the main water and drunk from
      any water at every follow step, patched and unpatched (a_arrival.csv);
  (h) thirst written into c of sated agents (textdata body_c_steps.csv), seeds and their mean: drinking and eating within 4, 8 and 16
      steps, the largest dose and the blind write of the same size against no write, per seed;
  (i) retention per seed: needy minus sated share kept over 8 steps for the four memories of Fig. 4d and both
      body variables (e_retention.csv; Fig. 4d draws the mean over seeds).
--out-training, over training on the four maps, seeds 1-3: (a) retention (f_retention_training.csv), every memory and
both body variables, needy minus sated (Fig. 4e draws the 8-step path for the water level); (b, 26 Nov) the observation
patch of Fig. 4a, thirsty agents shown satiety: drinking within the 8 patched steps against the unpatched run
(e_obs_training.csv).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import style as st
from fig_act3 import DARK, LEG, LIGHT, arrival_panel, ebar, need_five

ARMS = (("sated\n(thirsty)", "obs_thirsty_shown95", "thirsty", "treated", None),   # need shown (true need)
        ("thirsty\n(sated)", "obs_fed_shown10", "fed", "treated", None),
        ("hungry\n(sated)", "obs_fed_shown10", "fed", "food", None),
        ("control\n(thirsty)", "obs_thirsty_shown95", "thirsty", "food", st.CONTROL))
WINDOWS = ((4, st.BLUE_RAMP[1]), (8, st.BLUE_RAMP[3]), (16, st.BLUE_RAMP[4]))
MEMORIES = (("home_water", "main water"), ("nearest_foliage", "remembered foliage"), ("past_offset_8", "8-step path"),
            ("position", "position"))   # the four of Fig. 4d and of the retention counts (26 Nov: nearest water out)
TRAIN_MAPS = ("B", "s45", "u64", "u45")
TRAIN_CKPS = [25, 50, 100, 200, 400, 500, 750, 1000, 2000]   # retention (500 and 750 filled 21 Nov)
OBS_CKPS = [25, 50, 100, 200, 400, 1000, 2000]                 # the observation patch over training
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
    ax.set_xlabel("need shown (true need)")


def elsewhere_panel(ax, arr, lead=12):
    """Fig. 4b's events (a_arrival.csv): the share whose first drink within the follow steps was taken at another water
    than the trip's main water (drank minus drank_at_home), patched (dark) and unpatched (light), mean +- s.d. over
    the five seeds, x from the unpatched turn, the 16 patched steps shaded (27 Nov)."""
    sub = arr[arr.patch == f"water_thirst_lead{lead}"]
    if sorted(sub.step.unique()) != list(range(1, 25)):
        raise SystemExit(f"a_arrival thirst {lead}: steps {sorted(sub.step.unique())}, expected 1-24")
    ax.axvspan(1 - lead, 16 - lead, color=st.GRID, alpha=0.6, lw=0, zorder=0)
    for arm, colour in (("noop", LIGHT), ("treated", DARK)):
        g = sub[sub.arm == arm].assign(other=lambda d: d.drank - d.drank_at_home).groupby("step").other
        v = g.apply(lambda x: need_five(x.to_numpy(), f"a_arrival thirst {lead} {arm} elsewhere") * 100)
        m = np.array([np.mean(x) for x in v]); sd = np.array([np.std(x, ddof=1) for x in v])
        xs = np.array(v.index) - lead
        ax.fill_between(xs, m - sd, m + sd, color=colour, alpha=0.25, lw=0)
        ax.plot(xs, m, color=colour, lw=1.1)
    ax.axvline(0, color=st.INK2, lw=0.6, ls=":", zorder=1)
    ax.set_xlim(1 - lead, 24 - lead)
    ax.set_xticks([-8, -4, 0, 4, 8, 12])
    ax.set_ylim(0, 40)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-training", required=True)
    ap.add_argument("--textdata", required=True, help="paper_results/textdata (body_c_steps.csv, from textdata.py)")
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, mv, r, rt, dt, arr, ot = (read(x) for x in ("b_obs.csv", "b_move.csv", "e_retention.csv",
                                                   "f_retention_training.csv", "d_training.csv", "a_arrival.csv",
                                                   "e_obs_training.csv"))
    bc = pd.read_csv(os.path.join(args.textdata, "body_c_steps.csv"))
    key = lambda items: [Line2D([], [], color=c_, ls=l_, lw=1.1 if l_ != "none" else 0, marker=m_, ms=2.6,
                                mfc=c_ if f_ else "white", mec=c_, label=n_) for n_, c_, m_, l_, f_ in items]

    fig = plt.figure(figsize=(st.DOUBLE, 170 * st.MM))
    outer = fig.add_gridspec(3, 1, hspace=0.6, left=0.085, right=0.965, top=0.96, bottom=0.07)
    r1 = outer[0].subgridspec(1, 3, wspace=0.45, width_ratios=[1, 1, 1.15])

    # a, b: the observation patch at any moment, within 4, 8 and 16 steps of the patch start
    for metric, letter, slot, ylabel in (("drank", "a", 0, "change in drinking (points)"),
                                         ("ate", "b", 1, "change in eating (points)")):
        ax = fig.add_subplot(r1[slot])
        values = {}
        for i, (_, patch, need, arm, _) in enumerate(ARMS):
            for k, _ in WINDOWS:
                v = b[(b.patch == patch) & (b.need == need) & (b.metric == f"{metric}_{k}") & (b.contrast == f"{arm} - noop")]
                values[(i, k)] = need_five(v.value.to_numpy() * 100, f"b_obs {patch} {arm} {metric}_{k}")
        by_arm(ax, values, ylabel)
        if letter == "a":
            ax.legend(handles=key([(f"within {k} steps", col, "o", "none", True) for k, col in WINDOWS]),
                      loc="lower right", **LEG)
        st.panel_label(ax, letter)

    # c: where the observation patch sends the agent, 16 steps after the patch starts (8 after release)
    ax = fig.add_subplot(r1[2])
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
    ax.set_ylabel("tiles at 16 steps, patched − unpatched")
    ax.set_xlabel("need shown (true need)")
    ax.set_ylim(-2.3, 2.9)
    ax.legend(handles=key([(n.replace("\n", " "), st.INK2, mk, "none", True) for _, n, mk in MEAS]), loc="upper left",
              **LEG)
    st.panel_label(ax, "c", x=-0.25)

    r2 = outer[1].subgridspec(1, 4, wspace=0.55)
    # d: thirst 12 steps before the turn over training on structured 64, closer to the main water at 8 steps
    ax = fig.add_subplot(r2[0])
    ckps = [200, 400, 1000, 2000]
    sub = dt[dt.measure == "closer_8"]
    groups = {k: need_five(sub[sub.ckp == k].minus_noop.to_numpy(), f"d_training {k}") for k in ckps}
    for k in ckps:   # the seeds (28 Nov: the text says which are not closer at 200)
        ax.scatter([k] * 5, groups[k], s=3, marker="o", facecolor="none", edgecolor=st.MAP_COLOURS["B"],
                   linewidth=0.4, alpha=0.6, zorder=2)
    ax.errorbar(ckps, [np.mean(groups[k]) for k in ckps], yerr=[np.std(groups[k], ddof=1) for k in ckps],
                color=st.MAP_COLOURS["B"], lw=1.1, marker="o", ms=2.4, elinewidth=0.7, capsize=1.2, capthick=0.7)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([200, 400, 1000, 2000])
    ax.set_xticklabels(["200", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(160, 2500)
    ax.set_xlabel("training update")
    ax.set_ylabel("closer to the main water at\n8 steps, thirst 12 before (tiles)")
    st.panel_label(ax, "d")
    # e (27 Nov): Fig. 4b's events, the first drink taken at another water than the trip's main water
    ax = fig.add_subplot(r2[1])
    elsewhere_panel(ax, arr)
    ax.set_ylabel("first drink at another water (%)")
    ax.set_xlabel("steps from the unpatched turn")
    ax.text(0.0, 1.02, "thirst, 12 before the turn", transform=ax.transAxes, fontsize=6, color=st.INK, ha="left",
            va="bottom")
    ax.legend(handles=key([("patched", DARK, "", "-", True), ("unpatched", LIGHT, "", "-", True)]),
              loc="upper left", **{**LEG, "handlelength": 1.8})
    st.panel_label(ax, "e")
    # f, g: thirst and satiety patched 4 steps before the turn, at every follow step, as Fig. 4b
    for slot, (patch, letter) in enumerate((("thirst", "f"), ("satiety", "g"))):
        ax = fig.add_subplot(r2[2 + slot])
        arrival_panel(ax, arr, 4, **({} if patch == "thirst" else {"patch": "satiety"}))
        ax.set_ylabel("share of events (%)")
        ax.set_xlabel("steps from the unpatched turn")
        ax.text(0.0, 1.02, f"{patch}, 4 before the turn", transform=ax.transAxes, fontsize=6, color=st.INK,
                ha="left", va="bottom")
        if letter == "g":
            ax.legend(handles=key([("drank (any water)", st.INK2, "", "--", True),
                                   ("reached main water", st.INK2, "", "-", True),
                                   ("patched", DARK, "", "-", True), ("unpatched", LIGHT, "", "-", True)]),
                      loc="upper left", **{**LEG, "handlelength": 1.8})   # f and g share it
        st.panel_label(ax, letter)

    r3 = outer[2].subgridspec(1, 2, wspace=0.35, width_ratios=[1, 1.9])
    # g: thirst written into c of sated agents, the largest dose and the blind write, against no write
    ax = fig.add_subplot(r3[0])
    for j, (metric, col, mk) in enumerate((("drank_within", DARK, "o"), ("ate_within", LIGHT, "s"))):
        for i, k in enumerate((4, 8, 16)):
            for arm, fill, dx in (("sigma_2p4 - sigma_0", True, -0.09), ("blind - sigma_0", False, 0.09)):
                v = bc[(bc.metric == metric) & (bc.step == k) & (bc.arm == arm)].sort_values("seed").value.to_numpy()
                v = need_five(v * 100, f"body_c_steps {metric} {k} {arm}")
                x = i + dx + 0.3 * (j - 0.5)
                ax.scatter([x] * len(v), v, s=3, marker=mk, facecolor="none", edgecolor=col if fill else st.CONTROL,
                           linewidth=0.4, alpha=0.6, zorder=2)   # the seeds (26 Nov: the text gives their range)
                ebar(ax, x, v, col if fill else st.CONTROL, mk, fill)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["4", "8", "16"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_xlabel("within k steps of the write")
    ax.set_ylabel("change against no write (points)")
    ax.set_ylim(-24, 10)   # room for the key below the points and the highest seed above
    ax.legend(handles=key([("drinking, thirst in c", DARK, "o", "none", True), ("eating, thirst in c", LIGHT, "s", "none", True),
                           ("blind write", st.CONTROL, "o", "none", False)]), loc="lower left", **LEG)
    st.panel_label(ax, "h")

    # i: retention per seed - needy minus sated share kept over 8 steps, every memory and body variable
    ax = fig.add_subplot(r3[1])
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
    st.panel_label(ax, "i", x=-0.25, y=1.12)   # just left of the row labels (29 Nov; -0.42 floated in the gap)
    st.save(fig, args.out)
    print(f"wrote {args.out}")

    # retention over training: every memory (rows) and body variable (columns), one line per map
    fig = plt.figure(figsize=(st.DOUBLE, 160 * st.MM))
    gs = fig.add_gridspec(3, len(MEMORIES), hspace=0.42, wspace=0.18, left=0.08, right=0.985, top=0.95, bottom=0.07,
                          height_ratios=[1, 1, 1])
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
    st.panel_label(first, "a")

    # b: the observation patch over training, thirsty agents shown satiety, drinking within the 8 patched steps
    ax = fig.add_subplot(gs[2, 0])
    sub = ot[(ot.patch == "obs_thirsty_shown95") & (ot.metric == "drank_8") & (ot.contrast == "treated - noop")]
    for m in TRAIN_MAPS:
        g = sub[sub["map"] == m]
        if sorted(set(g.ckp)) != OBS_CKPS or (g.groupby("ckp").seed.nunique() != 3).any() or g.duplicated(["ckp", "seed"]).any():
            raise SystemExit(f"e_obs_training {m}: expected seeds 1-3 once at {OBS_CKPS}")
        v = (g.value * 100).groupby(g.ckp)
        mu, sd = v.mean(), v.std(ddof=1)
        ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=st.MAP_COLOURS[m], alpha=0.13, lw=0)
        ax.plot(mu.index, mu.values, color=st.MAP_COLOURS[m], lw=1.0, marker="o", ms=2.0, mew=0)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([25, 100, 2000])
    ax.set_xticklabels(["25", "100", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(20, 2300)
    ax.set_xlabel("training update")
    ax.set_ylabel("change in drinking within\n8 steps (points)")
    ax.set_title("thirsty agents shown satiety", fontsize=6.5, color=st.INK)
    st.panel_label(ax, "b")
    st.save(fig, args.out_training)
    print(f"wrote {args.out_training}")


if __name__ == "__main__":
    main()
