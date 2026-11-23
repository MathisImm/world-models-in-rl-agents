"""Fig. 3 (Act 2): the policy uses the trace.

    fig_act2.py --data <figdata/act2 from figdata_act2.py> --out <pdf>

Layout of 11 October, mirroring Fig. 2: the trained structured-64 agents at 2,000 in the top row, the same behaviour
over training and across maps below. The path trace is Act 1's main actor; the fade and the rotated trace are the same
events (the rotated arm is the fade's floor), read two ways. Needs by shade and marker (thirsty dark circles, hungry
light squares), maps by hue (as in Fig. 2d-e), the floor grey, means +- s.d. over seeds, keys inside, no titles. The
position edit, the nearest-water fade's training curve and the shares are in the supplement and the text.

  (a) rotated trace: how far the course over 8 steps turns from the original heading against the angle the trace is
      rotated (rotation_follow.py; dashed: the course follows the rotation), thirsty, hungry and fed - as Fig. 1b draws;
  (b) path fade, on the same events: forward progress per move over 8 steps against the share alpha of the 8-step
      trace removed, with the rotated trace as the floor, thirsty, hungry and fed walking agents (fed agents are
      already walking back);
  (c) main-water fade: the change in the share of first drinks within the 16 follow steps taken at the main water
      (c_home_first_drink.csv, prereturn.first_drink_at_home; since 19 Oct, drinking from any water before) against
      alpha, from the unedited agents, with the blind write, thirsty, hungry and fed agents (fed since 14 Oct;
      II.2.f/g; the nearest-water fade, Fig. 3c until 13 Oct, in the supplement);
  (d) over training (14 Oct): forward progress lost when the trace is removed (intact minus alpha = 1, per move) on the
      four maps of Fig. 2d, updates 25-2,000, seeds 1-3 (thirsty and hungry averaged per seed); the share accounted
      for is undefined at 25-50 updates (no forward progress yet) and near 1 from 100 on (text; until 14 Oct d drew
      forward progress intact, removed and rotated on structured 64 at 200-2,000, now in the supplement for all maps);
  (e) across maps: how far the course turn deviates from the planted rotation (0: follows it; 90: no relation), by
      need - fed agents ignore the rotated trace on the structured maps;
  forward progress intact, removed and rotated at 2,000 on the four maps (Fig. 3f until 14 Oct) is in the supplement:
  d's 2,000 point carries its difference between maps.
"""
import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as st

SCR_X = -0.2   # the control's x, left of alpha = 0 since 18 Oct: next to the intact value it should match


def alpha(arm):
    m = re.fullmatch(r"fade_(\d{3})", arm)
    return int(m.group(1)) / 100 if m else np.nan


NEEDS = (("thirsty", "thirsty", st.BLUE_RAMP[4], "o"), ("hungry", "hungry", st.BLUE_RAMP[2], "s"))
FED = ("fed", "sated", st.BLUE_RAMP[0], "^")   # data value "fed", shown as "sated" (15 Oct); a, b only (12 Oct): sated agents are already walking back, so no share
LEG = dict(frameon=False, fontsize=5.3, handlelength=2.2, labelspacing=0.25, borderaxespad=0.3)


def mean_sd(ax, x, groups, colour, marker, ls="-", lw=1.1, dodge=0.0, label=None, zorder=4):
    """Mean +- s.d. over seeds at each x: groups maps x -> the per-seed values."""
    xs = sorted(groups)
    m = [np.mean(groups[k]) for k in xs]
    sd = [np.std(groups[k], ddof=1) for k in xs]
    ax.errorbar([k + dodge for k in xs] if x == "add" else [k * (1 + dodge) for k in xs], m, yerr=sd, color=colour,
                lw=lw, ls=ls, marker=marker, ms=2.4, elinewidth=0.7, capsize=1.2, capthick=0.7, label=label,
                zorder=zorder)


def ladder(ax, d, scale, needs, control="blind"):
    """The alpha ladder per need (mean +- s.d. over seeds), the control arm as a grey point at SCR_X: since 18 Oct the
    blind write (same size, where the read-out cannot see it), the rotation being an edit of its own (a, e)."""
    for k, (need, name, col, mk) in enumerate(needs):
        sub = d[d.need == need]
        dg = 0.045 * (k - (len(needs) - 1) / 2)   # needs side by side, markers and error bars clear of each other
        lad = {alpha(a): g.value.to_numpy() * scale for a, g in sub[sub.arm.str.startswith("fade_")].groupby("arm")}
        mean_sd(ax, "add", lad, col, mk, dodge=dg, label=name)
        ctl = sub[sub.arm == control].value.to_numpy() * scale
        if len(ctl) != 5:
            raise SystemExit(f"{need}: {len(ctl)} seeds in the {control} arm, expected 5")
        mean_sd(ax, "add", {SCR_X: ctl}, st.CONTROL, mk, lw=0, dodge=1.2 * dg, zorder=3)   # the controls close together, still apart
    ax.set_xticks([SCR_X, 0, 0.5, 1])
    ax.set_xticklabels([{"blind": "blind", "scramble": "rot."}[control], "0", "0.5", "1"])
    ax.set_xlabel("share removed, α")
    ax.set_xlim(SCR_X - 0.12, 1.12)
    ax.axvline(0.35 * SCR_X, color=st.GRID, lw=0.8, zorder=0)   # divides the control from the ladder, clear of both


def needs_mean(d, keys):
    """Per seed (and keys), the mean over thirsty and hungry agents; both must be present."""
    d = d[d.need.isin(["thirsty", "hungry"])]
    g = d.groupby(keys + ["seed"])
    if (g.need.nunique() != 2).any():
        raise SystemExit("a seed lacks thirsty or hungry agents")
    return g.value.mean().reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, br, c, dm = (read(x) for x in ("b_path.csv", "b_rotation.csv", "c_home_first_drink.csv", "d_maps_training.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.45, left=0.075, right=0.985, top=0.95, bottom=0.09)
    from matplotlib.lines import Line2D
    key = lambda items: [Line2D([], [], color=c_, lw=1.1, ls=l_, marker=m_, ms=2.4, label=n_) for n_, c_, m_, l_ in items]
    need_h = key([(n_, c_, m_, "-") for _, n_, c_, m_ in NEEDS])
    all_h = key([(n_, c_, m_, "-") for _, n_, c_, m_ in NEEDS + (FED,)])
    r1 = outer[0].subgridspec(1, 3, wspace=0.35)

    ax = fig.add_subplot(r1[1])
    ladder(ax, b[b.step == 8], 1.0, NEEDS + (FED,))
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_ylabel("forward progress per move")
    ax.legend(handles=all_h, loc="upper right", **LEG)   # the control left of alpha = 0, labelled on the axis
    st.panel_label(ax, "b")

    ax = fig.add_subplot(r1[0])
    # c: the course turn against the planted rotation (rotation_follow.py), circular mean per bin; across seeds the mean
    # of the per-seed turns unwrapped around their circular mean, +- s.d.; dashed: the course follows the rotation
    rt = br[br["map"] == "B"]
    ax.plot([0, 360], [0, 360], color=st.AXIS, lw=0.8, ls="--", zorder=1)
    for k, (need, name, col, mk) in enumerate(NEEDS + (FED,)):
        g = rt[rt.need == need]
        xs, ms, sds = [], [], []
        for x, v in g.groupby("planted_deg").turn_deg:
            centre = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(v.to_numpy())).mean())) % 360
            dev = (v.to_numpy() - centre + 180) % 360 - 180
            xs.append(x); ms.append(centre + dev.mean()); sds.append(dev.std(ddof=1))
        ax.errorbar(np.array(xs) + 4 * (k - 1), ms, yerr=sds, color=col, lw=1.1, marker=mk, ms=2.4, elinewidth=0.7,
                    capsize=1.2, capthick=0.7, label=name)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 360)
    ax.set_xlabel("rotation (°)")
    ax.set_ylabel("course turn (°)")
    ax.legend(handles=all_h + [Line2D([], [], color=st.AXIS, lw=0.8, ls="--", label="follows the rotation")],
              loc="upper left", **LEG)
    st.panel_label(ax, "a")

    ax = fig.add_subplot(r1[2])
    w = c[(c.step == 16) & (c.metric == "drank_at_home")].copy()   # the whole follow window, as drinking was read
    w = w[w.need.isin([n for n, *_ in NEEDS + (FED,)])]   # fed agents too since 14 Oct, as in a and b
    base = w[w.arm == "fade_000"].set_index(["seed", "need"]).value
    if base.index.duplicated().any() or len(base) != 5 * (len(NEEDS) + 1):
        raise SystemExit(f"c_home_first_drink: expected one unedited arm per seed and need, got {len(base)}")
    w["value"] = (w.value - [base[(s_, n_)] for s_, n_ in zip(w.seed, w.need)]) * 100   # from the unedited agents, points
    ladder(ax, w, 1.0, NEEDS + (FED,))
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_ylabel("change in first drinks\nat main water (points)")
    ax.legend(handles=all_h, loc="lower left", bbox_to_anchor=(0.16, 0.0), **LEG)   # right of the divider
    st.panel_label(ax, "c")

    r2 = outer[1].subgridspec(1, 2, wspace=0.3, width_ratios=[1.6, 1])   # as Fig. 2: over training wide, maps narrow (14 Oct)
    # d (14 Oct): over training on the four maps of Fig. 2d - the forward progress lost when the trace is removed
    # (intact minus alpha = 1, per move; thirsty and hungry averaged per seed), one line per map, mean +- s.d. over
    # seeds 1-3, the band and dots of Fig. 2d. Not the share: at 25 and 50 updates the agents barely move forward and
    # the share is undefined in 17 of the 48 seed and need cells (necessity.share_accounted: its gap interval includes
    # zero); from 100 on it is defined everywhere and near 1 (text). Forward progress per arm: supplement.
    ax = fig.add_subplot(r2[0])
    TRAIN_MAPS, ckps = ("B", "s45", "u64", "u45"), [25, 50, 100, 200, 400, 500, 750, 1000, 2000]
    arms = needs_mean(dm[dm.arm.isin(["fade_000", "fade_100"])], ["map", "ckp", "arm"])
    lost = arms.pivot_table(index=["map", "ckp", "seed"], columns="arm", values="value")
    lost = (lost.fade_000 - lost.fade_100).rename("value").reset_index()
    for m in TRAIN_MAPS:
        g = lost[lost["map"] == m]
        if sorted(set(g.ckp)) != ckps or (g.groupby("ckp").seed.nunique() != 3).any() or g.value.isna().any():
            raise SystemExit(f"d_maps_training {m}: expected intact and removed for seeds 1-3 at {ckps}")
        mu, sd = g.groupby("ckp").value.mean(), g.groupby("ckp").value.std(ddof=1)
        ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=st.MAP_COLOURS[m], alpha=0.15, lw=0)
        ax.plot(mu.index, mu.values, color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, mew=0)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([25, 100, 400, 1000, 2000])
    ax.set_xticklabels(["25", "100", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(20, 2300)
    ax.set_xlabel("training update")
    ax.set_ylabel("progress lost at α = 1 (per move)")
    ax.legend(handles=[Line2D([], [], color=st.MAP_COLOURS[m], lw=1.1, marker="o", ms=2.4, label=st.MAP_SHORT[m])
                       for m in TRAIN_MAPS], loc="upper left", **LEG)
    st.panel_label(ax, "d", x=-0.11)

    MAPS = ("B", "s45", "u64", "u45")

    # e: across maps, how closely the course follows the rotated trace (rotation_follow.py: mean absolute deviation of
    # the binned course turn from the planted rotation; 0 follows it, 90 no relation), by need
    ax = fig.add_subplot(r2[1])
    rot = br.assign(dev=np.abs((br.turn_deg - br.planted_deg + 180) % 360 - 180)).groupby(["map", "seed", "need"]).dev.mean()
    rot = rot.reset_index()
    for i, m in enumerate(MAPS):
        for k, (need, name, col, mk) in enumerate(NEEDS + (FED,)):
            v = rot[(rot["map"] == m) & (rot.need == need)].dev.to_numpy()
            if len(v) != 5:
                raise SystemExit(f"b_rotation.csv: {m} {need} has {len(v)} seeds, expected 5")
            ax.errorbar([i + 0.18 * (k - 1)], [v.mean()], yerr=[v.std(ddof=1)], color=col, marker=mk, ms=2.6, lw=0,
                        elinewidth=0.7, capsize=1.2, capthick=0.7)
    ax.axhline(90, color=st.AXIS, lw=0.6, ls=":")
    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax.set_xlim(-0.6, len(MAPS) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_xlabel("map type")
    ax.set_ylabel("off the rotation (°)")
    ax.legend(handles=[Line2D([], [], color=c_, lw=0, marker=m_, ms=2.6, label=n_) for _, n_, c_, m_ in NEEDS + (FED,)],
              loc="center left", **LEG)
    st.panel_label(ax, "e", x=-0.25)
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
