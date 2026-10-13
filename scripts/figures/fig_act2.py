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
  (c) main-water fade: the change in drinking against alpha, from the unedited agents, and with the main-water memory
      rotated, thirsty and hungry agents (II.2.f/g; the nearest-water fade, Fig. 3c until 13 Oct, in the supplement);
  (d) over training: forward progress with the trace intact (alpha = 0) and removed (alpha = 1), and with it rotated
      (grey), at updates 200, 400, 1,000 and 2,000 on structured 64 (thirsty and hungry averaged per seed);
  (e) across maps: how far the course turn deviates from the planted rotation (0: follows it; 90: no relation), by
      need - fed agents ignore the rotated trace on the structured maps;
  (f) across maps: forward progress intact, removed and rotated at 2,000 on the four maps (hue per map).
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


NEEDS = (("thirsty", "thirsty", st.BLUE_RAMP[4], "o"), ("hungry", "hungry", st.BLUE_RAMP[2], "s"))
FED = ("fed", "fed", st.BLUE_RAMP[0], "^")   # a, b only (12 Oct): fed agents are already walking back, so no share
LEG = dict(frameon=False, fontsize=5.3, handlelength=2.2, labelspacing=0.25, borderaxespad=0.3)


def mean_sd(ax, x, groups, colour, marker, ls="-", lw=1.1, dodge=0.0, label=None, zorder=4):
    """Mean +- s.d. over seeds at each x: groups maps x -> the per-seed values."""
    xs = sorted(groups)
    m = [np.mean(groups[k]) for k in xs]
    sd = [np.std(groups[k], ddof=1) for k in xs]
    ax.errorbar([k + dodge for k in xs] if x == "add" else [k * (1 + dodge) for k in xs], m, yerr=sd, color=colour,
                lw=lw, ls=ls, marker=marker, ms=2.4, elinewidth=0.7, capsize=1.2, capthick=0.7, label=label,
                zorder=zorder)


def ladder(ax, d, scale, needs):
    """The alpha ladder per need (mean +- s.d. over seeds), the scrambled arm as a grey point at SCR_X."""
    for k, (need, name, col, mk) in enumerate(needs):
        sub = d[d.need == need]
        dg = 0.02 * (k - (len(needs) - 1) / 2)
        lad = {alpha(a): g.value.to_numpy() * scale for a, g in sub[sub.arm.str.startswith("fade_")].groupby("arm")}
        mean_sd(ax, "add", lad, col, mk, dodge=dg, label=name)
        scr = sub[sub.arm == "scramble"].value.to_numpy() * scale
        mean_sd(ax, "add", {SCR_X: scr}, st.CONTROL, mk, lw=0, dodge=dg, zorder=3)
    ax.set_xticks([0, 0.5, 1, SCR_X])
    ax.set_xticklabels(["0", "0.5", "1", "rot."])
    ax.set_xlabel("share of the content removed (α)")
    ax.set_xlim(-0.1, SCR_X + 0.15)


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
    b, br, c, dt, fm = (read(x) for x in ("b_path.csv", "b_rotation.csv", "c_home.csv", "d_training.csv", "f_maps.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.45, left=0.075, right=0.985, top=0.95, bottom=0.09)
    from matplotlib.lines import Line2D
    rot_h = Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="rotated")
    key = lambda items: [Line2D([], [], color=c_, lw=1.1, ls=l_, marker=m_, ms=2.4, label=n_) for n_, c_, m_, l_ in items]
    need_h = key([(n_, c_, m_, "-") for _, n_, c_, m_ in NEEDS])
    all_h = key([(n_, c_, m_, "-") for _, n_, c_, m_ in NEEDS + (FED,)])
    r1 = outer[0].subgridspec(1, 3, wspace=0.35)

    ax = fig.add_subplot(r1[1])
    ladder(ax, b[b.step == 8], 1.0, NEEDS + (FED,))
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_ylabel("forward progress per move")
    ax.legend(handles=all_h + [rot_h], loc="upper right", **LEG)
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
    ax.set_xlabel("trace rotated by (°)")
    ax.set_ylabel("course turned by (°)")
    ax.legend(handles=all_h + [Line2D([], [], color=st.AXIS, lw=0.8, ls="--", label="follows the trace")],
              loc="upper left", **LEG)
    st.panel_label(ax, "a")

    ax = fig.add_subplot(r1[2])
    w = c[c.step == 8].copy()
    w = w[w.need.isin([n for n, *_ in NEEDS])]
    base = w[w.arm == "fade_000"].set_index(["seed", "need"]).value
    if base.index.duplicated().any() or len(base) != 5 * len(NEEDS):
        raise SystemExit(f"c_home: expected one unedited arm per seed and need, got {len(base)}")
    w["value"] = (w.value - [base[(s_, n_)] for s_, n_ in zip(w.seed, w.need)]) * 100   # from the unedited agents, points
    ladder(ax, w, 1.0, NEEDS)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_ylabel("change in drinking (points)")
    ax.legend(handles=need_h + [rot_h], loc="lower left", **LEG)
    st.panel_label(ax, "c")

    r2 = outer[1].subgridspec(1, 3, wspace=0.35, width_ratios=[1.4, 1, 1])
    ARMS = (("fade_000", "trace intact", "-"), ("fade_100", "trace removed", "--"))
    ax = fig.add_subplot(r2[0])
    ckps = [200, 400, 1000, 2000]
    t = needs_mean(dt, ["ckp", "arm"])
    if sorted(t.ckp.unique()) != ckps:
        raise SystemExit(f"d_training.csv: checkpoints {sorted(t.ckp.unique())}, expected {ckps}")
    for arm, name, ls in ARMS:
        g = t[t.arm == arm]
        mean_sd(ax, "mul", {ck: g[g.ckp == ck].value.to_numpy() for ck in ckps}, BLUE, "o", ls=ls, label=name)
    g = t[t.arm == "scramble"]
    mean_sd(ax, "mul", {ck: g[g.ckp == ck].value.to_numpy() for ck in ckps}, st.CONTROL, "o", lw=0.8, label="rotated")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(ckps)
    ax.set_xticklabels(["200", "400", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlim(160, 2500)
    ax.set_xlabel("training update")
    ax.set_ylabel("forward progress per move")
    ax.legend(handles=key([(n_, BLUE, "o", l_) for _, n_, l_ in ARMS]) + [Line2D([], [], color=st.CONTROL, lw=0.8, marker="o",
              ms=2.4, label="rotated")], loc="upper right", **LEG)
    st.panel_label(ax, "d", x=-0.11)

    MAPS = ("B", "s45", "u64", "u45")
    ax = fig.add_subplot(r2[2], sharey=ax)
    f = needs_mean(fm[(fm.metric == "forward") & fm.arm.isin(["fade_000", "fade_100", "scramble"])], ["map", "arm"])
    if set(f["map"]) != set(MAPS) or f.groupby(["map", "arm"]).seed.nunique().min() < 5:
        raise SystemExit("f_maps.csv: five seeds of each arm on each of the four maps needed")
    for i, m in enumerate(MAPS):
        for arm, dx, mk, fill in (("fade_000", -0.15, "o", True), ("fade_100", 0.0, "o", False), ("scramble", 0.15, "o", True)):
            v = f[(f["map"] == m) & (f.arm == arm)].value.to_numpy()
            col = st.CONTROL if arm == "scramble" else st.MAP_COLOURS[m]
            ax.errorbar([i + dx], [v.mean()], yerr=[v.std(ddof=1)], color=col, marker=mk, ms=2.8, lw=0, elinewidth=0.7,
                        capsize=1.2, capthick=0.7, mfc=col if fill else "white", mec=col)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax.set_xlim(-0.6, len(MAPS) - 0.4)
    ax.set_xlabel("map (update 2,000)")
    ax.tick_params(labelleft=True)
    ax.set_ylabel("forward progress per move")
    ax.legend(handles=[Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.8, label="trace intact"),
                       Line2D([], [], color=st.INK2, lw=0, marker="o", ms=2.8, mfc="white", label="trace removed"),
                       Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.8, label="rotated")],
              loc="upper left", **LEG)
    st.panel_label(ax, "f", x=-0.25)

    # f: across maps, how closely the course follows the rotated trace (rotation_follow.py: mean absolute deviation of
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
    ax.set_xlabel("map (update 2,000)")
    ax.set_ylabel("course off the rotated trace (°)")
    ax.legend(handles=[Line2D([], [], color=c_, lw=0, marker=m_, ms=2.6, label=n_) for _, n_, c_, m_ in NEEDS + (FED,)],
              loc="center left", **LEG)
    st.panel_label(ax, "e", x=-0.25)
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
