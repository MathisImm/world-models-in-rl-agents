"""Fig. 3 (Act 2): the policy uses the trace.

    fig_act2.py --data <figdata/act2 from figdata_act2.py> --out <pdf>

Layout of 10 October, in Fig. 2's conventions (the design is in Fig. 1b and the Methods figure, so no schematic):
the trained B agents at 2,000 in the top row, the same measures across training below. Needs differ by shade and
marker (thirsty dark, circles; hungry light, squares), the floor is grey (the scrambled trace, the placebo), means
+- s.d. over five seeds, keys inside the panels, no titles.

  (a) path fade: forward progress per move over 8 steps against the share alpha of the 8-step trace removed, with the
      scrambled trace as the floor, thirsty and hungry walking agents;
  (b) rotated trace: the turn toward where a rotated trace points (cosine with the reverse of the installed offset
      minus that with the agent's own) against the follow step, thirsty and hungry;
  (c) water fade: drinking against alpha and with a scrambled memory, thirsty agents approaching a remembered water
      out of view (placement open, 10 Oct);
  (d) position edit: walk back against the false 12-cell shift by follow step, written once (released) or held for 16
      steps (shaded), each with its placebo of the same size;
  (e) over training: the share of forward progress the trace accounts for (thirsty, hungry) and the slope of drinking
      on alpha, at updates 200, 400, 1,000 and 2,000 (content open, 10 Oct);
  (f) between maps: the share the trace accounts for on B, structured 45 and unstructured 64 and 45 at 2,000 (hue per
      map, as in Fig. 2e; thirsty circles, hungry squares), five seeds each (f_maps.csv).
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
    ax.set_xticklabels(["0", "0.5", "1", "scr."])
    ax.set_xlabel("share of the content removed (α)")
    ax.set_xlim(-0.1, SCR_X + 0.15)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, bt, c, d, e, fm = (read(x) for x in ("b_path.csv", "b_turn.csv", "c_water.csv", "d_edit.csv", "e_training.csv",
                                            "f_maps.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 110 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.45, left=0.075, right=0.985, top=0.95, bottom=0.09)
    from matplotlib.lines import Line2D
    scr_h = Line2D([], [], color=st.CONTROL, lw=0, marker="o", ms=2.4, label="scrambled")
    key = lambda items: [Line2D([], [], color=c_, lw=1.1, marker=m_, ms=2.4, label=n_) for n_, c_, m_ in items]
    need_h = key([(n_, c_, m_) for _, n_, c_, m_ in NEEDS])
    r1 = outer[0].subgridspec(1, 3, wspace=0.35)

    ax = fig.add_subplot(r1[0])
    ladder(ax, b[b.step == 8], 1.0, NEEDS)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_ylabel("forward progress per move")
    ax.legend(handles=need_h + [scr_h], loc="lower left", **LEG)
    st.panel_label(ax, "a")

    ax = fig.add_subplot(r1[1])
    for k, (need, name, col, mk) in enumerate(NEEDS):
        sub = bt[bt.need == need]
        mean_sd(ax, "add", {st_: g.value.to_numpy() for st_, g in sub.groupby("step")}, col, mk,
                dodge=0.25 * (2 * k - 1), label=name)
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xticks(sorted(bt.step.unique()))
    ax.set_xlim(0, 17)
    ax.set_xlabel("steps after the rotation")
    ax.set_ylabel("heading away from the\nplanted past (cosines)")
    ax.legend(handles=need_h, loc="lower right", **LEG)
    st.panel_label(ax, "b")

    ax = fig.add_subplot(r1[2])
    ladder(ax, c[c.step == 8], 100.0, NEEDS[:1])
    ax.set_ylabel("drank (%)")
    ax.legend(handles=need_h[:1] + [scr_h], loc="lower left", **LEG)
    st.panel_label(ax, "c")

    r2 = outer[1].subgridspec(1, 4, wspace=0.45, width_ratios=[1.25, 1, 1, 1])
    ax = fig.add_subplot(r2[0])
    ax.axvspan(0, 16, color="#f0efec", zorder=0, lw=0)   # the held window
    for k, (hold, name, col, mk) in enumerate((("released", "written once", st.BLUE_RAMP[2], "o"),
                                                ("held", "held for 16 steps", st.BLUE_RAMP[4], "s"))):
        for arm, colour, label in (("treated", col, name), ("placebo", st.CONTROL, None)):
            sub = d[(d.hold == hold) & (d.arm == arm)]
            mean_sd(ax, "add", {st_: g.walk.to_numpy() for st_, g in sub.groupby("step")}, colour, mk,
                    dodge=0.3 * (2 * k - 1), label=label, lw=1.1 if arm == "treated" else 0.8)
    ax.legend(handles=key([("written once", st.BLUE_RAMP[2], "o"), ("held for 16 steps", st.BLUE_RAMP[4], "s")])
              + [Line2D([], [], color=st.CONTROL, lw=0.8, label="placebo")], loc="upper left", **LEG)
    ax.set_ylim(-0.3, 4.8)
    ax.set_xlabel("steps after the write")
    ax.set_ylabel("walked back (tiles)")
    st.panel_label(ax, "d")

    ckps = [200, 400, 1000, 2000]
    ax = fig.add_subplot(r2[1])
    sub = e[(e.metric == "forward") & (e.arm == "share accounted (scramble floor)")]
    for k, (need, name, col, mk) in enumerate(NEEDS):
        g = sub[sub.need == need]
        mean_sd(ax, "mul", {ck: g[g.ckp == ck].value.to_numpy() for ck in ckps}, col, mk,
                dodge=0.04 * (2 * k - 1), label=name)
    ax.axhline(1, color=st.AXIS, lw=0.6, ls=":")
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("share of forward progress\naccounted for")
    ax.legend(handles=need_h, loc="lower left", **LEG)
    st.panel_label(ax, "e")
    ax2 = fig.add_subplot(r2[2])
    sub = e[(e.metric == "drank") & (e.arm == "slope on alpha")]
    mean_sd(ax2, "mul", {ck: sub[sub.ckp == ck].value.to_numpy() * 100 for ck in ckps}, NEEDS[0][2], "o",
            label="thirsty")
    ax2.axhline(0, color=st.AXIS, lw=0.6)
    ax2.set_ylabel("drinking per unit α (points)")
    for a_ in (ax, ax2):
        a_.set_xscale("log")
        a_.set_xticks(ckps)
        a_.set_xticklabels(["200", "400", "1,000", "2,000"])
        a_.minorticks_off()
        a_.set_xlim(160, 2500)
        a_.set_xlabel("training update")

    # f: between maps at 2,000 - the share the trace accounts for on the four maps of Fig. 2e (hue per map, as there);
    # needs by marker (thirsty circles, hungry squares)
    MAPS = ("B", "s45", "u64", "u45")
    ax3 = fig.add_subplot(r2[3], sharey=ax)
    sub = fm[(fm.metric == "forward") & (fm.arm == "share accounted (scramble floor)")]
    if set(sub["map"]) != set(MAPS) or sub.groupby(["map", "need"]).seed.nunique().loc[:, ["thirsty", "hungry"]].min() < 5:
        raise SystemExit("f_maps.csv: the share needs five seeds of thirsty and hungry agents on each of the four maps")
    for i, m in enumerate(MAPS):
        for k, (need, _, _, mk) in enumerate(NEEDS):
            v = sub[(sub["map"] == m) & (sub.need == need)].value.to_numpy()
            ax3.errorbar([i + 0.16 * (2 * k - 1)], [v.mean()], yerr=[v.std(ddof=1)], color=st.MAP_COLOURS[m], marker=mk,
                         ms=2.6, lw=0, elinewidth=0.7, capsize=1.2, capthick=0.7)
    ax3.axhline(1, color=st.AXIS, lw=0.6, ls=":")
    ax3.set_xticks(range(len(MAPS)))
    ax3.set_xticklabels([st.MAP_SHORT[m] for m in MAPS])
    ax3.set_xlim(-0.6, len(MAPS) - 0.4)
    ax3.set_xlabel("map (update 2,000)")
    ax3.tick_params(labelleft=False)
    ax3.legend(handles=[Line2D([], [], color=st.INK2, lw=0, marker=m_, ms=2.6, label=n_) for _, n_, _, m_ in NEEDS],
               loc="lower left", **LEG)
    st.panel_label(ax3, "f", x=-0.12)
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
