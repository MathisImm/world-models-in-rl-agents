"""Fig. 4 (Act 3): the body steers what the agent does with its memory.

    fig_act3.py --data <figdata/act3 from figdata_act3.py> --out <pdf>

Panels: (a) the two patch designs (any moment with a remembered water out of view; timed to the agent's own turn
home, found in a first, unpatched run of the same life); (b) observation patch: change in drinking, satiety shown to
thirsty agents and thirst shown to fed agents, with the food patch as control; (c) pre-return: how much closer to the
main water than the unpatched run, by follow step, thirst 12 steps before the turn and satiety 4 before; (d) where
patched agents go at 16 steps: outward from the explored area and toward the remembered site, thirst before the turn
against hunger shown to fed agents; (e) retention: high-minus-low body level per seed, body and memory (negative: the
needy body keeps more). B, five seeds at update 2,000; open dots seeds, lines or bars the mean.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

import style as st

BLUE = st.MAP_COLOURS["B"]


def design(ax):
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    for y, title, patch_x, note in ((7.2, "observation patch", (2.6, 5.8), "any moment, water out of view"),
                                    (2.7, "pre-return patch", (3.9, 7.1), "replay: before the agent's own turn")):
        ax.text(0.0, y + 1.5, title, fontsize=6, color=st.INK)
        ax.plot([0.2, 9.6], [y, y], color=st.AXIS, lw=0.8)
        ax.add_patch(Rectangle((patch_x[0], y - 0.45), patch_x[1] - patch_x[0], 0.9, fc="#cde2fb", ec=BLUE, lw=0.6))
        ax.text(sum(patch_x) / 2, y, "water value set", fontsize=5, ha="center", va="center", color=st.INK)
        ax.text(0.2, y - 1.4, note, fontsize=5.2, color=st.INK2)
    ax.annotate("turn home", xy=(8.0, 2.7), xytext=(8.0, 4.2), fontsize=5.2, color=st.INK2, ha="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=st.INK2, mutation_scale=5))
    ax.text(9.6, 0.3, "time →", fontsize=5.2, color=st.INK2, ha="right")


def strip(ax, groups, values, colours, offsets=None):
    for i, g in enumerate(groups):
        for key, col, off in colours:
            v = np.asarray(values[(g, key)], float)
            if not len(v):
                continue
            x = i + off + np.linspace(-0.07, 0.07, len(v))
            ax.scatter(x, v, s=6, facecolor="none", edgecolor=col, lw=0.6, zorder=3)
            ax.plot([i + off - 0.13, i + off + 0.13], [v.mean()] * 2, color=col, lw=1.4, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.axhline(0, color=st.AXIS, lw=0.6, zorder=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    read = lambda f: pd.read_csv(os.path.join(args.data, f))
    b, c, d, e = (read(x) for x in ("b_obs.csv", "c_prereturn.csv", "d_where.csv", "e_retention.csv"))
    fig = plt.figure(figsize=(st.DOUBLE, 108 * st.MM))
    outer = fig.add_gridspec(2, 1, hspace=0.75, height_ratios=[1, 1], left=0.075, right=0.94, top=0.95, bottom=0.08)
    r1 = outer[0].subgridspec(1, 3, wspace=0.42, width_ratios=[1.3, 0.9, 1.25])
    ax = fig.add_subplot(r1[0])
    design(ax)
    st.panel_label(ax, "a", x=0.0, y=1.0)

    # b: observation patch
    ax = fig.add_subplot(r1[1])
    groups = [("obs_thirsty_shown95", "satiety shown\nto thirsty"), ("obs_fed_shown10", "thirst shown\nto fed")]
    vals = {}
    for g, _ in groups:
        for key, contrast in (("water", "treated - noop"), ("food", "food - noop")):
            vals[(g, key)] = 100 * b[(b.patch == g) & (b.contrast == contrast)].value.to_numpy()
    strip(ax, [g for g, _ in groups], vals, [("water", BLUE, -0.15), ("food", st.CONTROL, 0.17)])
    ax.set_xticklabels([n for _, n in groups])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("change in drinking (points)")
    ax.text(1.17, -16.5, "food\npatch", fontsize=5.2, color=st.INK2, ha="center", va="top")
    ax.text(-0.15, 9, "water\npatch", fontsize=5.2, color=st.INK2, ha="center")
    ax.set_ylim(-30, 18)
    st.panel_label(ax, "b")

    # c: pre-return
    ax = fig.add_subplot(r1[2])
    for patch, ls, name in (("water_thirst_lead12", "-", "thirst 12 steps before the turn"),
                            ("water_satiety_lead4", "--", "satiety 4 steps before")):
        sub = c[(c.patch == patch) & (c.arm == "treated") & c.measure.str.startswith("closer_")].copy()
        sub["step"] = sub.measure.str.replace("closer_", "").astype(int)
        sub = sub[sub.step <= 16]   # the patch lasts 16 steps
        for s, g in sub.groupby("seed"):
            g = g.sort_values("step")
            ax.plot(g.step, g.minus_noop, color=BLUE, lw=0.5, ls=ls, alpha=0.35)
        m = sub.groupby("step").minus_noop.mean()
        ax.plot(m.index, m.values, color=BLUE, lw=1.2, ls=ls, marker="o", ms=2.5)
        ax.text(m.index[-1] + 0.8, m.values[-1], name.split(" ")[0], fontsize=5.5, color=st.INK2, va="center")
    ax.axhline(0, color=st.AXIS, lw=0.6)
    ax.set_xlabel("steps after the patch starts")
    ax.set_ylabel("closer to main water than\nthe unpatched run (tiles)")
    ax.set_xlim(0, 19)
    st.panel_label(ax, "c")

    # d: where they go
    r2 = outer[1].subgridspec(1, 2, wspace=0.55, width_ratios=[1.0, 1.75])
    rd = r2[0].subgridspec(1, 2, wspace=0.5)
    pats = [("thirst before the turn", "thirst"), ("hunger (fed agents, observation patch)", "hunger")]
    for k, (measure, title) in enumerate((("outward", "outward from the\nexplored area"), (None, "toward home water\nor foliage"))):
        ax = fig.add_subplot(rd[k])
        vals = {}
        for p, _ in pats:
            m = measure or ("closer_home" if p.startswith("thirst") else "closer_foliage")
            vals[(p, "v")] = d[(d.patch == p) & (d.step == 16) & (d.measure == m)].minus_noop.to_numpy()
        strip(ax, [p for p, _ in pats], vals, [("v", BLUE, 0.0)])
        ax.set_xticklabels([n for _, n in pats])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-2.5, 2.8)
        ax.set_title(title, color=st.INK)
        if k == 0:
            ax.set_ylabel("tiles at 16 steps,\npatched minus unpatched")
            st.panel_label(ax, "d")

    # e: retention heatmap
    ax = fig.add_subplot(r2[1])
    rows = [(bd, t) for bd in ("water", "food") for t in ("nearest_water", "nearest_foliage", "past_offset_8", "position")]
    names = {"nearest_water": "remembered water", "nearest_foliage": "remembered foliage",
             "past_offset_8": "8-step path", "position": "position"}
    mat = np.array([[e[(e.body == bd) & (e.target == t) & (e.seed == s)].high_minus_low.item() for s in range(1, 6)]
                    for bd, t in rows])
    cmap = LinearSegmentedColormap.from_list("div", [st.BLUE_RAMP[4], st.BLUE_RAMP[1], "#f0efec", "#f3b28f", "#c04a1a"])
    lim = float(np.abs(mat).max())
    im = ax.imshow(mat, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"seed {s}" for s in range(1, 6)])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([names[t] for _, t in rows])
    for k, bd in enumerate(("water", "food")):
        ax.text(-0.36, 1.5 + 4 * k, f"{bd} level", transform=ax.get_yaxis_transform(), rotation=90, ha="center",
                va="center", fontsize=5.8, color=st.INK)
    ax.axhline(3.5, color=st.SURFACE, lw=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("high minus low level\n(< 0: needy body keeps more)", fontsize=5.5)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)
    ax.set_title("share of a perturbation surviving 8 steps", color=st.INK, loc="left")
    st.panel_label(ax, "e", x=-0.3, y=1.12)
    st.save(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
