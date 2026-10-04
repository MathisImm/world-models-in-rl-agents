"""Transfer curve of the state swap: does the recipient's heading change with the *actual* angle between its own
remembered water and the donor's, as a directional read-out predicts?

    transfer_curve.py <swap csv> [<swap csv> ...] [--steps 4]

The swap arms bin the angle theta between recipient and donor water directions (treated: theta >= 120 deg,
orthogonal: 75.5-104.5 deg, placebo: <= 60 deg), which throws away where each pair actually lies. Here every event
keeps its own theta, and the two accounts of the swap effect are fitted to the same events:

  * **directional read-out** with weight alpha: the recipient steers by a mix of its own and the donor's direction,
    so cos_own = c0 - alpha * c0 * (1 - cos theta) - linear in u = 1 - cos theta, no change at theta = 0, and at
    90 deg half the change at 180 deg;
  * **randomisation**: the swap scrambles the heading whatever the donor carries - a step, one level for
    near-identical donors (cos theta >= 0.5) and another for all others.

Reported per run and need class: intercept c0, slope b, alpha = -b / c0, the binned curve, and the difference in
residual sum of squares SSE(step) - SSE(linear) - both models have two parameters, so a positive difference favours
the directional read-out - each with a 95 % interval from resampling episodes.
"""
import argparse

import numpy as np
import pandas as pd

BINS = (0, 30, 60, 75, 105, 120, 150, 180.0001)
NEAR_IDENTICAL = 0.5          # cos theta at or above which a donor counts as the same direction (the placebo window)
DRAWS = 1000


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.full_like(v, np.nan), where=n > 0)


def events(d, steps):
    """cos theta between recipient and donor directions, u = 1 - cos theta, and the heading outcome cos_own."""
    own = unit(d[["own_dr", "own_dc"]].to_numpy(float))
    donor = unit(d[["injected_dr", "injected_dc"]].to_numpy(float))
    step = d[[f"dr_{steps}", f"dc_{steps}"]].to_numpy(float)
    moved = np.linalg.norm(step, axis=1) > 0
    cos_theta = (own * donor).sum(1)
    heading = np.where(moved, (np.nan_to_num(unit(step)) * own).sum(1), 0.0)   # standing still counts as 0
    heading[np.isnan(step).any(1)] = np.nan
    out = pd.DataFrame({"episode": d.episode.to_numpy(), "cos_theta": cos_theta, "u": 1 - cos_theta, "y": heading})
    return out.dropna().reset_index(drop=True)


def fit(u, cos_theta, y, w=None):
    """Weighted fits of the linear and the step model; returns (c0, slope, alpha, sse_step - sse_linear)."""
    w = np.ones(len(y)) if w is None else w
    sw = w.sum()
    mu, my = (w * u).sum() / sw, (w * y).sum() / sw
    suu = (w * (u - mu) ** 2).sum()
    if suu <= 0:
        return np.nan, np.nan, np.nan, np.nan
    slope = (w * (u - mu) * (y - my)).sum() / suu
    c0 = my - slope * mu
    sse_lin = (w * (y - c0 - slope * u) ** 2).sum()
    near = cos_theta >= NEAR_IDENTICAL
    sse_step = 0.0
    for group in (near, ~near):
        if (w * group).sum() > 0:
            m = (w * group * y).sum() / (w * group).sum()
            sse_step += (w * group * (y - m) ** 2).sum()
    alpha = -slope / c0 if c0 != 0 else np.nan
    return float(c0), float(slope), float(alpha), float((sse_step - sse_lin) / sw)


def bootstrap(e, rng, draws=DRAWS):
    unique, index = np.unique(e.episode.to_numpy(), return_inverse=True)
    k = len(unique)
    stats = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[index].astype(float)
        stats.append(fit(e.u.to_numpy(), e.cos_theta.to_numpy(), e.y.to_numpy(), w))
    return np.array(stats)


def summarise(path, steps, rng):
    d = pd.read_csv(path)
    rows = []
    for need in sorted(d.need.unique()):
        e = events(d[d.need == need], steps)
        if len(e) < 30:
            continue
        point = fit(e.u.to_numpy(), e.cos_theta.to_numpy(), e.y.to_numpy())
        draws = bootstrap(e, rng)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        theta = np.degrees(np.arccos(np.clip(e.cos_theta.to_numpy(), -1, 1)))
        curve = pd.Series(e.y.to_numpy()).groupby(pd.cut(theta, BINS, right=False), observed=False).agg(["mean", "size"])
        rows.append({"run": d.run.iloc[0].replace("pilot_", "").replace("_s1", ""), "need": need, "events": len(e),
                     "episodes": int(e.episode.nunique()),
                     "c0": point[0], "c0_ci": f"[{lo[0]:.2f}, {hi[0]:.2f}]",
                     "slope": point[1], "slope_ci": f"[{lo[1]:.2f}, {hi[1]:.2f}]",
                     "alpha": point[2], "alpha_ci": f"[{lo[2]:.2f}, {hi[2]:.2f}]",
                     "sse_step_minus_linear": point[3], "delta_ci": f"[{lo[3]:.4f}, {hi[3]:.4f}]",
                     "curve": "  ".join(f"{int(iv.left)}-{int(round(iv.right))}:{m:+.2f}(n{n})"
                                        for iv, (m, n) in curve.iterrows() if n > 0)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    rows = [r for p in args.csvs for r in summarise(p, args.steps, rng)]
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(out.drop(columns="curve").round(3).to_string(index=False))
    print()
    for r in rows:
        print(f"{r['run']} {r['need']}: {r['curve']}")


if __name__ == "__main__":
    main()
