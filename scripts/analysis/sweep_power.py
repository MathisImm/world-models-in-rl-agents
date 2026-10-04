"""Power of the pre-registered sweep hypotheses for a given number of seeds, by simulation (plan P2, D2, D14).

    sweep_power.py [--sims 4000] [--seeds 3,5,8,10] [--sds 11,16,30,61]

The unit of the sweep claims is the training run, so the sample that matters is the number of seeds, and more
states per run cannot substitute for it. Runs are simulated as level mean + seed effect + residual, with the
run-to-run SD measured on identical-config replicate pairs (11-61 %pt on the position advantage, median 16) split
between a shared seed effect and a residual. Each hypothesis is tested the way P2 pre-registers it:

  * H1 / H2 - slope of the run-level advantage on log tile density (resource) or on regrowth, with seed fixed
    effects (the seed-paired model of D14); structured maps only reach tiles 16-30, so H1 is also run on that range;
  * H3 - the same slope for the tile-type advantage, with its own, much smaller replicate spread;
  * H4 - difference of the slopes between the two map types, for a structured slope at a fraction of the
    unstructured one;
  * adjacent levels - paired t-test of neighbouring levels, the comparison the sweep cannot be expected to resolve.

Effect curves are the measured ones: the published resource sweep at 10,000 updates and stage A at 1,000, and the
published regrowth sweep mapped in order onto the grid's five regrowth levels. Holm across H1-H5 is covered by
reporting alpha = 0.01 as the worst case next to 0.05.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

GRID_TILES = np.array([16, 20, 25, 30, 50, 80, 160])
STRUCTURED_TILES = np.array([16, 20, 25, 30])
RESOURCE_CURVES = {  # position advantage (%pt), map 48 unstructured
    "published_10k": ((20, 30, 40, 50, 80, 160), (65.7, 28.5, 12.2, 4.9, -37.3, -120.6)),
    "stageA_1k": ((20, 40, 160), (99.1, 45.8, -107.2)),
}
REGROWTH_LEVELS = np.array([0.01, 0.05, 0.10, 0.15, 0.20])
REGROWTH_POSITION = np.array([112.0, 60.8, 28.5, 11.4, 9.5])   # published jobs 310, 311, 272, 312, 313 in order
REGROWTH_TYPE = np.array([-0.09, 0.51, 0.54, 1.02, 0.90])      # tile-type advantage on the same runs
TYPE_SDS = (0.3, 0.5, 1.0)                                      # replicate spread of the type advantage ~0.5 %pt


def resource_curve(name, tiles):
    x, y = RESOURCE_CURVES[name]
    return np.interp(np.log(tiles), np.log(x), y)               # clamped outside the measured range


def draw(means, seeds, sd, seed_share, sims, rng):
    """(sims, seeds, levels) run-level outcomes: level mean + seed effect + residual, total SD `sd`."""
    tau, sigma = sd * np.sqrt(seed_share), sd * np.sqrt(1 - seed_share)
    return (means[None, None, :] + tau * rng.standard_normal((sims, seeds, 1))
            + sigma * rng.standard_normal((sims, seeds, len(means))))


def slope_t(y, x, paired=True):
    """t of the slope of y on x per simulation; seed fixed effects when paired, independent runs otherwise.
    Returns (slope, se, df)."""
    sims, seeds, levels = y.shape
    xc = x - x.mean()
    sxx = seeds * (xc ** 2).sum()
    centre = y.mean(2, keepdims=True) if paired else y.mean((1, 2), keepdims=True)
    yc = y - centre
    slope = (yc * xc).sum((1, 2)) / sxx
    resid = yc - slope[:, None, None] * xc
    df = seeds * levels - (seeds + 1 if paired else 2)
    se = np.sqrt((resid ** 2).sum((1, 2)) / df / sxx)
    return slope, se, df


def slope_power(means, x, seeds, sd, seed_share, alpha, sims, rng, paired=True):
    slope, se, df = slope_t(draw(means, seeds, sd, seed_share, sims, rng), x, paired)
    return float((np.abs(slope / se) > stats.t.ppf(1 - alpha / 2, df)).mean())


def interaction_power(means, x, fraction, seeds, sd, seed_share, alpha, sims, rng):
    """Power to detect that the structured slope is `fraction` of the unstructured one."""
    other = means.mean() + fraction * (means - means.mean())
    b1, s1, d1 = slope_t(draw(means, seeds, sd, seed_share, sims, rng), x)
    b2, s2, d2 = slope_t(draw(other, seeds, sd, seed_share, sims, rng), x)
    t = (b1 - b2) / np.sqrt(s1 ** 2 + s2 ** 2)
    return float((np.abs(t) > stats.t.ppf(1 - alpha / 2, d1 + d2)).mean())


def adjacent_power(means, seeds, sd, seed_share, alpha, sims, rng):
    """Median and minimum power of paired t-tests between neighbouring levels."""
    y = draw(means, seeds, sd, seed_share, sims, rng)
    d = np.diff(y, axis=2)                                        # seed effects cancel within a seed
    t = d.mean(1) / (d.std(1, ddof=1) / np.sqrt(seeds))
    power = (np.abs(t) > stats.t.ppf(1 - alpha / 2, seeds - 1)).mean(0)
    return float(np.median(power)), float(power.min())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--seeds", default="3,5,8,10")
    ap.add_argument("--sds", default="11,16,30,61")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(20260914)
    seeds_list = [int(s) for s in args.seeds.split(",")]
    rows = []
    for share in (0.0, 0.5):
        for alpha in (0.05, 0.01):
            for n in seeds_list:
                for sd in [float(v) for v in args.sds.split(",")]:
                    base = {"seed_share": share, "alpha": alpha, "seeds": n, "sd": sd}
                    for name in RESOURCE_CURVES:
                        m = resource_curve(name, GRID_TILES)
                        rows.append({**base, "test": f"H1 slope, unstructured ({name})",
                                     "power": slope_power(m, np.log(GRID_TILES), n, sd, share, alpha, args.sims, rng)})
                        ms = resource_curve(name, STRUCTURED_TILES)
                        rows.append({**base, "test": f"H1 slope, tiles 16-30 only ({name})",
                                     "power": slope_power(ms, np.log(STRUCTURED_TILES), n, sd, share, alpha, args.sims, rng)})
                        med, low = adjacent_power(m, n, sd, share, alpha, args.sims, rng)
                        rows.append({**base, "test": f"adjacent levels, median ({name})", "power": med})
                    rows.append({**base, "test": "H2 slope, regrowth",
                                 "power": slope_power(REGROWTH_POSITION, REGROWTH_LEVELS, n, sd, share, alpha, args.sims, rng)})
                    for frac in (0.5, 0.75):
                        rows.append({**base, "test": f"H4 slope difference, structured at {frac:g}x (regrowth)",
                                     "power": interaction_power(REGROWTH_POSITION, REGROWTH_LEVELS, frac, n, sd, share,
                                                                alpha, args.sims, rng)})
                for tsd in TYPE_SDS:
                    rows.append({"seed_share": share, "alpha": alpha, "seeds": n, "sd": tsd, "test": "H3 type slope, regrowth",
                                 "power": slope_power(REGROWTH_TYPE, REGROWTH_LEVELS, n, tsd, share, alpha, args.sims, rng)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    for share in (0.5, 0.0):
        for alpha in (0.01, 0.05):
            sub = out[(out.seed_share == share) & (out.alpha == alpha)]
            print(f"\n=== power, alpha {alpha} ({'Holm worst case' if alpha == 0.01 else 'unadjusted'}), "
                  f"seed share of the run-to-run variance {share}")
            print(sub.pivot_table(index=["test", "sd"], columns="seeds", values="power").round(2).to_string())


if __name__ == "__main__":
    main()
