"""Summarise linearised dynamics (collection/dynamics.py): persistence gains, cross gains and integration slopes.

    dynamics_summary.py <dynamics csv> [...] [--boot 500]

Per file (pilot), with episode-bootstrap intervals:

  * gain_diag: mean of the diagonal of each variable's gain (how much of a perturbation installed at t-1 is decoded at
    t) per mode (both, c_only, h_only) and decoding tensor (c, h); gain_offdiag the mean off-diagonal entry;
  * cross_diag: mean diagonal of the cross gain (e.g. position -> home water: -1 if the home offset is computed from the
    position code in a common frame, 0 if kept separately);
  * need gap: each need group minus the states with no need, for each gain, standardised to the needy states' age and
    distance-to-home strata, since needy states are the older ones and a raw split would compare ages as much as
    needs. "sated" in the rollouts means "not thirsty" and 31-67 % of those states are hungry, so the comparison is
    thirsty and hungry, each against fed (water and food both high), which separates a water-specific effect from a
    general one;
  * integration slope: least-squares slope of the decoded change over the real step (from c) on the agent's move, per
    coordinate pooled - +1 for a position code that integrates movement, -1 for an offset to a fixed place - with the
    share of variance explained. For home and nearest water only states where the target was known at t.

Rows are also split by need (thirsty, sated) at the sampled state.
"""
import argparse
import re

import numpy as np
import pandas as pd

INTEGRATION = {"position": 1.0, "home_water": -1.0, "nearest_water": -1.0}


def _weights(frame, rng, draws):
    """Resampling weights per episode, and the index that maps each row to its episode."""
    episodes, index = np.unique(frame.episode.to_numpy(), return_inverse=True)
    w = np.stack([np.bincount(rng.integers(0, len(episodes), len(episodes)), minlength=len(episodes))
                  for _ in range(draws)]).astype(float)
    return w, index, len(episodes)


def _per_episode(values, index, episodes):
    """Column sums of `values` per episode (rows x k -> episodes)."""
    out = np.zeros(episodes)
    np.add.at(out, index, values)
    return out


def _mean_interval(frame, columns, rng, draws):
    """Mean over the pooled columns, with an episode-bootstrap interval. Resampling sufficient statistics instead of
    the rows themselves: concatenating the drawn episodes for every statistic made this script quadratic and one
    summary of six pilots did not finish in 45 minutes."""
    values = frame[columns].to_numpy(float)
    if np.isnan(values).any():
        raise ValueError(f"{columns[0]}: the gain columns carry NaN; the run did not write every perturbation")
    w, index, episodes = _weights(frame, rng, draws)
    sums = _per_episode(values.sum(1), index, episodes)
    counts = _per_episode(np.full(len(values), values.shape[1], float), index, episodes)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ sums) / (w @ counts)
    return float(sums.sum() / counts.sum()), *(float(v) for v in np.nanpercentile(boot, [2.5, 97.5]))


def _slope_interval(frame, move, change, rng, draws):
    """Least-squares slope of `change` on `move` with an episode-bootstrap interval, and the variance explained. Both
    come from per-episode sums, so a draw costs five dot products instead of a concatenation."""
    w, index, episodes = _weights(frame, rng, draws)
    n = _per_episode(np.ones(len(move)), index, episodes)
    sx, sy = _per_episode(move, index, episodes), _per_episode(change, index, episodes)
    sxx = _per_episode(move * move, index, episodes)
    sxy = _per_episode(move * change, index, episodes)
    syy = _per_episode(change * change, index, episodes)
    def stats(weights):
        n_, x, y, xx, xy, yy = (weights @ v for v in (n, sx, sy, sxx, sxy, syy))
        var_x, cov = n_ * xx - x * x, n_ * xy - x * y
        var_y = n_ * yy - y * y
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(var_x > 0, cov / var_x, np.nan), np.where((var_x > 0) & (var_y > 0),
                                                                      cov ** 2 / (var_x * var_y), np.nan)
    point, r2 = (float(v) for v in stats(np.ones((1, episodes))))
    boot = stats(w)[0]
    lo, hi = (float(v) for v in np.nanpercentile(boot, [2.5, 97.5]))
    return point, lo, hi, r2


def gain_rows(d, rng, draws):
    rows = []
    pattern = re.compile(r"gain_(.+)_(both|c_only|h_only)_(c|h)_(\d)(\d)$")
    blocks = {}
    for column in d.columns:
        m = pattern.match(column)
        if m:
            blocks.setdefault(m.group(1, 2, 3), []).append((int(m.group(4)), int(m.group(5)), column))
    for (variable, mode, tensor), entries in sorted(blocks.items()):
        diag = [c for i, j, c in entries if i == j]
        off = [c for i, j, c in entries if i != j]
        value, lo, hi = _mean_interval(d, diag, rng, draws)
        rows.append({"kind": "gain", "variable": variable, "mode": mode, "tensor": tensor, "value": value,
                     "ci_low": lo, "ci_high": hi,
                     "offdiag": float(d[off].to_numpy().mean()) if off else np.nan, "n": len(d)})
    cross = {}
    for column in d.columns:
        m = re.match(r"cross_(.+)_to_(.+)_(\d)(\d)$", column)
        if m:
            cross.setdefault(m.group(1, 2), []).append((int(m.group(3)), int(m.group(4)), column))
    for (source, target), entries in sorted(cross.items()):
        diag = [c for i, j, c in entries if i == j]
        value, lo, hi = _mean_interval(d, diag, rng, draws)
        rows.append({"kind": "cross", "variable": f"{source}->{target}", "mode": "both", "tensor": "c",
                     "value": value, "ci_low": lo, "ci_high": hi, "offdiag": np.nan, "n": len(d)})
    return rows


def integration_rows(d, rng, draws):
    rows = []
    for variable, expected in INTEGRATION.items():
        prev = [f"decoded_prev_{variable}_c_{i}" for i in range(2)]
        now = [f"decoded_now_{variable}_c_{i}" for i in range(2)]
        if not set(prev + now) <= set(d.columns):
            continue
        f = d
        if variable == "home_water":
            f = d[d.home_known == 1]
        elif variable == "nearest_water":
            f = d[d.water_known == 1]
        if len(f) < 50:
            continue

        # both coordinates of an event are one pair, so an episode contributes 2 * its rows to the fit
        change = (f[now].to_numpy(float) - f[prev].to_numpy(float)).reshape(-1)
        move = f[["move_dr", "move_dc"]].to_numpy(float).reshape(-1)
        pairs = pd.DataFrame({"episode": np.repeat(f.episode.to_numpy(), 2)})
        value, lo, hi, r2 = _slope_interval(pairs, move, change, rng, draws)
        rows.append({"kind": "integration", "variable": variable, "mode": "real step", "tensor": "c",
                     "value": value, "ci_low": lo, "ci_high": hi, "offdiag": r2, "n": len(f),
                     "expected": expected})
    return rows


AGE_BINS = (0, 120, 240, 400, 10 ** 9)          # ticks lived when the state was sampled
HOME_BINS = (0, 3, 7, 15, 10 ** 9)              # Chebyshev distance to the home water


def _strata(d):
    """Age and distance-to-home strata: thirsty states are older than sated ones (median tick 473 against 318 on
    m96 struct 150), so a raw need comparison of the gains is partly a comparison of ages."""
    home = np.maximum(d.home_dr.abs(), d.home_dc.abs()).where(d.home_known == 1, -1.0)
    return (pd.cut(d.tick, AGE_BINS, labels=False, right=False).astype("Int64").astype(str)
            + "|" + pd.cut(home, HOME_BINS, labels=False, right=False).astype("Int64").astype(str))


def need_groups(d, low, high):
    """Which need each state is in. "sated" in the rollouts means "not thirsty", not "no need": it is defined on water
    alone, and 31-67 % of sated states carry food at or below the same threshold that defines thirst. Splitting it
    separates a water-specific effect from a general one:

      * thirsty - water low, food high (the rollouts' own class);
      * hungry  - water high, food low: a pressing need, but for the other resource;
      * fed     - water high and food high: the only states with no need at all.
    """
    group = pd.Series(pd.NA, index=d.index, dtype=object)
    group[d.need == "thirsty"] = "thirsty"
    sated = d.need == "sated"
    group[sated & (d.food_level <= low)] = "hungry"
    group[sated & (d.food_level >= high)] = "fed"
    return group


def need_rows(d, rng, draws, low=40, high=70):
    """Each need group against the states with no need, for every gain, standardised to age and distance strata."""
    if "tick" not in d.columns or "home_known" not in d.columns:
        raise ValueError("the need contrast needs the tick and home columns of collection/dynamics.py")
    if "food_level" not in d.columns:
        raise ValueError("the need contrast needs the food_level column of collection/dynamics.py")
    part = d.copy()
    part["group"] = need_groups(part, low, high)
    part = part[part.group.notna()]
    rows = []
    for treatment in ("thirsty", "hungry"):
        rows += _need_contrast(part[part.group.isin((treatment, "fed"))], treatment, rng, draws)
    return rows


def _need_contrast(part, treatment, rng, draws):
    part = part.copy()
    part["need"] = part.group                                   # the two groups this contrast compares
    part["stratum"] = _strata(part)
    keep = [s for s, g in part.groupby("stratum") if set(g.need) == {treatment, "fed"}]
    part = part[part.stratum.isin(keep)]
    if len(part) < 200:
        return []
    weights = part[part.need == treatment].stratum.value_counts()
    weights = weights / weights.sum()
    w, index, episodes = _weights(part, rng, draws)
    rows = []
    pattern = re.compile(r"gain_(.+)_(both|c_only|h_only)_(c|h)_(\d)(\d)$")
    blocks = {}
    for column in part.columns:
        m = pattern.match(column)
        if m and m.group(4) == m.group(5):
            blocks.setdefault(m.group(1, 2, 3), []).append(column)
    for (variable, mode, tensor), diag in sorted(blocks.items()):
        if mode != "both":
            continue
        values = part[diag].to_numpy(float).mean(1)
        per = {}
        for need in (treatment, "fed"):
            for stratum in weights.index:
                m = ((part.need == need) & (part.stratum == stratum)).to_numpy()
                per[need, stratum] = (_per_episode(np.where(m, values, 0.0), index, episodes),
                                      _per_episode(m.astype(float), index, episodes))
        def gap(weight_rows):
            out = np.zeros(len(weight_rows))
            for stratum, share in weights.items():
                means = []
                for need in (treatment, "fed"):
                    sums, counts = per[need, stratum]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        means.append((weight_rows @ sums) / (weight_rows @ counts))
                out = out + share * (means[0] - means[1])
            return out
        point = float(gap(np.ones((1, episodes)))[0])
        lo, hi = (float(v) for v in np.nanpercentile(gap(w), [2.5, 97.5]))
        rows.append({"kind": "need gap", "variable": variable, "mode": f"{treatment} - fed", "tensor": tensor,
                     "value": point, "ci_low": lo, "ci_high": hi, "offdiag": np.nan, "n": len(part)})
    return rows


def summarise(d, rng, draws):
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "")
    rows = [{"run": run, "need": "all", **r}
            for r in gain_rows(d, rng, draws) + integration_rows(d, rng, draws) + need_rows(d, rng, draws)]
    for need in ("thirsty", "sated"):
        part = d[d.need == need]
        if len(part) >= 100:
            rows += [{"run": run, "need": need, **r} for r in gain_rows(part, rng, draws) + integration_rows(part, rng, draws)]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    out = pd.concat([pd.DataFrame(summarise(pd.read_csv(p), rng, args.boot)) for p in args.csvs])
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 2000)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
