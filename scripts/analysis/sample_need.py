"""How many events does an intervention contrast need? Measured on the data we have, then checked by subsampling.

    sample_need.py <csv> [<csv> ...] [--metric cos_own|cos_injected|drank] [--steps 4] [--targets 0.05,0.1,0.2]

Events from one episode are not independent: agents in the same episode share a map, a population and a moment. So
the effective sample is the event count divided by the design effect DE = 1 + (m - 1) * rho, where m is the mean
number of events per episode and rho the intra-episode correlation of the outcome (one-way random-effects ANOVA).
rho and DE are reported to describe the clustering, but the standard error is computed *cluster-robustly* from the
per-episode contributions to arm - placebo (a sandwich estimator). The DE formula treats the two arms as independent,
which they are not when they share episodes: the shared between-episode variance cancels in the difference, so it
overstates the SE exactly where clustering is strong - thirsty agents, whose few events per episode share conditions.
Per arm against the placebo:

  * ``se_cluster``    - cluster-robust standard error of arm - placebo at the current sample;
  * ``mde_80``        - the smallest difference detectable with 80 % power at alpha = 0.05, two-sided;
  * ``episodes_for_<d>`` and ``n_for_<d>`` - episodes, and events per arm at the current events per episode, needed
                        to detect a difference of d with that power (the SE scales with 1 / sqrt(episodes));

and the prediction is *tested*: episodes are subsampled at several fractions, the contrast's spread over repeated
subsamples is measured directly, and ``se_ratio`` = measured / analytic should stay near 1 at every fraction. Where
it does, the analytic numbers can be trusted for planning; where it drifts, the clustering model is wrong.
"""
import argparse

import numpy as np
import pandas as pd

Z = 1.959964 + 0.841621   # alpha = 0.05 two-sided, power = 0.8
FRACTIONS = (0.25, 0.5, 1.0)


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def outcome(d, metric, steps):
    if metric == "drank":
        return d["drank"].to_numpy(float)
    step = d[[f"dr_{steps}", f"dc_{steps}"]].to_numpy(float)
    ref = d[["own_dr", "own_dc"] if metric == "cos_own" else ["injected_dr", "injected_dc"]].to_numpy(float)
    out = (unit(step) * unit(ref)).sum(1)
    out[np.isnan(step).any(1)] = np.nan
    return out


def icc(values, episodes):
    """Intra-episode correlation by one-way random-effects ANOVA (clipped at 0) and the mean cluster size."""
    frame = pd.DataFrame({"y": values, "e": episodes})
    groups = frame.groupby("e").y
    k, n = groups.ngroups, len(frame)
    if k < 2 or n <= k:
        return 0.0, 1.0
    sizes = groups.size().to_numpy(float)
    m0 = (n - (sizes ** 2).sum() / n) / (k - 1)                      # unbalanced-ANOVA cluster size
    msb = (sizes * (groups.mean() - frame.y.mean()) ** 2).sum() / (k - 1)
    msw = ((frame.y - groups.transform("mean")) ** 2).sum() / (n - k)
    rho = (msb - msw) / (msb + (m0 - 1) * msw) if (msb + (m0 - 1) * msw) > 0 else 0.0
    return float(max(rho, 0.0)), float(sizes.mean())


def cluster_se(values, episodes, arm_mask, placebo_mask):
    """Cluster-robust SE of mean(arm) - mean(placebo): linearise the difference of two ratio means and sum the
    influence per episode, so covariance between arms sharing an episode and unequal episode sizes are both counted."""
    unique, index = np.unique(episodes, return_inverse=True)
    k = len(unique)
    n_t, n_p = arm_mask.sum(), placebo_mask.sum()
    mean_t, mean_p = values[arm_mask].mean(), values[placebo_mask].mean()
    u_t = np.bincount(index, weights=np.where(arm_mask, values - mean_t, 0.0), minlength=k) / n_t
    u_p = np.bincount(index, weights=np.where(placebo_mask, values - mean_p, 0.0), minlength=k) / n_p
    u = u_t - u_p
    return float(np.sqrt(k / (k - 1) * (u ** 2).sum())) if k > 1 else float("nan")


def analytic(values, episodes, arm_mask, placebo_mask):
    rho_t, m_t = icc(values[arm_mask], episodes[arm_mask])
    rho_p, m_p = icc(values[placebo_mask], episodes[placebo_mask])
    de_t, de_p = 1 + (m_t - 1) * rho_t, 1 + (m_p - 1) * rho_p
    var_t, var_p = values[arm_mask].var(ddof=1), values[placebo_mask].var(ddof=1)
    n_t, n_p = arm_mask.sum(), placebo_mask.sum()
    se = cluster_se(values, episodes, arm_mask, placebo_mask)
    return {"rho": (rho_t + rho_p) / 2, "design_effect": (de_t + de_p) / 2, "sd": float(np.sqrt((var_t + var_p) / 2)),
            "se_cluster": se, "mde_80": Z * se,
            "episodes": int(len(np.unique(episodes[arm_mask | placebo_mask])))}


def measured_se(values, episodes, arm_mask, placebo_mask, fraction, rng, repeats=200):
    """SD of arm - placebo over cluster-bootstrap samples of `fraction` x the number of episodes.

    Episodes are drawn with replacement and a repeated episode counts as often as it was drawn. Collapsing repeats
    (e.g. with np.isin) would turn each draw into a subsample *without* replacement of about 1 - exp(-fraction) of
    the episodes, whose spread around the full-data mean carries a finite-population shrinkage of
    sqrt((1 - q) / q) and makes the check drift below 1 as the fraction grows.
    """
    unique, index = np.unique(episodes, return_inverse=True)
    take = max(2, int(round(fraction * len(unique))))
    diffs = []
    for _ in range(repeats):
        weight = np.bincount(rng.integers(0, len(unique), size=take), minlength=len(unique))[index].astype(float)
        wa, wp = weight * arm_mask, weight * placebo_mask
        if wa.sum() >= 2 and wp.sum() >= 2:
            diffs.append((wa @ values) / wa.sum() - (wp @ values) / wp.sum())
    return (float(np.std(diffs)) if len(diffs) > 10 else np.nan), take


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--metric", default="cos_own", choices=("cos_own", "cos_injected", "drank"))
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--targets", default="0.05,0.1,0.2")
    args = ap.parse_args(argv)
    targets = [float(t) for t in args.targets.split(",")]
    rng = np.random.default_rng(0)
    rows = []
    for path in args.csvs:
        d = pd.read_csv(path)
        vals = outcome(d, args.metric, args.steps)
        keep = ~np.isnan(vals)
        d, vals = d[keep].reset_index(drop=True), vals[keep]
        for need in sorted(d.need.unique()):
            sel = (d.need == need).to_numpy()
            episodes = d.episode.to_numpy()
            placebo = sel & (d.arm == "placebo").to_numpy()
            for arm in sorted(a for a in d.arm.unique() if a != "placebo"):
                armm = sel & (d.arm == arm).to_numpy()
                if armm.sum() < 5 or placebo.sum() < 5:
                    continue
                a = analytic(vals, episodes, armm, placebo)
                row = {"run": d.run.iloc[0].replace("pilot_", "").replace("_s1", ""), "need": need, "arm": arm,
                       "n_arm": int(armm.sum()), "n_placebo": int(placebo.sum()),
                       "effect": float(vals[armm].mean() - vals[placebo].mean()), **{k: a[k] for k in
                       ("sd", "rho", "design_effect", "se_cluster", "mde_80", "episodes")}}
                for t in targets:  # SE scales with 1 / sqrt(episodes); events per arm at the current rate per episode
                    need_ep = int(np.ceil(a["episodes"] * (Z * a["se_cluster"] / t) ** 2))
                    row[f"episodes_for_{t:g}"] = need_ep
                    row[f"n_for_{t:g}"] = int(np.ceil(need_ep * armm.sum() / a["episodes"]))
                n_ep = len(np.unique(episodes[armm | placebo]))
                for f in FRACTIONS:
                    sd, take = measured_se(vals, episodes, armm, placebo, f, rng)
                    # analytic SE at this fraction: the full-sample SE scaled by sqrt(1 / f)
                    row[f"se_ratio_{f:g}"] = sd / (a["se_cluster"] / np.sqrt(f)) if sd == sd else np.nan
                rows.append(row)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"metric {args.metric} at {args.steps} steps; n_for_d = events per arm for 80 % power at alpha 0.05")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
