"""Summarise causal interventions (collection/intervene.py): does the agent move the way the installed state says?

    summarise_interventions.py <csv> [<csv> ...]

For every experiment, need class and horizon, the alignment of the agent's displacement with
  * its own remembered-water direction (cos_own) and
  * the direction the intervention implies (cos_injected: the rotated offset for a water-offset edit, the heading of an
    agent that believes the shifted position, the donor's water direction for a swap),
plus how often it drank, as treated minus placebo with a bootstrap interval over episodes. The placebo carries every
side effect of the intervention without the directional content, so only the difference is interpretable.
"""
import sys

import numpy as np
import pandas as pd

HORIZONS = (2, 4, 8)
BOOTSTRAP = 2000


def unit(v):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 0)


def contrast(frame, values, rng, arm="treated"):
    """One arm minus placebo, bootstrapped over episodes (events of one episode are not independent)."""
    episodes = frame.episode.to_numpy()
    treated = (frame.arm == arm).to_numpy()
    keep = treated | (frame.arm == "placebo").to_numpy()
    episodes, treated, values = episodes[keep], treated[keep], values[keep]
    unique = np.unique(episodes)
    if treated.sum() < 3 or (~treated).sum() < 3:
        return np.nan, np.nan, np.nan, (np.nan, np.nan)
    point = values[treated].mean() - values[~treated].mean()
    arms = (values[treated].mean(), values[~treated].mean())
    index = np.searchsorted(unique, episodes)
    counts = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                       for _ in range(BOOTSTRAP)])
    draws = difference_draws(index, treated, values, counts)
    draws = draws[~np.isnan(draws)]
    if not len(draws):
        return point, np.nan, np.nan, arms
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), arms


def difference_draws(index, treated, values, counts):
    """Arm minus placebo for each resample of episodes, given how often each episode was drawn (draws x episodes).

    Identical to concatenating the events of the drawn episodes and taking the two means, without building the
    concatenation (which scanned every episode per pick and grew with the square of the episode count). A resample
    without events of one arm gives NaN.
    """
    n = counts.shape[1]
    sums_t = np.bincount(index[treated], weights=values[treated], minlength=n)
    sums_p = np.bincount(index[~treated], weights=values[~treated], minlength=n)
    size_t = np.bincount(index[treated], minlength=n).astype(float)
    size_p = np.bincount(index[~treated], minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts @ sums_t / (counts @ size_t) - counts @ sums_p / (counts @ size_p)


def main(paths):
    rng = np.random.default_rng(0)
    rows = []
    for path in paths:
        d = pd.read_csv(path)
        own = unit(d[["own_dr", "own_dc"]].to_numpy(float))
        injected = unit(d[["injected_dr", "injected_dc"]].to_numpy(float))
        label = f"{d.experiment.iloc[0]}{'/' + str(d.edit_target.iloc[0]) if d.get('edit_target') is not None and str(d.edit_target.iloc[0]) else ''}"
        for need in sorted(d.need.unique()):
            for horizon in HORIZONS:
                step = d[[f"dr_{horizon}", f"dc_{horizon}"]].to_numpy(float)
                keep = (~np.isnan(step).any(1)) & (d.need == need).to_numpy()
                if keep.sum() < 10:
                    continue
                move = unit(step)
                frame = d[keep]
                for metric, values in (("cos_injected", (move * injected).sum(1)[keep]),
                                       ("cos_own", (move * own).sum(1)[keep]),
                                       ("drank", d.drank.to_numpy(float)[keep])):
                    for arm in [a for a in frame.arm.unique() if a != "placebo"]:
                        point, lo, hi, means = contrast(frame, values, rng, arm)
                        rows.append({"run": d.run.iloc[0], "experiment": label, "need": need, "steps": horizon,
                                     "arm": arm, "metric": metric, "treated": means[0], "placebo": means[1],
                                     "treated-placebo": point, "ci_low": lo, "ci_high": hi,
                                     "n_treated": int((frame.arm == arm).sum()),
                                     "n_placebo": int((frame.arm == "placebo").sum())})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
