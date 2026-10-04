"""One place code, or two? Edit the memory of one resource and score both drinking and eating.

    cross_resource.py <edit csv> [<edit csv> ...] [--steps 4,8,16]

Rows come from collection/intervene.py --experiment edit with --edit-target water_offset (with --eligibility
nearest_water) or foliage_offset (with --eligibility nearest_foliage), rotated 180 degrees, arms treated / placebo.

The design is a 2x2. Each edit has an own-resource outcome and a cross-resource one:

                       drinking            eating
    water edit         own effect          cross effect
    foliage edit       cross effect        own effect

If one location code serves both needs - an "oasis" the agent returns to because staying there feeds and waters it -
then rotating either memory should move both outcomes, and the cross cells are of the same order as the own cells. If
the two resources are held separately, the cross cells are about zero while the own cells are not.

Structured maps are the clean test bed: their generator never places a resource within two tiles of another, so the
remembered water and the remembered foliage are different places and the two codes cannot be confused by geometry.

Arms are treated / placebo / sham. Reported per contrast:

  * toward_own: cosine between the displacement after k steps and the direction to the agent's own remembered cell of
    the edited resource (the rotation installs its opposite, so a treated agent that reads the edit turns away);
  * the same for the other resource, which says whether editing one memory disturbs navigation to the other.

Intervals resample episodes; both arms share them.
"""
import argparse

import numpy as np
import pandas as pd

DRAWS = 2000
RESOURCE_OUTCOME = {"water": "drank", "foliage": "ate"}
OTHER = {"water": "foliage", "foliage": "water"}
# An agent drinks from a 4-neighbour of the water but has to stand on the foliage tile to eat, so arrival and
# consumption come apart for food in a way they do not for water - and foliage depletes, so arriving is no promise
# of a meal. Scoring arrival separates "went to the wrong place" from "went to the right place and found nothing".
REACH = {"water": 1, "foliage": 0}


def toward(d, k, columns=("own_dr", "own_dc")):
    """Cosine between the displacement after k steps and a logged direction (0 for an agent that did not move)."""
    own = d[list(columns)].to_numpy(float)
    step = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    norm_own = np.linalg.norm(own, axis=1, keepdims=True)
    unit = np.divide(own, norm_own, out=np.zeros_like(own), where=norm_own > 0)
    norm = np.linalg.norm(step, axis=1)
    out = np.where(norm > 0, (step * unit).sum(1) / np.where(norm > 0, norm, 1), 0.0)
    out[np.isnan(step).any(1) | (norm_own[:, 0] == 0)] = np.nan
    return out


def arrived(d, k, resource):
    """Did the agent reach the cell it remembered - within a drink of water, or standing on the foliage?"""
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    step = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    # tiles are whole numbers, so a hair of float error must not decide an arrival
    out = (np.abs(own - step).max(1) <= REACH[resource] + 1e-9).astype(float)
    out[np.isnan(step).any(1)] = np.nan
    return out


def contrast(values, arms, episodes, rng, arm="treated", reference="placebo", draws=DRAWS):
    """One arm minus another, with an episode-bootstrap interval."""
    keep = ~np.isnan(values)
    values, arms, episodes = values[keep], arms[keep], episodes[keep]
    unique, index = np.unique(episodes, return_inverse=True)
    sums, counts = np.zeros((2, len(unique))), np.zeros((2, len(unique)))
    for a, name in enumerate((arm, reference)):
        m = arms == name
        np.add.at(sums[a], index[m], values[m])
        np.add.at(counts[a], index[m], 1)
    if counts[0].sum() == 0 or counts[1].sum() == 0:
        return None
    w = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                  for _ in range(draws)]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ sums[0]) / (w @ counts[0]) - (w @ sums[1]) / (w @ counts[1])
    point = sums[0].sum() / counts[0].sum() - sums[1].sum() / counts[1].sum()
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi), int(counts[0].sum()), int(counts[1].sum())


def summarise(d, steps, rng, path):
    if set(d.experiment) != {"edit"}:
        raise SystemExit(f"{path}: expected edit rows only")
    for column in ("ate", "resource"):
        if column not in d.columns:
            raise SystemExit(f"{path}: no '{column}' column; this needs a run from 2026-09-18 or later")
    resource = d.resource.iloc[0]
    if resource not in RESOURCE_OUTCOME:
        raise SystemExit(f"{path}: unknown resource {resource!r}")
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "")
    # With a sham arm (--sham-hold: the agent's own true value re-installed every held step) the reference that
    # matters is treated - sham, because it holds the writing fixed and changes only the information. A control
    # perturbation cannot do that: even one drawn in the read-out's complement at matched dose and rank wrecks
    # navigation far more than a rotation along the read-out's own axes, from the first step on.
    pairs = ([("treated", "sham"), ("placebo", "sham"), ("treated", "placebo")] if (d.arm == "sham").any()
             else [("treated", "placebo")])
    rows = []
    for need, part in d.groupby("need"):
        episodes, arms = part.episode.to_numpy(), part.arm.to_numpy()
        metrics = [("window", "drank", part.drank.to_numpy(float)), ("window", "ate", part.ate.to_numpy(float))]
        for k in steps:
            metrics += [(k, "toward_own", toward(part, k)), (k, "arrived", arrived(part, k, resource))]
        for step, name, values in metrics:
            cell = ("own" if RESOURCE_OUTCOME[resource] == name else "cross") if name in ("drank", "ate") else "own"
            for arm, reference in pairs:
                got = contrast(values, arms, episodes, rng, arm, reference)
                if got is None:
                    continue
                point, lo, hi, n_a, n_r = got
                rows.append({"run": run, "edited": resource, "need": need, "step": step, "metric": name,
                             "cell": cell, "arm": arm, "reference": reference, "difference": point,
                             "ci_low": lo, "ci_high": hi, "n_arm": n_a, "n_reference": n_r})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(0)
    out = pd.concat([pd.DataFrame(summarise(pd.read_csv(p), steps, rng, p)).assign(file=p) for p in args.csvs])
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
