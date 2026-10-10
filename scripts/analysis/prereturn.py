"""Pre-return patches: does the perceived body level move when the agent turns home?

    prereturn.py <obs_patch csv> [<obs_patch csv> ...] [--steps 4,8,16] [--draws 2000] [--pool]

Rows come from collection/intervene.py --experiment obs_patch --eligibility pre_return --replay: each life is first
run without intervention to find when the agent turns back toward its main water (the water cell drunk from in the
most bouts so far), and the replayed run patches the agent's own water (or food) value --lead-steps before that turn
(after it, for negative leads) for --patch-steps steps. Arms: "treated" (the variable patched), "noop" (written with its
true value) and "food" (the food value patched instead: specificity).

Per follow step k: how much closer the agent gets to its main water, |home| - |home - displacement_k| (Manhattan,
tiles), and whether it drank or ate within the follow window; for every arm the mean and, for treated and food, the
difference from noop with an interval from resampling episodes. Also treated minus the agent's own natural run (the
"cf_" displacement of the replay), and the share of events whose replay agreed with the natural run up to the event.

--toward own measures "closer" toward the event's own target instead of the main water (home): for the foliage
variants (resource foliage; obs_patch rows leave edit_target empty) the target is the main foliage (the site eaten from in the most bouts), while
"home" stays the main water in every file, so a foliage file scored toward home measures approach to water
(2026-10-06). A foliage file is refused with --toward home. The hunger (or food-satiety) patch is the arm named "food"
- "treated" always patches the water value.

--pool: the files are parts of one run (a shard stopped by the time limit and its continuation over the remaining
episodes, intervene.py --first-episode): they are analysed together, with episodes re-keyed by file, and refused
unless they agree on run, checkpoint and design.

Reproduces the pilot numbers of 5 October (m64 / m96, thirst 12 steps before the turn: +4.1 / +5.7 tiles closer at
8 steps, drinking +25 / +48 points), which were first computed inline.
"""
import argparse

import numpy as np
import pandas as pd


def closer(d, k, prefix="", toward="home"):
    home = d[[f"{toward}_dr", f"{toward}_dc"]].to_numpy(float)
    disp = d[[f"{prefix}dr_{k}", f"{prefix}dc_{k}"]].to_numpy(float)
    return np.abs(home).sum(1) - np.abs(home - disp).sum(1)


def difference(values, arms, episodes, arm, reference, rng, draws):
    keep = np.isfinite(values) & np.isin(arms, (arm, reference))
    v, a, e = values[keep], arms[keep] == arm, episodes[keep]
    if a.sum() == 0 or (~a).sum() == 0:
        return np.nan, np.nan, np.nan
    unique, index = np.unique(e, return_inverse=True)
    sums = np.stack([np.bincount(index, v * a, len(unique)), np.bincount(index, v * ~a, len(unique))])
    counts = np.stack([np.bincount(index, a, len(unique)), np.bincount(index, ~a, len(unique))])
    boot = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        boot.append((sums[0] @ w) / (counts[0] @ w) - (sums[1] @ w) / (counts[1] @ w))
    return v[a].mean() - v[~a].mean(), *np.percentile(boot, [2.5, 97.5])


def summarise(d, steps, rng, draws, toward="home"):
    for column in ("arm", "episode", "home_dr", "home_dc", "drank", "ate", "resource"):
        if column not in d.columns:
            raise SystemExit(f"no {column} column: not a pre-return obs_patch csv")
    if "noop" not in set(d.arm):
        raise SystemExit("no noop arm to compare with")
    arms, episodes = d.arm.to_numpy(), d.episode.to_numpy()
    if set(d.resource.dropna()) - {"water", "foliage"} or d.resource.isna().any():
        raise SystemExit(f"resource must be water or foliage on every row, got {sorted(map(str, set(d.resource)))}")
    if toward == "home" and "foliage" in set(d.resource):
        raise SystemExit("a foliage pre-return file scored toward home measures approach to the main water; "
                         "use --toward own for approach to the main foliage")
    measures = {f"closer_{k}": closer(d, k, toward=toward) for k in steps}
    measures.update({"drank": d.drank.to_numpy(float), "ate": d.ate.to_numpy(float)})
    rows = []
    for name, values in measures.items():
        for arm in sorted(set(arms)):
            row = {"measure": name, "arm": arm, "mean": float(np.nanmean(values[arms == arm]))}
            if arm != "noop":
                row["minus_noop"], row["lo"], row["hi"] = difference(values, arms, episodes, arm, "noop", rng, draws)
            rows.append(row)
    natural = []
    for k in steps:
        if f"cf_dr_{k}" in d.columns:
            m = arms == "treated"
            natural.append({"step": k, "treated_minus_own_natural_run":
                            float(np.nanmean(closer(d[m], k, toward=toward) - closer(d[m], k, "cf_", toward)))})
    return pd.DataFrame(rows), pd.DataFrame(natural)


POOL_STRIDE = 10 ** 6
POOL_KEYS = ("run", "ckp", "experiment", "edit_target", "resource", "timing")


def pooled(paths):
    """One frame from the parts of one run, episodes re-keyed by file; refused unless the parts agree on the design."""
    frames = []
    for i, path in enumerate(paths):
        d = pd.read_csv(path)
        if d.episode.max() >= POOL_STRIDE:
            raise SystemExit(f"{path}: episode numbers reach {d.episode.max()}, beyond the pool stride")
        frames.append(d.assign(episode=d.episode + i * POOL_STRIDE))
    for key in POOL_KEYS:
        values = {tuple(sorted(map(str, set(f[key].dropna())))) for f in frames if key in f}   # NaN != NaN in a set
        if len(values) > 1:
            raise SystemExit(f"the files differ in {key} ({sorted(values)}); they are not one run")
    return pd.concat(frames, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--toward", choices=("home", "own"), default="home",
                    help="home: the main water; own: the event's target (the main foliage in foliage files)")
    ap.add_argument("--pool", action="store_true", help="the files are parts of one run: analyse them together")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",")]
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 200)
    parts = [(" + ".join(args.csvs), pooled(args.csvs))] if args.pool else [(p, pd.read_csv(p)) for p in args.csvs]
    for path, d in parts:
        print(f"== {path}: {d.arm.value_counts().to_dict()}"
              + (f", replay agreed up to the event in {d.replay_prefix_ok.mean():.1%}" if "replay_prefix_ok" in d else ""))
        table, natural = summarise(d, steps, rng, args.draws, args.toward)
        print(table.round(3).to_string(index=False))
        if len(natural):
            print(natural.round(3).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
