"""Pre-return patches: does the perceived body level move when the agent turns home?

    prereturn.py <obs_patch csv> [<obs_patch csv> ...] [--steps 4,8,16] [--draws 2000] [--pool]

Rows come from collection/intervene.py --experiment obs_patch --eligibility pre_return --replay: each life is first
run without intervention to find when the agent turns back toward its main water (the water cell drunk from in the
most bouts so far), and the replayed run patches the agent's own water (or food) value --lead-steps before that turn
(after it, for negative leads) for --patch-steps steps. Arms: "treated" (the variable patched), "noop" (written with its
true value) and "food" (the food value patched instead: specificity).

Per follow step k: how much closer the agent gets to its main water, |home| - |home - displacement_k| (Manhattan,
tiles), and whether it drank or ate within the follow window (with --within also within the first k follow steps,
drank_k and ate_k, from the per-step gains, whether it has stood at the main water by step k, reached_k, and whether its
first drink came there, drank_at_home_k; 15 Oct); for every arm the mean and, for treated and food, the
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

from rlmt_repro.replay_events import agreed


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


def consumed(d, kind, k):
    """1 where the agent gained water (food) on any of the first k follow steps, from the per-step gain columns (the
    rule of obs_patch.consumed; files from intervene.py 18c7091 on)."""
    cols = [f"{kind}_gain_{j}" for j in range(1, k + 1)]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise SystemExit(f"no per-step consumption columns {missing[:2]}...: file written before intervene.py 18c7091")
    return (d[cols].fillna(0.0).to_numpy(float).sum(axis=1) > 0).astype(float)


def at_home(d, k, toward="home", prefix=""):
    """1 where the agent stands at the main water after follow step k (k = 0: at the patch start): the main-water cell
    is one of its four neighbours, the cells it drinks from (rlmt_repro.drink_sites; 15 Oct, Mathis: the drinkable rule,
    replacing within one tile with diagonals, from which an agent cannot drink; the main water is a single tile in the
    middle half of events on every map, so its lake adds nothing, lake_arrival.py); 0 where it does not or the life has
    ended (no displacement)."""
    home = d[[f"{toward}_dr", f"{toward}_dc"]].to_numpy(float)
    disp = (np.zeros_like(home) if k == 0 else d[[f"{prefix}dr_{k}", f"{prefix}dc_{k}"]].to_numpy(float))
    with np.errstate(invalid="ignore"):
        return (np.abs(home - disp).sum(1) == 1).astype(float)


def reached(d, k, toward="home"):
    """1 where the agent has stood at the main water on any of the first k follow steps (first arrival: it does not
    fall when the agent leaves again, 15 Oct)."""
    return np.max([at_home(d, j, toward) for j in range(1, k + 1)], axis=0)


def first_drink_at_home(d, k):
    """1 where the agent's first drink within the first k follow steps came at the main water, 0 where it came elsewhere
    or the agent did not drink; drank_k minus this is drinking elsewhere. A gain at step j is a drink taken from the
    cell of step j - 1 (rlmt_repro.drink_sites), so that cell is placed. Every follow step up to k needs its gain and
    displacement columns."""
    gains = np.stack([d[f"water_gain_{j}"].fillna(0.0).to_numpy(float) > 0 for j in range(1, k + 1)], axis=1)
    home = np.stack([at_home(d, j - 1) for j in range(1, k + 1)], axis=1)
    first = gains.argmax(axis=1)
    return (gains.any(axis=1) & (home[np.arange(len(d)), first] > 0)).astype(float)


def curves(d, max_step, toward="home"):
    """Per arm and follow step 1..max_step, the share of events that have reached the main water, drunk, drunk first
    at the main water and eaten (means only; Fig. 4a's every-step curves, 15 Oct; intervals come from summarise at
    chosen steps)."""
    if "noop" not in set(d.arm):
        raise SystemExit("no noop arm to compare with")
    rows = []
    for k in range(1, max_step + 1):
        values = {"reached": reached(d, k, toward), "drank": consumed(d, "water", k), "ate": consumed(d, "food", k),
                  "drank_at_home": first_drink_at_home(d, k)}
        for arm in sorted(set(d.arm)):
            m = (d.arm == arm).to_numpy()
            rows.append({"step": k, "arm": arm, "events": int(m.sum()),
                         **{name: float(v[m].mean()) for name, v in values.items()}})
    return pd.DataFrame(rows)


def arrival_table(d, steps, rng, draws, toward="home", measure="reached"):
    """Per follow step k: the share that has reached the main water by k (measure "reached"; needs only the
    displacement columns) or has drunk from any water by k ("drank", the per-step gains; 17 Oct, Fig. 4d takes both
    measures of Fig. 4b), treated and noop, and treated minus noop with an interval from resampling episodes."""
    arms, episodes = d.arm.to_numpy(), d.episode.to_numpy()
    if not {"treated", "noop"} <= set(arms):
        raise SystemExit("arrival_table needs a treated and a noop arm")
    if measure not in ("reached", "drank"):
        raise SystemExit(f"arrival_table: unknown measure {measure}")
    rows = []
    for k in steps:
        v = reached(d, k, toward) if measure == "reached" else consumed(d, "water", k)
        diff, lo, hi = difference(v, arms, episodes, "treated", "noop", rng, draws)
        rows.append({"step": k, "treated": float(v[arms == "treated"].mean()), "noop": float(v[arms == "noop"].mean()),
                     "minus_noop": diff, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def summarise(d, steps, rng, draws, toward="home", within=False):
    """within: also drank_k / ate_k, drinking and eating within the first k follow steps (raises on files without the
    per-step gains), reached_k, at the main water by step k, and drank_at_home_k, the first drink at the main water."""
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
    if within:
        for k in steps:
            measures[f"drank_{k}"], measures[f"ate_{k}"] = (consumed(d, kind, k) for kind in ("water", "food"))
            measures[f"reached_{k}"] = reached(d, k, toward)
            measures[f"drank_at_home_{k}"] = first_drink_at_home(d, k)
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


def pooled(paths, agreed_only=True):
    """One frame from the parts of one run, episodes re-keyed by file; refused unless the parts agree on the design.
    Of a replayed run only the events whose replay agreed with the unintervened run up to them (replay_events.agreed;
    23 Nov 2026), unless agreed_only is False."""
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
    d = pd.concat(frames, ignore_index=True)
    return agreed(d, " + ".join(paths)) if agreed_only else d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--toward", choices=("home", "own"), default="home",
                    help="home: the main water; own: the event's target (the main foliage in foliage files)")
    ap.add_argument("--pool", action="store_true", help="the files are parts of one run: analyse them together")
    ap.add_argument("--within", action="store_true",
                    help="also drinking and eating within the first k follow steps (drank_k, ate_k), from the per-step "
                         "gains")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",")]
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 200)
    parts = [(" + ".join(args.csvs), pooled(args.csvs, agreed_only=False))] if args.pool else \
        [(p, pd.read_csv(p)) for p in args.csvs]
    for path, raw in parts:
        d = agreed(raw, path)
        print(f"== {path}: {d.arm.value_counts().to_dict()}"
              + (f"; replay agreed up to the event in {raw.replay_prefix_ok.mean():.1%}, only those analysed"
                 if len(d) < len(raw) or raw.replay_prefix_ok.notna().all() else ""))
        table, natural = summarise(d, steps, rng, args.draws, args.toward, args.within)
        print(table.round(3).to_string(index=False))
        if len(natural):
            print(natural.round(3).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
