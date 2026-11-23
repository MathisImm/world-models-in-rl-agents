"""Do earlier edits of other agents in the episode change the effect of a later fade? (results tree R.14)

    prior_events_check.py --results <Paper/paper_results> --out-csv <csv>

collection/intervene.py edits each agent at most once per episode, but the up to ten agents of an episode share the
map, so an event can follow edits of other agents; "prior_events" counts them. The edit of each event is drawn
independently of the earlier ones, so they cannot favour one edit over another, but they could change the events'
population or the effect itself. This splits the main Fig. 3 fades by prior_events (0, the event first in its episode,
against 1 or more) and reports, per seed and split:

  * the outcome at alpha = 0 (the population: does an episode with earlier edits start differently);
  * the slope on alpha and the blind write against alpha = 0, with episode-bootstrap intervals (necessity.slope,
    necessity.contrast; shards pooled by necessity.pooled_runs, ended holds and shadow-drift flags kept, as the figure);
  * over all events, the interaction of alpha with prior_events (as a count) on the fade arms, from one least-squares
    fit of the outcome on alpha, prior_events and their product (necessity.partial_slopes): the change of the slope on
    alpha per earlier edit. The first event of an episode also comes early (median tick 10 against 19 on the path fade), so
    the fit is repeated with the event's tick and alpha x tick added: prior_events alone stands for timing as well.

Outcomes as in Fig. 3: the path fade (m2_path_fade, structured 64 at 2,000, seeds 1-5, needs pooled) by forward progress
over 8 follow steps (path_fade.outcomes); the main-water fade (m2_home_fade_consumption thirsty, m2_home_fade_needs hungry
and fed) by whether the first drink within 16 follow steps came at the main water (prereturn.first_drink_at_home).
A missing seed, a run without a prior_events column or a split with too few events stops the script.
"""
import argparse
import glob
import importlib.util
import os
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


nec, pf, pr = _module("necessity"), _module("path_fade"), _module("prereturn")
SEEDS = range(1, 6)
RUN = "mt2_s64_structds_tiles0064_s{s}_002000"
PATH_STEP, HOME_STEP = 8, 16
SPLITS = (("first in episode", lambda p: p == 0), ("after other edits", lambda p: p >= 1))


def shards(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no event tables match {pattern}")
    return paths


def one_run(paths):
    runs = nec.pooled_runs(paths)
    if len(runs) != 1:
        raise SystemExit(f"{paths[0]}: expected one run, got {len(runs)}")
    name, d = runs[0]
    if "prior_events" not in d.columns or d.prior_events.isna().any():
        raise SystemExit(f"{name}: no prior_events for every event")
    return name, d


def effects(values, d, rng, base):
    """The alpha = 0 mean, slope on alpha and blind - alpha = 0 per split, and the alpha x prior_events interaction."""
    arms, episodes, prior = d.arm.to_numpy(), d.episode.to_numpy(), d.prior_events.to_numpy(float)
    alpha = np.array([nec.alpha_of(a) for a in arms])
    rows = []
    for split, test in SPLITS:
        m = test(prior)
        v, a, ar, ep = values[m], alpha[m], arms[m], episodes[m]
        zero = v[(ar == "fade_000") & np.isfinite(v)]
        rows.append({**base, "split": split, "measure": "alpha = 0", "value": float(zero.mean()),
                     "ci_low": np.nan, "ci_high": np.nan, "events": int(len(zero))})
        for measure, fit in (("slope on alpha", nec.slope(v, a, ep, rng)),
                             ("blind - fade_000", nec.contrast(v, ar, ep, "blind", "fade_000", rng))):
            if fit is None:
                raise SystemExit(f"{base}: {split}: too few events for {measure}")
            rows.append({**base, "split": split, "measure": measure, "value": fit[0], "ci_low": fit[1],
                         "ci_high": fit[2], "events": fit[3]})
    ladder = np.isfinite(alpha)
    fit = nec.partial_slopes(np.where(ladder, values, np.nan),
                             [np.where(ladder, alpha, np.nan), prior, alpha * prior], episodes, rng)
    if fit is None:
        raise SystemExit(f"{base}: no interaction fit")
    point, lo, hi, n = fit[2]
    rows.append({**base, "split": "all", "measure": "alpha x prior_events", "value": point, "ci_low": lo,
                 "ci_high": hi, "events": n, "prior_mean": float(prior.mean())})
    # The same with the event's time in the episode and its product with alpha: the first event of an episode comes
    # early, so prior_events also stands for when the event happened.
    tick = d.tick.to_numpy(float)
    fit = nec.partial_slopes(np.where(ladder, values, np.nan),
                             [np.where(ladder, alpha, np.nan), prior, alpha * prior, tick, alpha * tick], episodes, rng)
    if fit is None:
        raise SystemExit(f"{base}: no time-adjusted interaction fit")
    point, lo, hi, n = fit[2]
    rows.append({**base, "split": "all", "measure": "alpha x prior_events | tick", "value": point, "ci_low": lo,
                 "ci_high": hi, "events": n, "prior_mean": float(prior.mean())})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    act2 = os.path.join(args.results, "main", "act2")
    path_dir = os.path.join(act2, "m2_path_fade", "raw", "interventions", "trained2000_fa99519")
    hfc = os.path.join(act2, "m2_home_fade_consumption", "raw", "interventions", "home_fade_consumption_c5faa79")
    hfn = os.path.join(act2, "m2_home_fade_needs", "raw", "interventions", "home_fade_needs_5d0b038")
    rng = np.random.default_rng(0)
    rows = []
    for s in SEEDS:
        run = RUN.format(s=s)
        name, d = one_run(shards(os.path.join(path_dir, f"{run}_path_fade_shard*.csv")))
        forward = pf.outcomes(d, PATH_STEP)["forward"]
        rows += effects(forward, d, rng, dict(fade="path", seed=s, need="all", outcome=f"forward, {PATH_STEP} steps"))
        for pattern in (f"{run}_home_fade_thirsty_shard*.csv", f"{run}_home_fade_hungry_fed_shard*.csv"):
            folder = hfc if "thirsty" in pattern else hfn
            name, d = one_run(shards(os.path.join(folder, pattern)))
            if not (np.allclose(d.own_dr, d.home_dr) and np.allclose(d.own_dc, d.home_dc)):
                raise SystemExit(f"{name}: the faded offset is not the main water's")
            for need, part in d.groupby("need"):
                part = part.reset_index(drop=True)
                first = pr.first_drink_at_home(part, HOME_STEP)
                rows += effects(first, part, rng, dict(fade="main water", seed=s, need=need,
                                                       outcome=f"first drink at the main water, {HOME_STEP} steps"))
    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
