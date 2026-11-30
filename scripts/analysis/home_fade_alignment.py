"""The main-water fade of Fig. 3c by how the main water lies relative to the recent path (results tree II.2.d, R.15).

    home_fade_alignment.py --results <Paper/paper_results> --out-csv <csv>

The read-outs of the main-water offset and the 8-step path offset overlap (edit_crosstalk.py: a one-tile main-water edit
moves the decoded path offset by 0.4-1.0 tiles), so where the two offsets are collinear an edit of one is nearly an
edit of the other. collection/intervene.py --max-path-collinearity C restricts events to |cos| <= C; the Fig. 3c runs
did not set it. The rule depends on the state at the event only, before the edit is drawn, so restricting the collected
events by the same |cos| (necessity.path_alignment: main-water offset against the 8-step path offset) is equivalent.

Per seed, need and alignment bin (necessity.ALIGNMENT_BINS: apart < 0.5, partly aligned 0.5-0.9, collinear >= 0.9, and
"all"), the Fig. 3c outcome, whether the first drink within 16 follow steps came at the main water
(prereturn.first_drink_at_home): the alpha = 0 mean, the slope on alpha and the blind write against alpha = 0, with
episode-bootstrap intervals (necessity.slope, necessity.contrast). Events as the figure: since 27 Nov 2026 the fade on
trips (m2_home_fade_trip, home_fade_trip_367a041: thirsty, and hungry and fed, eight shards each; before, the per-life
runs m2_home_fade_consumption and m2_home_fade_needs), structured 64 at 2,000, seeds 1-5, ended holds and shadow-drift
flags kept. A missing seed, a run without the offsets or a cell with too few events for a fit is reported, not filled.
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


nec, pr = _module("necessity"), _module("prereturn")
SEEDS = range(1, 6)
RUN = "mt2_s64_structds_tiles0064_s{s}_002000"
STEP = 16


def one_run(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no event tables match {pattern}")
    runs = nec.pooled_runs(paths)
    if len(runs) != 1:
        raise SystemExit(f"{pattern}: expected one run, got {len(runs)}")
    name, d = runs[0]
    if not (np.allclose(d.own_dr, d.home_dr) and np.allclose(d.own_dc, d.home_dc)):
        raise SystemExit(f"{name}: the faded offset is not the main water's")
    return name, d


def cell_rows(part, rng, base):
    """alpha = 0 mean, slope on alpha and blind - alpha = 0 of the first drink at the main water on one cell."""
    v = pr.first_drink_at_home(part, STEP)
    arms, episodes = part.arm.to_numpy(), part.episode.to_numpy()
    alpha = np.array([nec.alpha_of(a) for a in arms])
    rows = [{**base, "measure": "alpha = 0", "value": float(v[arms == "fade_000"].mean())
             if (arms == "fade_000").any() else np.nan, "ci_low": np.nan, "ci_high": np.nan,
             "events": int((arms == "fade_000").sum())}]
    for measure, fit in (("slope on alpha", nec.slope(v, alpha, episodes, rng)),
                         ("blind - fade_000", nec.contrast(v, arms, episodes, "blind", "fade_000", rng))):
        rows.append({**base, "measure": measure, "value": fit[0] if fit else np.nan,
                     "ci_low": fit[1] if fit else np.nan, "ci_high": fit[2] if fit else np.nan,
                     "events": fit[3] if fit else int(len(part))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    act2 = os.path.join(args.results, "main", "act2")
    ht = os.path.join(act2, "m2_home_fade_trip", "raw", "interventions", "home_fade_trip_367a041")
    rng = np.random.default_rng(0)
    rows = []
    for s in SEEDS:
        run = RUN.format(s=s)
        for pattern in (os.path.join(ht, f"{run}_home_fade_thirsty_shard*.csv"),
                        os.path.join(ht, f"{run}_home_fade_hungry_fed_shard*.csv")):
            name, d = one_run(pattern)
            if np.isnan(nec.path_alignment(d)).all():
                raise SystemExit(f"{name}: no event with a defined alignment")
            for need, part in d.groupby("need"):
                part = part.reset_index(drop=True)
                a = nec.path_alignment(part)
                rows += cell_rows(part, rng, dict(seed=s, need=need, alignment="all", share=1.0))
                for label, low, high in nec.ALIGNMENT_BINS:
                    m = (a >= low) & (a < high)
                    rows += cell_rows(part[m].reset_index(drop=True), rng,
                                      dict(seed=s, need=need, alignment=label, share=float(m.mean())))
    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
