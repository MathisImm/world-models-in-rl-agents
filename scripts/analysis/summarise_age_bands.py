"""The density ladder read inside age bands, with the refit spread that says whether a rung's position is real.

    summarise_age_bands.py <root with band_*/<run>_<ckp>/results.csv> [--target position] [--metric accuracy_per_coordinate]

Why the bands exist. A pooled probe cannot speak about an age band: a ridge or an MLP minimises total error and is
therefore dominated by whichever ages are most numerous, and those differ by rung, because on a sparse map many
lives end early. Fitting inside a band removes that, at the cost of needing far more episodes to fill the band -
which is why the collections were extended from 600 to 2400.

Why the refits exist. The 32-63 column spread from 0.77 to 1.18 across rungs on the 600-episode collections, which
could be a real ordering or could be one fit landing badly. Three refits separate them: a spread that survives
averaging is in the data, one that shrinks was in the optimiser.

The ladder is read as the ratio of the state read-out to the best observation baseline, not in percentage points,
because chance is 1/33 per coordinate on a 64 map and 1/49 on a 96 one and points do not cross map sizes. A ratio
of 1.0 means the state says no more about where the agent is than the current frame does.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

BASELINES = ("obs", "enc_obs", "tile_obs")
STATES = ("c", "h")
# The traversable area, not the whole map. playable_bounds(map_size, map_centre) gives agents a
# (map_centre + 1) square inside a void border, so a 64 map has 33^2 = 1089 cells and a 96 map 49^2 = 2401 - which
# is also why chance is 1/33 and 1/49 per coordinate. Dividing by map_size^2 understates every density by ~3.8x.
PLAYABLE = {64: 33 ** 2, 96: 49 ** 2}


def density(run):
    """Resource tiles as a share of the map, from the run name; None where the name does not encode a count."""
    size = 96 if "m96" in run or "s96" in run else 64
    hit = re.search(r"tiles(\d+)", run)
    return None if hit is None else int(hit.group(1)) / PLAYABLE[size]


def band_order(name):
    lo = int(name.replace("band_", "").split("_")[0])
    return lo


def read(root, target, metric):
    rows = []
    for band in sorted(os.listdir(root), key=band_order):
        for run_dir in sorted(os.listdir(os.path.join(root, band))):
            path = os.path.join(root, band, run_dir, "results.csv")
            if not os.path.isfile(path):
                continue
            d = pd.read_csv(path)
            d = d[(d.target == target) & (d.metric == metric) & (d.stratum == "all")]
            if d.empty:
                continue
            rows.append((band, run_dir, d))
    if not rows:
        raise SystemExit(f"no rows with target={target} metric={metric} under {root}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--target", default="position")
    ap.add_argument("--metric", default="accuracy_per_coordinate")
    ap.add_argument("--state", default="c", choices=STATES)
    args = ap.parse_args(argv)

    out = []
    for band, run_dir, d in read(args.root, args.target, args.metric):
        run = d.run.iloc[0]
        per_input = d.groupby(["input", "refit"]).value.mean().unstack("refit")
        if args.state not in per_input.index:
            continue
        have = [b for b in BASELINES if b in per_input.index]
        state = per_input.loc[args.state]
        best = per_input.loc[have].max(axis=0)          # the best baseline is chosen per refit, not across them
        ratio = state / best
        out.append({"band": band.replace("band_", ""), "run": run, "density": density(run),
                    "chance": float(d.chance.dropna().iloc[0]) if d.chance.notna().any() else np.nan,
                    "state": state.mean(), "state_sd": state.std(),
                    "baseline": best.mean(), "ratio": ratio.mean(), "ratio_sd": ratio.std(),
                    "refits": int(state.notna().sum())})
    table = pd.DataFrame(out)
    table = table.sort_values(["band", "density", "run"], key=lambda s: s.map(band_order) if s.name == "band" else s)

    pd.set_option("display.width", 200)
    print(f"target={args.target}  metric={args.metric}  state={args.state}  "
          f"ratio = state / best of {BASELINES}\n")
    for band in sorted(table.band.unique(), key=lambda b: int(b.split("_")[0])):
        part = table[table.band == band]
        print(f"--- ages {band.replace('_', '-')}")
        print(part[["run", "density", "state", "state_sd", "baseline", "ratio", "ratio_sd", "refits"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print()


if __name__ == "__main__":
    main()
