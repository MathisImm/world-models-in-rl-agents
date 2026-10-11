"""Training curves of several maps side by side, in Fig. 2d's measures (10 October; reads the structured-45 curve).

    training_curve_maps.py --map LABEL=REFIT_GLOB:EXCURSION_GLOB [--map ...] [--targets past_offset_8:16,past_offset_16:32]

For each target and age: the within-bin gain beyond 8 views averaged with equal weight over the bins common to every
network of every map given (refit_summary.well_sampled_bins: 100 test records at every checkpoint, from 2 tiles up;
the rule of Fig. 2d and e), per checkpoint as mean [min, max] over seeds; then the share of trips returning to the main
water per checkpoint (behaviour_curve). REFIT_GLOB matches the per-seed refit files with {target} and {age} left in
(e.g. ".../refit/s45_s?_{target}_age{age}.csv"). A glob that matches nothing, or no common bin, stops the script.
"""
import argparse
import glob
import importlib.util
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs, bc = _module("refit_summary"), _module("behaviour_curve")
EDGE = 2


def found(pattern):
    f = sorted(glob.glob(pattern))
    if not f:
        raise SystemExit(f"nothing matches {pattern}")
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", action="append", required=True)
    ap.add_argument("--targets", default="past_offset_8:16,past_offset_16:32")
    ap.add_argument("--last", type=int, default=2000)
    args = ap.parse_args(argv)
    maps = {}
    for spec in args.map:
        label, rest = spec.split("=", 1)
        refit, exc = rest.split(":", 1)
        maps[label] = (refit, exc)
    for spec in args.targets.split(","):
        target, age = spec.split(":")
        tables = {(m, f): pd.read_csv(f) for m, (refit, _) in maps.items()
                  for f in found(refit.format(target=target, age=age))}
        common = set.intersection(*(set(rs.well_sampled_bins(t, "obs_hist8")) for t in tables.values()))
        bins = sorted(b for b in common if float(b.split("-")[0].rstrip("+")) >= EDGE)
        if not bins:
            raise SystemExit(f"{target} at age {age}: no common bin from {EDGE} tiles with 100 test records")
        rows = []
        for (m, f), t in tables.items():
            seed = int(re.search(r"_s(\d+)_", os.path.basename(f)).group(1))
            g = rs.bin_mean_gain(t, "obs_hist8", "balanced", bins=bins)
            rows.append(g.assign(map=m, seed=seed))
        d = pd.concat(rows)
        d = d[(d.ckp > 0) & (d.ckp <= args.last)]
        cell = d.groupby(["map", "ckp"]).gain.agg(
            lambda v: f"{v.mean():+.2f} [{v.min():+.2f},{v.max():+.2f}]")
        print(f"\n{target} at age {age}, gain beyond 8 views within {', '.join(bins)} tiles (mean [min, max] over seeds)")
        print(cell.unstack("map").to_string())
    exc = bc.load([f for _, (_, e) in maps.items() for f in found(e)])
    exc = exc[(exc.metric == "share_returned") & (exc.ckp > 0) & (exc.ckp <= args.last)]
    print("\nshare of trips returning to the main water (mean [min, max] over seeds)")
    print(exc.groupby(["map", "ckp"]).value.agg(lambda v: f"{v.mean():.2f} [{v.min():.2f},{v.max():.2f}]")
          .unstack("map").to_string())


if __name__ == "__main__":
    main()
