"""Behaviour along training: the excursion summaries of every checkpoint, side by side per seed.

    behaviour_curve.py <excursions csv> [...] [--metrics share_returned,share_drank_elsewhere,...]

Reads the summary files of behaviour --design excursions (one per run and checkpoint; the trip-level metrics with a
bootstrap interval over lives) and prints, per metric, checkpoint by seed: the mean [interval] and the trips per life.
Behind results tree I.5.e: when returns to the main water appear during training, against the memory curve (I.5) and
the pre-return patch (L2.5.b).
"""
import argparse
import re

import pandas as pd

DEFAULT = "share_returned,share_drank_elsewhere,share_ended,return_steps,efficiency,retrace_share,novel_share"


def load(csvs):
    """The trip-level summary rows (unit trips, every distance, split and thirst) of excursion files, with map and seed
    columns; refuses two files for the same map, seed and checkpoint."""
    d = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
    d = d[(d.unit == "trips") & (d.distance.astype(str) == "all") & (d.split.astype(str) == "all")
          & (d.thirst.astype(str) == "all")]
    if d.empty:
        raise SystemExit("no trip-level summary rows (unit trips, distance/split/thirst all) in these files")
    d["seed"] = d.run.map(lambda r: re.search(r"_s(\d+)$", r).group(1))
    # runs of different networks with the same seed (B and its memoryless control, 2026-10-07) stay apart
    d["map"] = d.run.map(lambda r: re.sub(r"_s\d+$", "", r).replace("mt2_s64_", "").replace("mt2_t1_", ""))
    dup = d.groupby(["map", "seed", "ckp", "metric"]).size()
    if (dup > 1).any():
        raise SystemExit(f"two files give the same map, seed and checkpoint:\n{dup[dup > 1]}")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--metrics", default=DEFAULT)
    args = ap.parse_args(argv)
    d = load(args.csvs)
    metrics = args.metrics.split(",")
    missing = sorted(set(metrics) - set(d.metric))
    if missing:
        raise SystemExit(f"metrics not in the files: {missing}; present: {sorted(set(d.metric))}")
    pd.set_option("display.width", 220)
    for m in metrics:
        t = d[d.metric == m].copy()
        t["cell"] = t.apply(lambda r: f"{r.value:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]", axis=1)
        print(f"\n== {m}")
        print(t.pivot_table(index="ckp", columns=["map", "seed"], values="cell", aggfunc="first").to_string())
    trips = d[d.metric == metrics[0]].assign(per_life=lambda x: x.n / x.n_lives)
    print("\n== trips per life (lives with a trip)")
    print(trips.pivot_table(index="ckp", columns=["map", "seed"], values="per_life").round(1).to_string())


if __name__ == "__main__":
    main()
