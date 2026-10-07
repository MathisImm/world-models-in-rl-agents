"""Spawn against home across seeds: the outputs of spawn_vs_home.py side by side.

    spawn_home_summary.py <spawn_vs_home csv> [...]

Per age and stratum (how far the home water lies from the spawn cell), the gain of c+obs over c_shuffled+obs in
accuracy per coordinate of the spawn position, with its episode interval and the records, one column per pool. A spawn
code keeps its gain where home is far from spawn; a home code loses it there. Behind results tree I.3 at 2,000.
"""
import argparse

import pandas as pd

ORDER = ("no_home", "home_0-4", "home_5-9", "home_10+")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    args = ap.parse_args(argv)
    d = pd.concat([pd.read_csv(f) for f in args.csvs], ignore_index=True)
    missing = sorted(set(d.stratum) - set(ORDER))
    if missing:
        raise SystemExit(f"unknown strata {missing}")
    d["seed"] = d["pool"].str.extract(r"_s(\d+)_\d{6}$")[0]
    d["cell"] = d.apply(lambda r: f"{r.gain:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}] n {int(r.n)}", axis=1)
    pd.set_option("display.width", 250)
    for age, t in d.groupby("age"):
        print(f"\n== age {age}: spawn-position gain (accuracy per coordinate, c+obs - c_shuffled+obs)")
        print(t.pivot_table(index="stratum", columns="seed", values="cell", aggfunc="first").reindex(ORDER).to_string())


if __name__ == "__main__":
    main()
