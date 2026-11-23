"""How much two changes to the trip definition would move the trips (22 Nov 2026; run on the code before them).

    trip_definition_check.py --pool LABEL=EPISODES_DIR [--pool ...] --out-csv <csv>

The trips are those probing.behaviour.excursions finds (--min-distance 4, the Methods' trips). Two parts are in
question:
  * drinks elsewhere: a trip ends at a drink at another water, but excursions looks for one only from t_away, the
    first age at least 4 tiles (Chebyshev) out. A drink elsewhere between the trip's start and t_away neither ends the
    trip nor stops it, and two such visits can make the other water the main water during the trip. Per trip:
    drink_before_away = 1 where such a drink happened;
  * the turn: excursions takes the first age at the largest Chebyshev distance from the main water within the trip.
    Per trip, the turn under each of first/last x Chebyshev/Manhattan over the ages start..end, and the return steps
    (end - turn) under each.
Writes one row per trip (<out-csv>) and one summary row per pool (<out-csv stem>_summary.csv), and prints the summary:
trips, outcome shares, the share with a drink before t_away, and on returned trips how often each turn differs from
the current one (Chebyshev, first) and by how many steps.

It was run at 32097bf, on that definition. behaviour.excursions has since changed both parts and the end: a trip with
a drink elsewhere before t_away is no trip (drink_before_away is 0 on every trip found), its turn is manh_last, and a
trip returns beside the main water rather than with it in view; the check below takes the turn excursions reports to
be one of the four.
"""
import argparse
import os

import numpy as np
import pandas as pd

from rlmt_repro.collection.intervene import TRIP_MIN_DISTANCE
from rlmt_repro.drink_sites import drinking_cells
from rlmt_repro.probing.behaviour import WATER, excursions
from rlmt_repro.probing.episode_data import load_records

TURNS = ("cheb_first", "cheb_last", "manh_first", "manh_last")


def turns(distance, start, end):
    """{first, last}: the first and the last age in start..end at the largest distance."""
    seg = distance[start:end + 1]
    top = np.flatnonzero(seg == seg.max())
    return start + int(top[0]), start + int(top[-1])


def life_trips(traj, vitals, tiles):
    """One dict per trip of excursions on this life, with the drink and turn columns of the docstring."""
    traj, vitals = np.asarray(traj, dtype=np.int64), np.asarray(vitals, dtype=np.int64)
    trips, _ = excursions(traj, vitals, tiles, TRIP_MIN_DISTANCE, 1, 10 ** 9)
    water = {(int(r), int(c)) for r, c in np.argwhere(tiles == WATER)}
    rises = np.flatnonzero(np.diff(vitals[:, 2]) > 0) + 1
    out = []
    for t in trips:
        home = np.array([t["home_row"], t["home_col"]])
        cheb, manh = np.abs(traj - home).max(1), np.abs(traj - home).sum(1)
        start, end = t["start"], t["end"]
        t_away = start + int(np.argmax(cheb[start:] >= TRIP_MIN_DISTANCE))
        before = [u for u in rises if start < u < t_away
                  and (t["home_row"], t["home_col"]) not in drinking_cells(water, traj[u - 1])]
        row = {k: t[k] for k in ("start", "apex", "end", "outcome", "home_row", "home_col")}
        row.update(t_away=t_away, drink_before_away=int(bool(before)))
        for name, dist in (("cheb", cheb), ("manh", manh)):
            first, last = turns(dist, start, end)
            row[f"{name}_first"], row[f"{name}_last"] = first, last
        if t["apex"] not in (row["cheb_first"], row["manh_last"]):
            raise SystemExit(f"excursions' apex {t['apex']} is neither recomputed turn (Chebyshev first "
                             f"{row['cheb_first']}, Manhattan last {row['manh_last']})")
        out.append(row)
    return out


def summarise(d):
    s = {"trips": len(d), **{f"share_{o}": float((d.outcome == o).mean())
                             for o in ("returned", "drank_elsewhere", "ended")},
         "share_drink_before_away": float(d.drink_before_away.mean())}
    r = d[d.outcome == "returned"]
    s["returned"] = len(r)
    for k in TURNS[1:]:
        gap = (r[k] - r["cheb_first"]).abs()
        s[f"{k}_differs"] = float((gap > 0).mean())
        s[f"{k}_gap_median_if_differs"] = float(gap[gap > 0].median()) if (gap > 0).any() else 0.0
        s[f"{k}_gap_p90_if_differs"] = float(gap[gap > 0].quantile(0.9)) if (gap > 0).any() else 0.0
        s[f"return_steps_median_{k}"] = float((r.end - r[k]).median())
    s["return_steps_median_cheb_first"] = float((r.end - r.cheb_first).median())
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", action="append", required=True, help="LABEL=EPISODES_DIR")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    rows, summary = [], []
    for spec in args.pool:
        if "=" not in spec:
            raise SystemExit(f"--pool {spec}: expected LABEL=EPISODES_DIR")
        label, path = spec.split("=", 1)
        records = load_records(path, "final", split_seed=0)   # all lives; the split is irrelevant here
        pool = []
        for (e, aid) in sorted(records.trajectories):
            for row in life_trips(records.trajectories[(e, aid)], records.vitals[(e, aid)], records.tiles[e]):
                pool.append({"pool": label, "episode": e, "agent": aid, **row})
        if not pool:
            raise SystemExit(f"{label}: no trips in {path}")
        rows += pool
        summary.append({"pool": label, **summarise(pd.DataFrame(pool))})
        print(f"{label}: {len(pool)} trips", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    out = pd.DataFrame(summary)
    out.to_csv(os.path.splitext(args.out_csv)[0] + "_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).T.to_string())


if __name__ == "__main__":
    main()
