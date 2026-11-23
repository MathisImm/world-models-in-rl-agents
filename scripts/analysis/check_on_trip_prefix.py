"""Check the on_trip rule of collection/intervene.py on recorded lives (22 Nov 2026).

    check_on_trip_prefix.py --episodes-dir <episode pool> --lives N --seed S --out-csv <csv>

--eligibility on_trip decides during a rollout, from the agent's life so far (intervene.open_trip_start), whether the
agent is on a trip from its main water as the Methods define it (probing.behaviour.excursions, the trips of Fig. 2).
This checks that this equals the hindsight answer: for N lives drawn from the pool, at every age at which the agent is
at least TRIP_MIN_DISTANCE (Chebyshev) from its current main water, open_trip_start on the ages up to it must agree with
whether a trip found by excursions on the whole life covers that age (start <= age < end, or up to the end of a trip
the life ends on). Any disagreement stops the script with the life and age. Writes one row per life (ages checked, on a
trip, trips by outcome) and prints the totals.
"""
import argparse
import os

import numpy as np
import pandas as pd

from rlmt_repro.collection.intervene import TRIP_MIN_DISTANCE, open_trip_start
from rlmt_repro.drink_sites import DrinkMemory
from rlmt_repro.probing.behaviour import WATER, excursions
from rlmt_repro.probing.episode_data import load_records


def check_life(traj, vitals, tiles):
    """(ages checked, ages on a trip, trips) for one life; raises on a disagreement."""
    traj = np.asarray(traj, dtype=np.int64)
    vitals = np.asarray(vitals, dtype=np.int64)
    trips, _ = excursions(traj, vitals, tiles, TRIP_MIN_DISTANCE, 1, 10 ** 9)
    water = {(int(r), int(c)) for r, c in np.argwhere(tiles == WATER)}
    memory, levels, checked, on = DrinkMemory(), vitals[:, 2], 0, 0
    track, life = [tuple(p) for p in traj.tolist()], [tuple(v) for v in vitals.tolist()]
    for u in range(1, len(traj)):
        if levels[u] > levels[u - 1]:
            memory.drink(u, traj[u - 1], water)
        home = memory.home()
        if home is None or np.abs(traj[u] - np.asarray(home[0])).max() < TRIP_MIN_DISTANCE:
            continue
        hindsight = any(t["start"] <= u and (u < t["end"] or (t["outcome"] == "ended" and u <= t["end"]))
                        for t in trips)
        so_far = open_trip_start(track[:u + 1], life[:u + 1], tiles) is not None
        if so_far != hindsight:
            raise SystemExit(f"age {u}: on the life so far {so_far}, in hindsight {hindsight}")
        checked += 1
        on += hindsight
    return checked, on, trips


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--lives", type=int, required=True, help="lives drawn from the pool")
    ap.add_argument("--seed", type=int, required=True, help="seed of the draw")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    records = load_records(args.episodes_dir, "final", split_seed=0)   # all lives; the split is irrelevant here
    keys = sorted(records.trajectories)
    if len(keys) < args.lives:
        raise SystemExit(f"{args.episodes_dir} holds {len(keys)} lives, fewer than --lives {args.lives}")
    rng = np.random.default_rng(args.seed)
    rows = []
    for i in sorted(rng.choice(len(keys), args.lives, replace=False)):
        e, aid = keys[i]
        try:
            checked, on, trips = check_life(records.trajectories[(e, aid)], records.vitals[(e, aid)], records.tiles[e])
        except SystemExit as err:
            raise SystemExit(f"episode {e}, agent {aid}: {err}")
        outcomes = pd.Series([t["outcome"] for t in trips], dtype=object).value_counts()
        rows.append({"episode": e, "agent": aid, "ages": len(records.trajectories[(e, aid)]), "checked": checked,
                     "on_trip": on, **{f"trips_{k}": int(outcomes.get(k, 0))
                                       for k in ("returned", "drank_elsewhere", "ended")}})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"{len(out)} lives, {int(out.checked.sum())} ages at least {TRIP_MIN_DISTANCE} tiles from the main water "
          f"checked, {int(out.on_trip.sum())} on a trip, all agreeing; trips: "
          + ", ".join(f"{k} {int(out[f'trips_{k}'].sum())}" for k in ("returned", "drank_elsewhere", "ended")))


if __name__ == "__main__":
    main()
