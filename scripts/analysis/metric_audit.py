"""Chebyshev, Manhattan or Euclidean: does the choice change any label or only restate a number?

    metric_audit.py --episodes-dir <pool> [--trips <trips csv>] [--max-records 20000]

The move set is 4-connected, so the cost of travelling somewhere is its **Manhattan** distance. The view is a 3x3
square, so whether a cell is visible is **Chebyshev**. Both are used correctly in places and incorrectly in others,
and the two errors have very different consequences:

  * apex_distance in the excursions is Chebyshev, which is the smaller of the two whenever the offset is not
    axis-aligned - a (5, 5) apex reads 5 where the agent must walk 10. That only restates a number, and it
    restates it downward, so every excursion distance quoted so far is a lower bound.

  * nearest_water and nearest_foliage pick the nearest cell by **Euclidean** distance. That can select a different
    *cell* than Manhattan would - a diagonal cell at (3, 3) is 4.24 away against an axis cell at (0, 5) at 5.0,
    but the agent reaches the second in 5 steps and the first in 6. Wherever the two disagree, the labelled target
    is not the one the agent could reach soonest, and that label feeds the read-outs, the interchange, fade and
    every dwell measure built on them.

The first is a correction. The second would be a rebuild, so its size decides whether it has to happen.
"""
import argparse

import numpy as np
import pandas as pd

from rlmt_repro.probing.episode_data import first_seen_map, load_records
from rlmt_repro.probing.memory_probes import VIEW_RADIUS

MATERIALS = {"water": 1, "foliage": 4}


def audit_targets(records, material, max_records):
    """How often the Euclidean-nearest remembered cell differs from the Manhattan-nearest one."""
    cells_of, rows = {}, []
    order = np.argsort(records.meta["age"])[:max_records]
    for i in order:
        e, aid = int(records.meta["episode"][i]), int(records.meta["agent"][i])
        if e not in cells_of:
            cells_of[e] = np.argwhere(records.tiles[e] == MATERIALS[material])
        cells = cells_of[e]
        if len(cells) == 0:
            continue
        traj = records.trajectories[(e, aid)].astype(np.int64)
        age = int(records.meta["age"][i])
        first = first_seen_map(traj, records.tiles[e].shape)
        seen = first[cells[:, 0], cells[:, 1]] <= age
        if not seen.any():
            continue
        pos = np.array([records.meta["row"][i], records.meta["col"][i]], dtype=np.int64)
        d = cells[seen] - pos
        if (np.abs(d) <= VIEW_RADIUS).all(1).any():
            continue
        euc = int(np.argmin((d ** 2).sum(1)))
        man = int(np.argmin(np.abs(d).sum(1)))
        rows.append({"same_cell": euc == man,
                     "euc_manhattan": int(np.abs(d[euc]).sum()),
                     "man_manhattan": int(np.abs(d[man]).sum()),
                     "offset_gap": float(np.linalg.norm(d[euc] - d[man]))})
    return pd.DataFrame(rows)


def audit_apex(records, trips):
    """apex_distance as logged (Chebyshev) against the Manhattan distance the agent actually had to walk."""
    rows = []
    for _, t in trips.iterrows():
        key = (int(t.episode), int(t.agent))
        if key not in records.trajectories:
            continue
        traj = records.trajectories[key].astype(int)
        a = int(t.apex)
        if not 0 <= a < len(traj):
            continue
        off = traj[a] - np.array([int(t.home_row), int(t.home_col)])
        rows.append({"logged": float(t.apex_distance), "chebyshev": int(np.abs(off).max()),
                     "manhattan": int(np.abs(off).sum()), "outcome": t.outcome})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--trips", default=None)
    ap.add_argument("--max-records", type=int, default=20000)
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args(argv)
    records = load_records(args.episodes_dir, "sampled", args.split_seed)

    print("=== 2. does Euclidean pick a different cell than Manhattan? ===")
    for material in ("water", "foliage"):
        d = audit_targets(records, material, args.max_records)
        if d.empty:
            print(f"  {material}: no eligible records"); continue
        disagree = ~d.same_cell
        extra = (d.euc_manhattan - d.man_manhattan)[disagree]
        print(f"  {material:8s} n={len(d):6d}   different cell chosen: {disagree.mean():6.2%}")
        if disagree.any():
            print(f"           when they differ, the Euclidean pick is {extra.mean():.2f} steps further to walk "
                  f"(median {extra.median():.0f}, max {extra.max():.0f}); the two offsets differ by "
                  f"{d.offset_gap[disagree].mean():.1f} tiles on average")

    if args.trips:
        t = pd.read_csv(args.trips)
        d = audit_apex(records, t)
        if d.empty:
            print("\n=== 1. apex: no matching trips ==="); return
        agree = np.isclose(d.logged, d.chebyshev).mean()
        print(f"\n=== 1. apex distance: logged value is Chebyshev in {agree:.1%} of trips ===")
        print(f"  Chebyshev  mean {d.chebyshev.mean():.2f}  median {d.chebyshev.median():.0f}  "
              f"p90 {np.percentile(d.chebyshev, 90):.0f}")
        print(f"  Manhattan  mean {d.manhattan.mean():.2f}  median {d.manhattan.median():.0f}  "
              f"p90 {np.percentile(d.manhattan, 90):.0f}")
        print(f"  ratio Manhattan/Chebyshev: mean {(d.manhattan / d.chebyshev.clip(1)).mean():.2f}")
        for outcome in sorted(d.outcome.unique()):
            q = d[d.outcome == outcome]
            print(f"    {outcome:16s} n={len(q):6d}  Chebyshev median {q.chebyshev.median():.0f}  "
                  f"Manhattan median {q.manhattan.median():.0f}")


if __name__ == "__main__":
    main()
