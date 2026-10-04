"""Which cell explains a rise in water or food, read off recorded lives rather than assumed.

    harvest_rule_audit.py --episodes-dir <pool> [--max-episodes 300]

drink_sites credits a water rise at age t to the four neighbours of the position at t - 1, and a food rise to the
tile under the agent at t - 1 (NMMO's Water skill uses harvest_adjacent, its Food skill harvest). The water rule was
checked on about 250,000 rises; the food rule is new, and a wrong rule raises inside every rollout that tracks meals.
This counts, for every rise, which of the candidate cells holds the resource on the episode's starting map:

  * on the tile at t - 1, on the tile at t;
  * a four-neighbour at t - 1, a four-neighbour at t.

Foliage that has been eaten is scrub until it regrows, so the starting map is the right reference for "was ever
foliage" and the rule only needs the cell to be a foliage location. A rule that explains every rise is the one to use.
"""
import argparse

import numpy as np

from rlmt_repro.probing.episode_data import load_records
from rlmt_repro.drink_sites import NEIGHBOURS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--record-set", default="sampled")
    ap.add_argument("--max-episodes", type=int, default=300)
    args = ap.parse_args(argv)

    import nmmo.lib.material as material
    records = load_records(args.episodes_dir, args.record_set, 0)
    if records.vitals is None:
        raise SystemExit(f"{args.episodes_dir}: protocol before v3 records no vitals")
    kinds = {"water": (2, material.Water.index), "food": (1, material.Foilage.index)}
    counts = {k: {"rises": 0, "tile_prev": 0, "tile_now": 0, "adj_prev": 0, "adj_now": 0, "none": 0} for k in kinds}
    for (e, aid), vit in records.vitals.items():
        if e >= args.max_episodes:
            continue
        traj = records.trajectories[(e, aid)].astype(int)
        tiles = records.tiles[e]
        for name, (col, index) in kinds.items():
            cells = tiles == index
            for t in np.flatnonzero(np.diff(vit[:, col]) > 0) + 1:
                c = counts[name]
                c["rises"] += 1
                prev, now = traj[t - 1], traj[t]
                hit = False
                for key, pos, adj in (("tile_prev", prev, False), ("tile_now", now, False),
                                      ("adj_prev", prev, True), ("adj_now", now, True)):
                    near = [(pos[0] + dr, pos[1] + dc) for dr, dc in NEIGHBOURS] if adj else [tuple(pos)]
                    if any(0 <= r < cells.shape[0] and 0 <= q < cells.shape[1] and cells[r, q] for r, q in near):
                        c[key] += 1
                        hit = True
                c["none"] += not hit
    for name, c in counts.items():
        n = max(c["rises"], 1)
        print(f"{name:5s} rises {c['rises']:7d} | on tile t-1 {c['tile_prev'] / n:6.1%}  on tile t {c['tile_now'] / n:6.1%}"
              f"  | neighbour t-1 {c['adj_prev'] / n:6.1%}  neighbour t {c['adj_now'] / n:6.1%}  | none {c['none'] / n:6.1%}")


if __name__ == "__main__":
    main()
