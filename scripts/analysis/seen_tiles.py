"""How many tiles has an agent seen, by class and by how long ago? Counts for the map-versus-pointers question.

    seen_tiles.py --episodes-dir <pool> --map-size 64 --map-center 32 [--ages 16,32,64]

For every fixed-age record: the tiles of the playable area that have been in the agent's 3x3 view and are out of it
now, by class (water, grass, foliage) and by steps since last in view (1, 2-3, 4-8, 9-32, 33+), over all splits.
On B (5 October) an agent has seen about one water and one foliage tile out of view by age 16 and about two by 64:
the task offers a few pointers, not a map (paper_todo item 6; results tree X.6).
"""
import argparse
import collections

import numpy as np

from rlmt_repro.probing.episode_data import TILE_CLASSES, load_records, playable_bounds

BINS = ((1, 1), (2, 3), (4, 8), (9, 32), (33, 10 ** 9))
NAMES = ("water", "grass", "foliage")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--map-size", type=int, required=True)
    ap.add_argument("--map-center", type=int, required=True)
    ap.add_argument("--ages", default="16,32,64")
    args = ap.parse_args(argv)
    lo, hi = playable_bounds(args.map_size, args.map_center)
    for age in (int(a) for a in args.ages.split(",")):
        r = load_records(args.episodes_dir, "fixed", 0, age)
        n = len(r.meta["episode"])
        if n == 0:
            raise SystemExit(f"no fixed-age records at age {age}")
        cnt = collections.Counter()
        for i in range(n):
            e, a = r.meta["episode"][i], r.meta["agent"][i]
            traj = np.asarray(r.trajectories[(e, a)])[:age + 1]
            tiles = np.asarray(r.tiles[e])
            last = np.full(tiles.shape, -1)
            for t, (row, col) in enumerate(traj):
                last[row - 1:row + 2, col - 1:col + 2] = t
            since = np.where(last >= 0, age - last, -1)
            for material, cls in TILE_CLASSES.items():
                sel = tiles == material
                sel[:lo, :] = sel[hi + 1:, :] = False
                sel[:, :lo] = sel[:, hi + 1:] = False
                v = since[sel]
                for b, (l, h) in enumerate(BINS):
                    cnt[(NAMES[cls], b)] += int(((v >= l) & (v <= h)).sum())
        print(f"age {age}: {n} records (all splits); seen tiles out of view per recency bin 1 | 2-3 | 4-8 | 9-32 | 33+")
        for name in NAMES:
            total = sum(cnt[(name, b)] for b in range(len(BINS)))
            print(f"   {name:8s}", " | ".join(f"{cnt[(name, b)]:7d}" for b in range(len(BINS))),
                  f"  per record {total / n:.2f}")


if __name__ == "__main__":
    main()
