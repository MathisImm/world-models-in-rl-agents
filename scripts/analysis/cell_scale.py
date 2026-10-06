"""How large do cell-state units get? Magnitudes of c per run, from the sampled records of a pool.

    cell_scale.py --episodes-dir <pool> [--episodes-dir ...] [--max-episodes 60]

Per pool: the median, 99th percentile and maximum of |c|, and the median and maximum per-unit standard deviation.
Cell units are unbounded; on B seed 2 at 2,000 they reach 889, where float32 rounding alone gives differences of 1e-3
- the reason the shadow guard of the fades is relative to the unit's size (intervene.py SHADOW_TOLERANCE, 2026-10-06).
"""
import argparse
import glob
import os

import numpy as np
import torch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", action="append", required=True)
    ap.add_argument("--max-episodes", type=int, default=60)
    args = ap.parse_args(argv)
    for pool in args.episodes_dir:
        files = sorted(glob.glob(os.path.join(pool, "episode_*.pt")))[:args.max_episodes]
        if not files:
            raise SystemExit(f"no episode files in {pool}")
        cs = []
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            for a in d["agents"].values():
                c = a["sampled"]["c"].float().numpy()
                cs.append(c.reshape(-1, c.shape[-1]))
        c = np.concatenate(cs)
        ab = np.abs(c)
        print(f"{pool}: |c| median {np.median(ab):.2f}, 99th pct {np.percentile(ab, 99):.1f}, max {ab.max():.1f}; "
              f"per-unit sd median {np.median(c.std(0)):.2f}, max {c.std(0).max():.2f}")


if __name__ == "__main__":
    main()
