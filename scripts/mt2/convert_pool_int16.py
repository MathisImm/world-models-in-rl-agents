"""Rewrite a pool's integer observations as int16, checked value by value, next to the original.

    convert_pool_int16.py --pool <.../episodes/<run>_<ckp>/pool> --out <.../episodes/<run>_<ckp>/pool_int16>

Pools collected before 2026-10-05 store obs, obs_history and tile_obs as int64, which made them 77-96 % of the
space. Every value is an integer between 0 and 2,048, so int16 holds them exactly. Each episode file is converted,
written to --out (via a temporary name), loaded back and compared with the original field by field; any difference
stops the run. The metadata file is copied with "obs_dtype": "int16" and the source path. Nothing in --pool is
changed or removed: once the run prints VERIFIED and writes VERIFIED in --out, the original can be deleted and the
copy renamed to pool (scripts/mt2/swap_converted_pools.sh does both, for verified copies only). A rerun resumes:
files already in --out are checked again instead of rewritten.
"""
import argparse
import glob
import json
import os

import torch

from rlmt_repro.collection.collect_episodes import OBS_FIELDS, exact_int16
from rlmt_repro.probing.episode_data import META_FILES

RECORD_SETS = ("sampled", "final", "fixed")


def convert(episode):
    """A copy of one episode dict with the observation fields of every record set as int16."""
    out = dict(episode)
    out["agents"] = {}
    for aid, life in episode["agents"].items():
        new = dict(life)
        for rs in RECORD_SETS:
            if life.get(rs) is not None:
                new[rs] = {k: (exact_int16(v, f"agent {aid} {rs} {k}") if k in OBS_FIELDS else v)
                           for k, v in life[rs].items()}
        out["agents"][aid] = new
    return out


def same(a, b, where=""):
    """Equal structure and values: converted observation fields compared exactly in float64, everything else must be
    unchanged in dtype and value."""
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError(f"{where}: keys differ")
        for k in a:
            same(a[k], b[k], f"{where}/{k}")
    elif torch.is_tensor(a):
        if a.shape != b.shape:
            raise ValueError(f"{where}: shapes differ")
        if b.dtype == torch.int16 and a.dtype != torch.int16:      # a converted observation field
            if not torch.equal(a.to(torch.float64), b.to(torch.float64)):
                raise ValueError(f"{where}: values differ")
        elif a.dtype != b.dtype or not torch.equal(a, b):            # everything else is copied unchanged
            raise ValueError(f"{where}: values or dtype differ")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise ValueError(f"{where}: lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif a != b:
        raise ValueError(f"{where}: {a!r} != {b!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    pool, out = os.path.abspath(args.pool), os.path.abspath(args.out)
    if pool == out or os.path.dirname(out) != os.path.dirname(pool):
        raise SystemExit("--out must be a sibling of --pool and differ from it")
    metas = [m for m in META_FILES if os.path.exists(os.path.join(pool, m))]
    if len(metas) != 1:
        raise SystemExit(f"{pool}: expected one metadata file, found {metas}")
    meta = json.load(open(os.path.join(pool, metas[0])))
    files = sorted(glob.glob(os.path.join(pool, "episode_*.pt")))
    if len(files) != meta["episodes"]:
        raise SystemExit(f"{pool}: {len(files)} episode files, metadata declares {meta['episodes']}")
    os.makedirs(out, exist_ok=True)
    before = after = 0
    for path in files:
        target = os.path.join(out, os.path.basename(path))
        original = torch.load(path, weights_only=True)
        if not os.path.exists(target):
            torch.save(convert(original), target + ".tmp")
            os.replace(target + ".tmp", target)
        same(original, torch.load(target, weights_only=True), os.path.basename(path))
        before += os.path.getsize(path)
        after += os.path.getsize(target)
    meta.update(obs_dtype="int16", converted_from=pool)
    with open(os.path.join(out, metas[0]), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(out, "VERIFIED"), "w") as fh:
        fh.write(f"{len(files)} episode files equal to {pool} value by value; {before} -> {after} bytes\n")
    print(f"VERIFIED {pool}: {len(files)} files, {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
