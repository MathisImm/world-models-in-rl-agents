"""Do the interventions move the content Act 1 measures? The read-outs they steer along against the Act 1 probe.

    readout_consistency.py --episodes-dir <pool> --readout <readout_c.npz> --config-path <cfg> --fixed-age A
                           [--fixed-age ...] [--targets past_offset_8,nearest_water,spawn_offset,water] [--split-seed 0]

Act 1 measures what c adds beyond an observation baseline X with a ridge on c joined with X (c+X) at fixed ages; the
interventions move c along a ridge read-out of c alone, fitted on all sampled records (linear_readout.py). If the
c-part of the Act 1 probe points where the intervention read-out points, the two acts are about the same content. On
the pool's records at each fixed age, per target:

  * cos(saved, c-only)  - the intervention read-out against a c-only ridge refitted on these records: how close two
    read-outs of the same kind come (the reference);
  * cos(saved, c of c+X) - the intervention read-out against the c-block of the Act 1 probe;
  * cos(c-only, c of c+X) - the same comparison on equal records.

Cosines are the principal cosines (all of them for 2-D targets) between the read-outs' weight vectors in the whitened
metric of the saved state covariance, L'W with S = LL' - the metric the edits are sized in. X is the 8-frame buffer
for path and resource offsets and the frame for the spawn offset and the water level, as in the probe rounds. The
check behind the limitation that the acts get their directions differently (2026-10-08).
"""
import argparse

import numpy as np
import yaml

from rlmt_repro.probing.episode_data import body_targets, load_records
from rlmt_repro.probing.episode_probes import probe_input, splits_of
from rlmt_repro.probing.linear_readout import fit_ridge
from rlmt_repro.probing.memory_probes import FOLIAGE, WATER, nearest_targets, past_offsets, spawn_targets

BASELINE = {"past_offset_8": "obs_hist8", "past_offset_16": "obs_hist8", "nearest_water": "obs_hist8",
            "nearest_foliage": "obs_hist8", "spawn_offset": "obs", "water": "obs"}


def target_of(records, name, env):
    if name.startswith("past_offset_"):
        return past_offsets(records, int(name.rsplit("_", 1)[1]))
    if name in ("nearest_water", "nearest_foliage"):
        y, ok, _, _ = nearest_targets(records, WATER if name == "nearest_water" else FOLIAGE)
        return y, ok
    if name == "spawn_offset":
        return spawn_targets(records, name, env["map_size"], env["map_center"])
    if name == "water":
        y = body_targets(records, "water").astype(np.float32).reshape(-1, 1)
        return y, np.ones(len(y), dtype=bool)
    raise ValueError(f"unknown target {name!r}")


def principal_cosines(a, b, chol):
    qa, _ = np.linalg.qr(chol.T @ a)
    qb, _ = np.linalg.qr(chol.T @ b)
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--readout", required=True, help="the readout_c.npz the interventions steered along")
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--fixed-age", type=int, action="append", required=True)
    ap.add_argument("--targets", default="past_offset_8,nearest_water,spawn_offset,water")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args(argv)
    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    z = np.load(args.readout, allow_pickle=True)
    if str(z["input"]) != "c":
        raise SystemExit(f"{args.readout}: a read-out on {z['input']}, expected c")
    chol = np.linalg.cholesky(z["state_cov"].astype(float))
    for age in args.fixed_age:
        rec = load_records(args.episodes_dir, "fixed", args.split_seed, age)
        c = probe_input(rec, "c", env["map_size"], env["map_center"], 16).astype(float)
        for name in args.targets.split(","):
            if f"{name}_weights" not in z.files:
                raise SystemExit(f"{args.readout}: no read-out for {name}")
            saved = z[f"{name}_weights"].astype(float)
            y, ok = target_of(rec, name, env)
            keep = np.flatnonzero(ok)
            if len(keep) < 200:
                print(f"age {age} {name}: {len(keep)} records, skipped (fewer than 200)")
                continue
            splits = splits_of(np.asarray(rec.meta["split"])[keep])
            x = probe_input(rec, f"c+{BASELINE[name]}", env["map_size"], env["map_center"], 16).astype(float)[keep]
            alone, _, _ = fit_ridge(c[keep], y[keep].astype(float), splits)
            joined, _, _ = fit_ridge(x, y[keep].astype(float), splits)
            c_part = joined[:c.shape[1]]
            fmt = lambda v: "/".join(f"{u:.2f}" for u in v)
            print(f"age {age} {name:14s} n {len(keep):6d}  cos(saved, c-only) {fmt(principal_cosines(saved, alone, chol))}  "
                  f"cos(saved, c of c+{BASELINE[name]}) {fmt(principal_cosines(saved, c_part, chol))}  "
                  f"cos(c-only, c of c+X) {fmt(principal_cosines(alone, c_part, chol))}")


if __name__ == "__main__":
    main()
