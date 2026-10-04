"""Is the long-lived spawn code a spawn code, or a home code on maps where home is near spawn?

    spawn_vs_home.py --episodes-dir <pool> --pred-dir <root>/age_<a>/<run>_<ckp> --fixed-age A --out-csv <csv>

At fixed ages, dense structured maps keep the spawn cell decodable for far longer than unstructured ones (state over
shuffled state: 0.17 / 0.09 / 0.06 at ages 32 / 64 / 128 on structured tiles 64). But structured agents run
traplines - most of their drinking happens at one home water - and if that water lies near where they spawned, a code
for home would read out as a code for spawn.

This reuses the fixed-age spawn_position predictions and splits each test life by how far its home water lies from
its spawn cell (Manhattan), home being the water with the most drinking bouts by the record's age (drink_sites, the
rule verified on 250,000 rises). Strata: no drink yet; home within 4 moves of spawn; 5-9; 10 or more. Within each, the
gain is the accuracy per coordinate of c+obs minus that of c_shuffled+obs, averaged over refits, with an interval from
resampling episodes. A spawn code keeps its gain where home is far; a home code loses it there.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from rlmt_repro.drink_sites import DrinkMemory
from rlmt_repro.probing.episode_data import load_records

WATER = 1
STRATA = (("no_home", None, None), ("home_0-4", 0, 4), ("home_5-9", 5, 9), ("home_10+", 10, 10 ** 9))
PATTERN = re.compile(r"pred_fixed(\d+)_spawn_position_(c\+obs|c_shuffled\+obs)_(ridge_coord|ridge|mlp)_split(\d+)_refit(\d+)\.npz")


def home_distance(records):
    """Manhattan distance from each record's spawn cell to its home water at the record's age; -1 before any drink."""
    out = np.full(len(records), -1, dtype=np.int64)
    water_of = {}
    for i in range(len(records)):
        e, aid, age = (int(records.meta[k][i]) for k in ("episode", "agent", "age"))
        if e not in water_of:
            water_of[e] = {(int(r), int(c)) for r, c in np.argwhere(records.tiles[e] == WATER)}
        traj = records.trajectories[(e, aid)].astype(np.int64)
        rises = np.flatnonzero(np.diff(records.vitals[(e, aid)][:age + 1, 2].astype(np.int64)) > 0) + 1
        memory = DrinkMemory()
        for t in rises:
            memory.drink(int(t), traj[t - 1], water_of[e])
        home = memory.home()
        if home is not None:
            out[i] = int(np.abs(np.asarray(home[0]) - traj[0]).sum())
    return out


def cluster_interval(per_record, episodes, rng, draws=1000):
    unique, index = np.unique(episodes, return_inverse=True)
    sums, counts = np.bincount(index, per_record, len(unique)), np.bincount(index, minlength=len(unique))
    boot = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        boot.append((w @ sums) / max(w @ counts, 1))
    return np.percentile(boot, [2.5, 97.5])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--fixed-age", type=int, required=True)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--model", required=True, choices=("ridge_coord", "ridge", "mlp"),
                    help="which probe's saved predictions to read: ridge is the primary probe, mlp the robustness check")
    ap.add_argument("--min-stratum", type=int, default=50)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.pred_dir, f"pred_fixed{args.fixed_age}_spawn_position_*_{args.model}_split*_refit*.npz")))
    preds = {}
    for path in files:
        m = PATTERN.fullmatch(os.path.basename(path))
        if m is None or m.group(3) != args.model:
            continue
        z = np.load(path)
        preds.setdefault(m.group(2), []).append((z["record"], (z["pred"] == z["true"]).mean(1)))
    if set(preds) != {"c+obs", "c_shuffled+obs"}:
        raise SystemExit(f"{args.pred_dir}: need c+obs and c_shuffled+obs spawn_position predictions, found {sorted(preds)}")
    records = load_records(args.episodes_dir, "fixed", args.split_seed, args.fixed_age)
    if records.vitals is None:
        raise SystemExit(f"{args.episodes_dir}: no vitals, so no drinking history")
    record = preds["c+obs"][0][0]
    for name, fits in preds.items():
        for rec, _ in fits:
            if not np.array_equal(rec, record):
                raise SystemExit(f"{name}: the refits were scored on different test records")
    real = np.mean([acc for _, acc in preds["c+obs"]], 0)
    shuffled = np.mean([acc for _, acc in preds["c_shuffled+obs"]], 0)
    gain = real - shuffled                                  # per test record, averaged over refits
    dist = home_distance(records)[record]
    episodes = np.asarray(records.meta["episode"])[record]
    rng = np.random.default_rng(0)
    rows = []
    for name, lo, hi in STRATA:
        keep = (dist == -1) if lo is None else (dist >= lo) & (dist <= hi)
        n = int(keep.sum())
        row = {"pool": os.path.basename(os.path.normpath(args.pred_dir)), "age": args.fixed_age, "stratum": name,
               "n": n, "acc_real": np.nan, "acc_shuffled": np.nan, "gain": np.nan, "ci_low": np.nan, "ci_high": np.nan}
        if n >= args.min_stratum:
            lo_ci, hi_ci = cluster_interval(gain[keep], episodes[keep], rng)
            row.update(acc_real=float(real[keep].mean()), acc_shuffled=float(shuffled[keep].mean()),
                       gain=float(gain[keep].mean()), ci_low=float(lo_ci), ci_high=float(hi_ci))
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
