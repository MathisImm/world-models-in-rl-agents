"""Does an offset memory change, or only how far there is to remember? Probe errors within bins of the true distance.

    matched_distance.py --pred-root <probes/path> --config-path <cfg> --targets past_offset_8,past_offset_16
                        --model ridge --edges 2,5,8,12,20 --out-csv <csv>

Read on saved test predictions (nothing is refitted), for any probe root laid out as age_<a>/<run>_<ckp>/pred_*.npz:
probes along training, or across maps. The gain of the state over a baseline shrinks when the targets shrink - later
in training agents settle into shorter trips, and a frame buffer reads short offsets well - so a falling gain does not
by itself say the memory weakened. Binning every test record by the Manhattan length of its true offset and comparing
errors within a bin across checkpoints does: within a bin the target is matched.

Offset targets only: past_offset_<k> (true = displacement) and spawn_offset (true = class index shifted by the map
centre, read from the config). Error is the Euclidean distance between prediction and truth, as distance_error_tiles.
Bins are closed on the right: (lo, hi]; the first starts at 0 inclusive, and the last runs to infinity.

Two scores per bin: the mean error, and the share of predictions within 45 degrees of the true direction. The error
is not distribution-free: each probe is fitted on its own checkpoint's mix of distances and ridge shrinks toward the
typical value, so where long offsets become rare they are under-predicted and far bins look worse, near bins better,
with no change in the state. Direction is not shrunk, so it is the score to compare across checkpoints.

--straightness split (with --episodes-root) also splits every bin by how straight the path behind the record was:
net Manhattan displacement over moves made (stays and blocked moves not counted), over the k steps of past_offset_k
or the whole life for spawn_offset; "straight" >= the cut, "loopy" below it. A loopier path is harder to integrate at
the same net distance, so a decline that survives within "straight" is not a change in the paths.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import yaml

from rlmt_repro.probing.episode_data import load_records

PATTERN = re.compile(r"pred_fixed(\d+)_(past_offset_\d+|spawn_offset)_(.+)_(ridge|ridge_coord|mlp)_split(\d+)_refit(\d+)\.npz")


def bin_labels(edges):
    lows = (0,) + tuple(edges)
    return [f"{lo}-{hi}" if hi is not None else f"{lo}+" for lo, hi in zip(lows, tuple(edges) + (None,))]


def distance_bins(distance, edges):
    """Index of the bin of each distance: 0 for [0, e0], k for (e_{k-1}, e_k], len(edges) beyond the last edge."""
    return np.searchsorted(np.asarray(edges), distance, side="left")


def straightness(records, record, steps):
    """Net Manhattan displacement over moves made along the path behind each record (steps None: since spawn)."""
    out = np.full(len(record), np.nan)
    for j, i in enumerate(record):
        e, a, age = (int(records.meta[k][i]) for k in ("episode", "agent", "age"))
        traj = records.trajectories[(e, a)].astype(np.int64)
        path = traj[(0 if steps is None else age - steps):age + 1]
        moves = int(np.any(path[1:] != path[:-1], axis=1).sum())
        if moves:
            out[j] = np.abs(path[-1] - path[0]).sum() / moves
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--config-path", required=True, help="the run's config (map centre, for spawn_offset)")
    ap.add_argument("--targets", required=True)
    ap.add_argument("--model", required=True, choices=("ridge", "ridge_coord", "mlp"))
    ap.add_argument("--edges", required=True, help="comma-separated upper bin edges in tiles (Manhattan)")
    ap.add_argument("--straightness", required=True, choices=("none", "split"))
    ap.add_argument("--episodes-root", default=None, help="with --straightness split: <root>/<run>_<ckp>/pool")
    ap.add_argument("--straight-cut", type=float, default=None, help="with --straightness split: straight >= cut")
    ap.add_argument("--split-seed", type=int, default=None, help="with --straightness split: the probes' split seed")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    if (args.straightness == "split") != all(v is not None for v in (args.episodes_root, args.straight_cut,
                                                                      args.split_seed)):
        raise SystemExit("--episodes-root, --straight-cut and --split-seed go with --straightness split, and only there")
    targets = set(args.targets.split(","))
    edges = [int(v) for v in args.edges.split(",")]
    if edges != sorted(edges) or len(set(edges)) != len(edges):
        raise SystemExit("--edges must be strictly increasing")
    centre = yaml.safe_load(open(args.config_path))["basic"]["env"]["map_center"]
    labels = bin_labels(edges)
    rows = []
    records_of = {}
    files = sorted(glob.glob(os.path.join(args.pred_root, "age_*", "*", "pred_*.npz")))
    if not files:
        raise SystemExit(f"{args.pred_root}: no prediction files")
    for path in files:
        m = PATTERN.fullmatch(os.path.basename(path))
        if m is None or m.group(2) not in targets or m.group(4) != args.model:
            continue
        age, target, inp = int(m.group(1)), m.group(2), m.group(3)
        ckp = int(os.path.basename(os.path.dirname(path)).rsplit("_", 1)[1])
        z = np.load(path)
        pred, true = z["pred"].astype(np.float64), z["true"].astype(np.float64)
        offset = true - centre if target == "spawn_offset" else true
        err = np.linalg.norm(pred - true, axis=1)
        p_off = pred - centre if target == "spawn_offset" else pred
        angle = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p_off[:, 0], p_off[:, 1])
                                                          - np.arctan2(offset[:, 0], offset[:, 1]))))))
        moved = np.abs(offset).sum(1) > 0
        b = distance_bins(np.abs(offset).sum(1), edges)
        groups = [("all", np.ones(len(err), bool))]
        if args.straightness == "split":
            pool = os.path.join(args.episodes_root, os.path.basename(os.path.dirname(path)), "pool")
            key = (pool, age)
            if key not in records_of:
                records_of[key] = load_records(pool, "fixed", args.split_seed, age)
            steps = None if target == "spawn_offset" else int(target.rsplit("_", 1)[1])
            st = straightness(records_of[key], z["record"], steps)
            groups += [("straight", st >= args.straight_cut), ("loopy", st < args.straight_cut)]
        for k, label in enumerate(labels):
            for gname, g in groups:
                keep = (b == k) & g
                rows.append({"age": age, "target": target, "ckp": ckp, "input": inp, "bin": label, "path": gname,
                             "n": int(keep.sum()), "error": float(err[keep].mean()) if keep.any() else np.nan,
                             "within45": float((angle[keep & moved] <= 45).mean()) if (keep & moved).any()
                             else np.nan})
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("no prediction file matched the targets and model")
    d.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    wide = d.pivot_table(index=["target", "age", "bin", "path", "input"], columns="ckp", values="within45")
    print(wide.round(2).to_string())


if __name__ == "__main__":
    main()
