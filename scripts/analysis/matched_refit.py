"""Offset memory along training, refitted so every checkpoint's probe sees the same mix of distances.

    matched_refit.py --root <.../activations/episodes> --run <run id> --checkpoints 0,25,...
                     --config-path <cfg> --target past_offset_16 --fixed-age 32 --edges 2,5,8,12,20
                     --inputs c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8 --split-seed 0 --seed 0 --out-csv <csv>

Ridge shrinks predictions toward the average target of its training data. Later in training agents make shorter
trips, so a probe fitted on each checkpoint's own records is pulled toward shorter offsets, and its errors within a
bin of true distance rise for long offsets and fall for short ones without any change in the state (matched_distance.py
reads saved predictions and has exactly this problem). Two refits remove it:

  * balanced - pass 1 counts, per bin of true distance (Manhattan, closed on the right), the train and validation
    records at every checkpoint; pass 2 fits each checkpoint's probe on the smallest of those counts per bin, drawn
    at random (--seed), so every probe is fitted on the same distance mix and shrinks toward the same average. Test
    records are kept whole and scored within their bins.
  * per_bin  - one probe per bin, fitted and tested on that bin's records only: no shared average to shrink toward,
    fewer records per fit. Bins with fewer than MIN_FIT train records are left out.

--pool LABEL=DIR (repeatable) replaces --root/--run/--checkpoints: the same refits across different networks, e.g.
the five seeds of B against those of unstructured 64 at update 2,000 (2026-10-06), so every network's probe is fitted
on the same distance mix and a map difference cannot come from one map's agents making shorter trips. The labels
take the place of the checkpoints in the output ("ckp" column); all pools must share the map geometry of
--config-path.

Per checkpoint (or pool), input, mode and bin: test records, mean error (tiles, Euclidean) and the share of predictions within
45 degrees of the true direction (records with a non-zero offset). Ridge with L2 chosen on validation (closed form,
analytic_probes); the probe of the agreed standards, so "beyond X" is c+X against c_shuffled+X in the same table.
"""
import argparse
import os

import numpy as np
import pandas as pd
import yaml

from rlmt_repro.probing import analytic_probes as analytic
from rlmt_repro.probing.episode_data import load_records
from rlmt_repro.probing.episode_probes import probe_input
from rlmt_repro.probing.memory_probes import past_offsets, spawn_targets

MIN_FIT = 30          # train records a per-bin fit needs
QUERY_DIM = 16        # unused by the inputs here; probe_input wants it


def targets(records, target, map_size, map_center):
    if target.startswith("past_offset_"):
        return past_offsets(records, int(target.rsplit("_", 1)[1]))
    if target == "spawn_offset":
        return spawn_targets(records, target, map_size, map_center)
    raise ValueError(f"offset targets only (past_offset_<k>, spawn_offset), got {target!r}")


def bins_of(y, edges):
    return np.searchsorted(np.asarray(edges), np.abs(y).sum(1), side="left")


def bin_labels(edges):
    lows = (0,) + tuple(edges)
    return [f"{lo}-{hi}" if hi is not None else f"{lo}+" for lo, hi in zip(lows, tuple(edges) + (None,))]


def balanced_take(index, bins, quota, rng):
    """From `index` (record numbers), quota[b] records of every bin b, drawn at random; raises if a bin falls short."""
    out = []
    for b, q in quota.items():
        pool = index[bins[index] == b]
        if len(pool) < q:
            raise ValueError(f"bin {b}: {len(pool)} records, the quota is {q}")
        out.append(rng.choice(pool, q, replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=np.int64)


def fit_predict(x, y, train, val, test):
    """Ridge on x[train] -> y, L2 by validation distance; predictions for x[test]."""
    rows = np.concatenate([train, val, test])
    sub = {"train": np.arange(len(train)), "validation": len(train) + np.arange(len(val)),
           "test": len(train) + len(val) + np.arange(len(test))}
    space = analytic.FeatureSpace(x[rows], sub, "cpu")
    score = lambda p, t: -float(np.linalg.norm(p - t, axis=1).mean())
    pred, _ = analytic.fit_dense(space, y[rows].astype(np.float64), sub, score)
    return pred


def scores(pred, true):
    err = np.linalg.norm(pred - true, axis=1)
    moved = np.abs(true).sum(1) > 0
    angle = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(pred[:, 0], pred[:, 1])
                                                      - np.arctan2(true[:, 0], true[:, 1]))))))
    return float(err.mean()), (float((angle[moved] <= 45).mean()) if moved.any() else np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", help="the episodes directory holding <run>_<ckp6>/pool")
    ap.add_argument("--run")
    ap.add_argument("--checkpoints")
    ap.add_argument("--pool", action="append", default=[], help="LABEL=DIR: balance across these pools instead")
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--fixed-age", type=int, required=True)
    ap.add_argument("--edges", required=True, help="comma-separated upper bin edges in tiles (Manhattan)")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    if os.path.exists(args.out_csv):
        raise SystemExit(f"{args.out_csv} exists; choose a new file")
    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    edges = [int(v) for v in args.edges.split(",")]
    labels = bin_labels(edges)
    inputs = args.inputs.split(",")
    if args.pool:
        if args.root or args.run or args.checkpoints:
            raise SystemExit("give either --pool ... or --root, --run and --checkpoints, not both")
        pools = dict(p.split("=", 1) for p in args.pool)
        if len(pools) != len(args.pool):
            raise SystemExit("--pool labels must be unique")
        ckps = list(pools)
        pool = pools.__getitem__
        run_name = "pools"
    else:
        if not (args.root and args.run and args.checkpoints):
            raise SystemExit("--root, --run and --checkpoints are required without --pool")
        ckps = [int(v) for v in args.checkpoints.split(",")]
        pool = lambda c: os.path.join(args.root, f"{args.run}_{c:06d}", "pool")
        run_name = args.run
    for c in ckps:
        if not os.path.isdir(pool(c)):
            raise SystemExit(f"{pool(c)}: no such pool")

    # pass 1: targets, bins and splits at every checkpoint; the common train / validation count per bin
    meta = {}
    for c in ckps:
        rec = load_records(pool(c), "fixed", args.split_seed, args.fixed_age)
        y, ok = targets(rec, args.target, env["map_size"], env["map_center"])
        split = np.asarray(rec.meta["split"])
        meta[c] = (y, ok, split, bins_of(y, edges))
    quota = {}
    for name in ("train", "validation"):
        quota[name] = {b: min(int(((s == name) & ok & (bb == b)).sum()) for y, ok, s, bb in meta.values())
                       for b in range(len(labels))}
        quota[name] = {b: q for b, q in quota[name].items() if q > 0}
    common = sorted(set(quota["train"]) & set(quota["validation"]))
    quota = {k: {b: v[b] for b in common} for k, v in quota.items()}
    print("balanced quota per bin (train / validation):",
          {labels[b]: (quota["train"][b], quota["validation"][b]) for b in common}, flush=True)

    rows = []
    for c in ckps:
        y, ok, split, bb = meta[c]
        rec = load_records(pool(c), "fixed", args.split_seed, args.fixed_age)
        rng = np.random.default_rng(args.seed + (c if isinstance(c, int) else ckps.index(c)))
        idx = {name: np.flatnonzero((split == name) & ok) for name in ("train", "validation", "test")}
        train = balanced_take(idx["train"], bb, quota["train"], rng)
        val = balanced_take(idx["validation"], bb, quota["validation"], rng)
        test = idx["test"][np.isin(bb[idx["test"]], common)]
        for inp in inputs:
            x = probe_input(rec, inp, env["map_size"], env["map_center"], QUERY_DIM).astype(np.float64)
            pred = fit_predict(x, y, train, val, test)
            for b in common:
                m = bb[test] == b
                if m.any():
                    e, w = scores(pred[m], y[test][m])
                    rows.append(dict(ckp=c, input=inp, mode="balanced", bin=labels[b], n=int(m.sum()), error=e,
                                     within45=w, n_train=len(train)))
            for b in range(len(labels)):
                tr, va, te = (i[bb[i] == b] for i in (idx["train"], idx["validation"], idx["test"]))
                if len(tr) < MIN_FIT or len(va) == 0 or len(te) == 0:
                    continue
                e, w = scores(fit_predict(x, y, tr, va, te), y[te])
                rows.append(dict(ckp=c, input=inp, mode="per_bin", bin=labels[b], n=len(te), error=e, within45=w,
                                 n_train=len(tr)))
        print(f"checkpoint {c} done", flush=True)
    d = pd.DataFrame(rows).assign(run=run_name, target=args.target, age=args.fixed_age)
    d.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(d.pivot_table(index=["mode", "bin", "input"], columns="ckp", values="within45").round(2).to_string())


if __name__ == "__main__":
    main()
