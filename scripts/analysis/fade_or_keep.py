"""Does the path memory fade with age, or do old agents just have less path to remember?

    fade_or_keep.py --episodes-dir <pool> --pred-dir <root>/age_<a>/<run>_<ckp> --fixed-age A --out-csv <csv>

The state's edge over the current frame on the k-step path offset shrinks from age 32 to 128, but old agents cover
less ground: on unstructured maps the 8-step offset spans about 1.4 tiles at 128 against 2.9 at 32, while structured
agents, who keep travelling between waters, keep both their distance and their edge. Two cuts separate "the memory
fades" from "there is less to remember", both on the saved predictions (nothing is refitted):

  A. matched distance - test records binned by how far the agent actually got in the window (Manhattan |offset| in
     [0, k/4], (k/4, 5k/8], (5k/8, k]: 0-2, 3-5, 6-8 for k = 8). Binning selects on the target's size, but identically
     at every age, so ages compare fairly within a bin. No decline with age within bins means nothing is fading.
  B. trips - records whose agent has been out of view of its home water (the water drunk from in the most bouts, by
     the record's age) for at least 4 steps: where a path memory is needed. Against at-home records and lives with no
     drink yet.

Reported per stratum and input: mean distance error over refits, skill = 1 - error / error of the `none` probe in the
same stratum, and the state's edge over the best frame input and over the best frame buffer. The script recomputes
every record's offset from its trajectory and stops unless it matches the saved label.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from rlmt_repro.drink_sites import DrinkMemory
from rlmt_repro.probing.episode_data import load_records

WATER, VIEW, TRIP_STEPS = 1, 1, 4
PATTERN = re.compile(r"pred_fixed(\d+)_past_offset_(\d+)_(.+)_(ridge|mlp)_split(\d+)_refit(\d+)\.npz")
FRAMES = ("obs", "enc_obs", "tile_obs")


def distance_bin(dist, k):
    edges = (k / 4, 5 * k / 8)
    return np.where(dist <= edges[0], "near", np.where(dist <= edges[1], "mid", "far"))


def trip_state(records):
    """Per record: "trip" (home water out of view for the last TRIP_STEPS steps or more), "home", or "no_home"."""
    out = np.empty(len(records), dtype=object)
    water_of = {}
    for i in range(len(records)):
        e, aid, age = (int(records.meta[k][i]) for k in ("episode", "agent", "age"))
        if e not in water_of:
            water_of[e] = {(int(r), int(c)) for r, c in np.argwhere(records.tiles[e] == WATER)}
        traj = records.trajectories[(e, aid)].astype(np.int64)
        memory = DrinkMemory()
        for t in np.flatnonzero(np.diff(records.vitals[(e, aid)][:age + 1, 2].astype(np.int64)) > 0) + 1:
            memory.drink(int(t), traj[t - 1], water_of[e])
        home = memory.home()
        if home is None:
            out[i] = "no_home"
            continue
        away = (np.abs(traj[max(age - TRIP_STEPS + 1, 0):age + 1] - np.asarray(home[0])) > VIEW).any(1)
        out[i] = "trip" if age + 1 >= TRIP_STEPS and away.all() else "home"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--fixed-age", type=int, required=True)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--model", required=True, choices=("ridge", "mlp"),
                    help="which probe's saved predictions to read: ridge is the primary probe, mlp the robustness check")
    ap.add_argument("--min-stratum", type=int, default=100)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.pred_dir, f"pred_fixed{args.fixed_age}_past_offset_*_{args.model}_split*_refit*.npz")))
    if not files:
        raise SystemExit(f"{args.pred_dir}: no past-offset predictions at age {args.fixed_age}")
    records = load_records(args.episodes_dir, "fixed", args.split_seed, args.fixed_age)
    if records.vitals is None:
        raise SystemExit(f"{args.episodes_dir}: no vitals, so no drinking history")
    trips = trip_state(records)
    episodes, agents, ages = (np.asarray(records.meta[k]) for k in ("episode", "agent", "age"))
    errors, record_of = {}, {}
    for path in files:
        m = PATTERN.fullmatch(os.path.basename(path))
        k, inp = int(m.group(2)), m.group(3)
        z = np.load(path)
        rec = z["record"]
        truth = np.stack([records.trajectories[(int(episodes[i]), int(agents[i]))][int(ages[i]) - k]
                          - records.trajectories[(int(episodes[i]), int(agents[i]))][int(ages[i])] for i in rec])
        if not (np.allclose(truth, z["true"]) or np.allclose(-truth, z["true"])):
            raise SystemExit(f"{path}: saved labels do not match the trajectories at the saved record indices")
        if k in record_of and not np.array_equal(record_of[k], rec):
            raise SystemExit(f"{path}: fits of one target were scored on different test records")
        record_of[k] = rec
        errors.setdefault((k, inp), []).append(np.linalg.norm(z["pred"] - z["true"], axis=1))
    rows = []
    for (k, inp), errs in errors.items():
        rec = record_of[k]
        err = np.mean(errs, 0)
        dist = np.array([np.abs(records.trajectories[(int(episodes[i]), int(agents[i]))][int(ages[i]) - k]
                                - records.trajectories[(int(episodes[i]), int(agents[i]))][int(ages[i])]).sum()
                         for i in rec])
        strata = [("all", np.ones(len(rec), bool))]
        strata += [(f"dist_{b}", distance_bin(dist, k) == b) for b in ("near", "mid", "far")]
        strata += [(f"{t}", trips[rec] == t) for t in ("trip", "home", "no_home")]
        for name, keep in strata:
            rows.append({"age": args.fixed_age, "k": k, "input": inp, "stratum": name, "n": int(keep.sum()),
                         "error": float(err[keep].mean()) if keep.any() else np.nan,
                         "tiles": float(dist[keep].mean()) if keep.any() else np.nan})
    d = pd.DataFrame(rows)
    base = d[d.input == "none"].set_index(["k", "stratum"]).error
    if base.empty:
        raise SystemExit(f"{args.pred_dir}: no `none` predictions to score skill against")
    d["skill"] = 1 - d.error / base.reindex(pd.MultiIndex.from_frame(d[["k", "stratum"]])).to_numpy()
    d.loc[d.n < args.min_stratum, "skill"] = np.nan
    # dropna=False: a pool with no stratum above --min-stratum keeps its rows, as NaN, instead of losing the column
    wide = d.pivot_table(index=["k", "stratum"], columns="input", values="skill", dropna=False)
    if "c" not in wide.columns:
        raise SystemExit(f"{args.pred_dir}: no predictions from the state c")
    frames = [c for c in FRAMES if c in wide.columns]
    buffers = [c for c in wide.columns if c.startswith("obs_hist")]
    summary = pd.DataFrame({"c": wide["c"], "frame": wide[frames].max(1),
                            "buffer": wide[buffers].max(1) if buffers else np.nan})
    summary["c_minus_frame"] = summary.c - summary.frame
    summary["c_minus_buffer"] = summary.c - summary.buffer
    counts = d[d.input == "none"].set_index(["k", "stratum"])[["n", "tiles"]]
    summary = summary.join(counts).reset_index()
    summary.insert(0, "age", args.fixed_age)
    summary.insert(0, "pool", os.path.basename(os.path.normpath(args.pred_dir)))
    summary.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
