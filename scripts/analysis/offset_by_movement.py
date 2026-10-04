"""Does the state still carry the recent path in old agents that are actually walking?

    offset_by_movement.py --episodes-dir <pool> --pred-dir <root>/age_<a>/<run>_<ckp> --fixed-age <a> [...]

The past-offset probes lose their advantage over a single frame between ages 32 and 128, but by then most agents
sit at a resource: the 8-step offset spans 1.2-2.6 tiles at 64-128. "The memory fades with age" and "old agents have
little path left to remember" predict the same pooled curve. They come apart inside the agents that moved.

Strata are read from the trajectory, never from the label: the share of the last k steps on which the agent changed
cell (a Stay or a blocked move does not count). Conditioning on how far the agent got would select on the target
itself; conditioning on whether it was walking does not, although the two are correlated, which is why the
constant predictor is re-scored inside each stratum rather than carried over from the pooled fit.

    still    moved on fewer than a quarter of the last k steps
    mixed    a quarter to three quarters
    moving   three quarters or more

Reported per target, stratum and input: mean distance error averaged over refits, and skill = 1 - error / error of
the `none` input (the intercept-only probe fitted on the same split) in the same stratum. The saved predictions are
reused, so nothing is refitted; the script recomputes every test record's offset from its trajectory and raises
unless it equals the saved label, so a misaligned record index cannot pass silently.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from rlmt_repro.probing.episode_data import load_records

STRATA = (("still", 0.0, 0.25), ("mixed", 0.25, 0.75), ("moving", 0.75, 1.0 + 1e-9))
PATTERN = re.compile(r"pred_fixed(\d+)_past_offset_(\d+)_(.+)_(ridge|mlp)_split(\d+)_refit(\d+)\.npz")


def moved_share(traj, age, k):
    """Share of the k steps before `age` on which the agent entered a new cell."""
    window = traj[age - k:age + 1]
    return float(np.mean(np.any(window[1:] != window[:-1], axis=1)))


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

    files = sorted(glob.glob(os.path.join(args.pred_dir, f"pred_fixed*_past_offset_*_{args.model}_split*_refit*.npz")))
    if not files:
        raise SystemExit(f"{args.pred_dir}: no past-offset predictions")
    records = load_records(args.episodes_dir, "fixed", args.split_seed, args.fixed_age)
    episodes, agents, ages = (np.asarray(records.meta[k]) for k in ("episode", "agent", "age"))
    cache, rows = {}, []
    for path in files:
        m = PATTERN.fullmatch(os.path.basename(path))
        age, k, inp, split, refit = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(5)), int(m.group(6))
        if age != args.fixed_age or split != args.split_seed:
            raise SystemExit(f"{path}: age {age} / split {split} does not match --fixed-age / --split-seed")
        z = np.load(path)
        rec = z["record"]
        if k not in cache:
            share, truth = np.empty(len(records)), np.empty((len(records), 2))
            for i in range(len(records)):
                traj = records.trajectories[(int(episodes[i]), int(agents[i]))].astype(np.int64)
                a = int(ages[i])
                share[i] = moved_share(traj, a, k)
                truth[i] = traj[a - k] - traj[a]
            cache[k] = (share, truth)
        share, truth = cache[k]
        # Either sign convention identifies the record; anything else means the index points at the wrong agent.
        if not (np.allclose(truth[rec], z["true"]) or np.allclose(-truth[rec], z["true"])):
            raise SystemExit(f"{path}: saved labels do not match the trajectories at the saved record indices")
        err = np.linalg.norm(z["pred"] - z["true"], axis=1)
        for name, lo, hi in STRATA:
            keep = (share[rec] >= lo) & (share[rec] < hi)
            rows.append({"age": age, "k": k, "input": inp, "refit": refit,
                         "stratum": name, "n": int(keep.sum()),
                         "error": float(err[keep].mean()) if keep.any() else np.nan,
                         "target_tiles": float(np.linalg.norm(z["true"][keep], axis=1).mean()) if keep.any() else np.nan})
        rows.append({"age": age, "k": k, "input": inp, "refit": refit,
                     "stratum": "all", "n": len(err), "error": float(err.mean()),
                     "target_tiles": float(np.linalg.norm(z["true"], axis=1).mean())})
    d = pd.DataFrame(rows)
    g = d.groupby(["k", "stratum", "input"], as_index=False).agg(n=("n", "first"), error=("error", "mean"),
                                                                 target_tiles=("target_tiles", "first"))
    base = g[g.input == "none"].set_index(["k", "stratum"]).error
    if base.empty:
        raise SystemExit(f"{args.pred_dir}: no `none` predictions to score skill against")
    g["skill"] = 1 - g.error / base.reindex(pd.MultiIndex.from_frame(g[["k", "stratum"]])).to_numpy()
    g.loc[g.n < args.min_stratum, "skill"] = np.nan
    g.insert(0, "age", args.fixed_age)
    g.insert(0, "pool", os.path.basename(os.path.normpath(args.pred_dir)))
    g.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 220)
    wide = g.pivot_table(index=["k", "stratum"], columns="input", values="skill")
    counts = g[g.input == "none"].set_index(["k", "stratum"])[["n", "target_tiles"]]
    print(f"{g.pool.iloc[0]}  age {args.fixed_age}  (skill = 1 - error / intercept-only error, same stratum)\n")
    print(wide.join(counts).round(3).to_string())


if __name__ == "__main__":
    main()
