"""Walking-back check on saved probe predictions: is a long-range advantage explained by the agent having walked away?

    walkback_check.py <collections dir> <predictions dir> <out csv>

<collections dir>/<run>_<ckp>/pool          episode collections (episode_data.load_records)
<predictions dir>/<run>/pred_sampled_*.npz  memory_probes prediction files (nearest_* and layout_patch)

nearest_water / nearest_foliage: decoding error of every input, split by the target's recency, by whether the agent
approaches or leaves the target within the horizon, by whether it was closer to the target `H` steps ago (walked away
from it), and by whether it stands on a cell it occupied more than `H` steps ago (retracing).
layout_patch: balanced accuracy on cells last seen 9-32 steps ago, split by whether the cell returns into view within
`H` steps and by retracing.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from rlmt_repro.probing.episode_data import VIEW_RADIUS, load_records

RUNS = {"273": "010000", "310": "010000", "313": "010000", "5600": "004000"}
INPUTS = ("c", "obs_hist8")
H = 8


def life_context(records, i):
    e, aid, age = int(records.meta["episode"][i]), int(records.meta["agent"][i]), int(records.meta["age"][i])
    return records.trajectories[(e, aid)].astype(np.int64), age


def nearest_rows(records, run, target, split, inp, path):
    z = np.load(path)
    out = []
    for p, t, i in zip(z["pred"], z["true"], z["record"]):
        traj, age = life_context(records, i)
        pos = traj[age]
        cell = pos + np.rint(t).astype(np.int64)
        near = (np.abs(traj[:age + 1] - cell) <= VIEW_RADIUS).all(1)
        recency = age - int(np.flatnonzero(near)[-1])
        d_now = np.abs(cell - pos).sum()
        future = "life_ends" if age + H >= len(traj) else ("toward" if np.abs(cell - traj[age + H]).sum() < d_now else "away")
        past = "n/a" if age < H else ("was_closer" if np.abs(cell - traj[age - H]).sum() < d_now else "was_not_closer")
        retracing = age > H and bool((traj[:age - H] == pos).all(1).any())
        out.append((run, target, split, inp, float(np.linalg.norm(p - t)), recency, future, past, retracing))
    return out


def balanced(pred, true):
    classes = np.unique(true)
    return float(np.mean([(pred[true == k] == k).mean() for k in classes])) if len(true) else np.nan


def layout_rows(records, run, split, preds, radius=5):
    z0 = np.load(preds["c"])
    rec, true, recency = z0["record"], z0["true"], z0["recency"]
    d = np.arange(-radius, radius + 1)
    offsets = np.stack(np.meshgrid(d, d, indexing="ij"), -1).reshape(-1, 2)
    revisit = np.zeros(true.shape, dtype=bool)
    retrace = np.zeros(len(rec), dtype=bool)
    for n, i in enumerate(rec):
        traj, age = life_context(records, i)
        cells = traj[age] + offsets
        nxt = traj[age + 1:age + H + 1]
        if len(nxt):
            revisit[n] = ((np.abs(nxt[:, None, :] - cells[None]) <= VIEW_RADIUS).all(2)).any(0)
        retrace[n] = age > H and bool((traj[:age - H] == traj[age]).all(1).any())
    mask = (recency >= 9) & (recency <= 32) & (true >= 0)
    strata = {"all": mask, "comes_back_into_view": mask & revisit, "does_not": mask & ~revisit,
              "retracing": mask & retrace[:, None], "not_retracing": mask & ~retrace[:, None]}
    out = []
    for inp in INPUTS:
        z = np.load(preds[inp])
        assert np.array_equal(z["record"], rec)
        for name, m in strata.items():
            out.append((run, split, inp, name, balanced(z["pred"][m], true[m]), int(m.sum())))
    return out


def main():
    collections, predictions, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    near, lay = [], []
    for run, ckp in RUNS.items():
        records = load_records(f"{collections}/chain_job_{run}_{ckp}/pool", "sampled", split_seed=0)
        d = f"{predictions}/{run}"
        for split in (0, 1, 2):
            for target in ("nearest_water", "nearest_foliage"):
                for inp in INPUTS:
                    (path,) = glob.glob(f"{d}/pred_sampled_{target}_*{inp}_mlp_split{split}_refit0.npz")
                    near += nearest_rows(records, run, target, split, inp, path)
            preds = {inp: f"{d}/pred_sampled_layout_patch_r5_{inp}_mlp_split{split}_refit0.npz" for inp in INPUTS}
            if all(os.path.exists(p) for p in preds.values()):
                lay += layout_rows(records, run, split, preds)
        print(run, "done", flush=True)
    near = pd.DataFrame(near, columns=["run", "target", "split", "input", "error", "recency", "future", "past", "retracing"])
    near["recency_bin"] = near.recency.map(lambda r: "1-8" if r <= 8 else ("9-32" if r <= 32 else "33+"))
    near.to_csv(out_csv, index=False)
    if lay:
        pd.DataFrame(lay, columns=["run", "split", "input", "stratum", "balanced_accuracy", "cells"]).to_csv(
            out_csv.replace(".csv", "_layout.csv"), index=False)


if __name__ == "__main__":
    main()
