"""Does the density ladder survive matching on age? Re-score the saved probe predictions inside age bins.

    matched_probe.py --rung <label>:<probe dir>:<episodes dir> [--rung ...] [--target position] [--split-seed 0]

The objection this answers. On sparse maps many lives end early, and an agent that dies early never leaves the
neighbourhood of its spawn. The probed positions on a sparse rung are therefore drawn from a smaller region than on
a dense one, which lifts the state read-out and every observation baseline together. A ladder built on the pooled
numbers confounds "scarcity forced a representation" with "scarcity truncated the position distribution".

Nothing needs re-fitting to check this. episode_probes writes its test-set predictions with the index of the record
each one came from, and load_records gives the age of every record, so the same fitted probe can be scored again
inside any subset of its own test set. Reported per rung and age bin:

  * accuracy per coordinate for every input;
  * the ratio of the state read-out to the best observation baseline, which is the quantity the ladder is read in -
    percentage points do not cross map sizes, because chance is 1/64 on a 64 map and 1/96 on a 96 one.

A rung whose ladder position holds inside every age bin is not an artefact of who died when. One that only holds
in the pooled numbers is.
"""
import argparse
import os

import numpy as np
import pandas as pd

from rlmt_repro.probing.episode_data import load_records

BINS = (8, 16, 32, 64, 128, 1 << 30)  # the collection's fixed ages, used here as bin edges
BASELINES = ("obs", "enc_obs", "tile_obs")
MIN_RECORDS = 100  # below this an accuracy is too noisy to place on a ladder


def bin_of(age):
    """Label each age by the half-open bin it falls in; ages below the first edge are dropped."""
    index = np.searchsorted(BINS, age, side="right") - 1
    out = np.full(len(age), "", dtype=object)
    for i in range(len(BINS) - 1):
        lo, hi = BINS[i], BINS[i + 1]
        out[index == i] = f"{lo}-{hi - 1}" if hi < (1 << 30) else f"{lo}+"
    out[index < 0] = ""
    return out


def predictions(probe_dir, target, model="mlp", split=0, refit=0):
    """input name -> (record index, correct per coordinate) for every input this probe wrote."""
    out = {}
    for name in os.listdir(probe_dir):
        prefix, suffix = f"pred_sampled_{target}_", f"_{model}_split{split}_refit{refit}.npz"
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        d = np.load(os.path.join(probe_dir, name), allow_pickle=True)
        for key in ("pred", "true", "record"):
            if key not in d.files:
                raise SystemExit(f"{probe_dir}/{name}: no '{key}' array")
        out[name[len(prefix):-len(suffix)]] = (d["record"], (d["pred"] == d["true"]).mean(1))
    if not out:
        raise SystemExit(f"{probe_dir}: no {model} predictions for target {target!r}")
    return out


def rung_rows(label, probe_dir, episodes_dir, target, split_seed):
    preds = predictions(probe_dir, target)
    records = load_records(episodes_dir, "sampled", split_seed)
    ages = np.asarray(records.meta["age"])
    for name, (record, _) in preds.items():
        if record.max() >= len(ages):
            raise SystemExit(f"{probe_dir}: {name} indexes record {record.max()} of {len(ages)}")
    labels = bin_of(ages)
    rows = []
    for name, (record, correct) in preds.items():
        for where in ("all", *[b for b in pd.unique(labels) if b]):
            keep = np.ones(len(record), bool) if where == "all" else labels[record] == where
            if keep.sum() < MIN_RECORDS:
                continue
            rows.append({"run": label, "age_bin": where, "input": name,
                         "accuracy": float(correct[keep].mean()), "records": int(keep.sum())})
    frame = pd.DataFrame(rows)
    for where, part in frame.groupby("age_bin"):
        have = part.set_index("input").accuracy
        if "c" not in have:
            continue
        pool = [b for b in BASELINES if b in have]
        if not pool:
            continue
        best = have[pool].max()
        rows.append({"run": label, "age_bin": where, "input": f"c / best of {'+'.join(pool)}",
                     "accuracy": float(have["c"] / best), "records": int(part.records.max())})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rung", action="append", required=True, metavar="LABEL:PROBE_DIR:EPISODES_DIR")
    ap.add_argument("--target", default="position")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args(argv)
    rows = []
    for spec in args.rung:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(f"--rung wants LABEL:PROBE_DIR:EPISODES_DIR, got {spec!r}")
        rows += rung_rows(*parts, args.target, args.split_seed)
    out = pd.DataFrame(rows)
    order = {b: i for i, b in enumerate(["all", *[f"{BINS[i]}-{BINS[i + 1] - 1}" for i in range(len(BINS) - 2)],
                                         f"{BINS[-2]}+"])}
    out = out.sort_values(["run", "age_bin", "input"], key=lambda s: s.map(order) if s.name == "age_bin" else s)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
