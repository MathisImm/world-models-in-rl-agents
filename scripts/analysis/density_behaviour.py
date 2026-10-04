"""Where is the learnable edge? Drink rate, eat rate and how long agents live, straight off a collection.

    density_behaviour.py <episode pool dir> [<dir> ...] [--label <name>]

The Act 1 claim needs two numbers per density rung, and both come out of the same collection the probes are run
on, so they cannot drift apart: what share of lives ever manage to drink, and how long a life lasts. Below the
learnable edge the first collapses and the second follows it down, which is what makes a rung uninterpretable -
a probe advantage measured on agents that never solved the task is not evidence that the task shaped them.

A drink is a rise in the water level between consecutive ticks; a meal is a rise in food. Both are censored by the
collection horizon in the same way for every run, so the medians compare across rungs collected with one protocol
and must not be compared with anything else.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

RISE = 1e-6  # levels are floats; only a real refill counts


def lives(directory):
    """One row per life in one collection."""
    files = sorted(f for f in os.listdir(directory) if f.startswith("episode_") and f.endswith(".pt"))
    if not files:
        raise SystemExit(f"{directory}: no episode_*.pt files")
    rows = []
    for name in files:
        data = torch.load(os.path.join(directory, name), weights_only=False)
        for agent, record in data["agents"].items():
            vitals = np.asarray(record["vitals"], dtype=float)
            if len(vitals) < 2:
                continue
            steps = np.diff(vitals, axis=0)
            rows.append({"episode": int(data["meta"]["episode"]), "agent": int(agent), "ticks": len(vitals),
                         "drank": bool((steps[:, 2] > RISE).any()), "ate": bool((steps[:, 1] > RISE).any())})
    return pd.DataFrame(rows)


def summarise(d, label):
    return {"run": label, "lives": len(d), "drink_rate": d.drank.mean(), "eat_rate": d.ate.mean(),
            "median_life": d.ticks.median(), "mean_life": d.ticks.mean(),
            "p25_life": d.ticks.quantile(0.25), "p75_life": d.ticks.quantile(0.75)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--label", action="append", default=None,
                    help="name for each directory, in order; defaults to the directory's parent name")
    args = ap.parse_args(argv)
    if args.label is not None and len(args.label) != len(args.dirs):
        raise SystemExit("--label must be given once per directory")
    rows = []
    for i, directory in enumerate(args.dirs):
        label = args.label[i] if args.label else os.path.basename(os.path.dirname(directory.rstrip("/")))
        rows.append(summarise(lives(directory), label))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
