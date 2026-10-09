"""The numbers drawn in Fig. 4 (Act 3), as tidy CSVs, from the collected paper results.

    figdata_act3.py --results <Paper/paper_results> --out-dir <dir>

Through the analysis scripts' own functions:
  b_obs.csv        observation patch on B at 2,000: drinking change (treated and food arm against noop) and the
                   unpatched drinking rate, per seed, for fed agents shown thirst and thirsty agents shown satiety
                   (obs_patch.summarise)
  c_prereturn.csv  closer to the main water than the unpatched run, per follow step, per seed: thirst 12 steps before
                   the turn and satiety 4 before (prereturn.summarise)
  d_where.csv      where patched agents go: outward and closer to home / to the nearest remembered foliage at 16
                   steps, thirst before the turn (treated) and hunger shown to fed agents (food arm of the observation
                   patch) (patch_destination.table)
  e_retention.csv  high-minus-low body level per seed, body and memory at horizon 8 (retention replay)
Missing files stop the script (2026-10-08).
"""
import argparse
import glob
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "analysis")


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ANALYSIS, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


op, pr, pd_ = _module("obs_patch"), _module("prereturn"), _module("patch_destination")
STEPS = [2, 4, 6, 8, 12, 16, 24]
DRAWS = 2000


def one(pattern):
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {len(found)}")
    return found[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    R = args.results
    iv = lambda item: os.path.join(R, "main", "act3", item, "raw", "interventions", "trained2000_fa99519")
    for item in ("m3_obs_patch", "m3_prereturn"):
        if not os.path.isdir(iv(item)):
            raise SystemExit(f"{iv(item)} missing: collect it first")
    obs, pre, where = [], [], []
    for s in range(1, 6):
        run = f"mt2_s64_structds_tiles0064_s{s}_002000"
        print(f"seed {s}", flush=True)
        for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
            path = one(os.path.join(iv("m3_obs_patch"), f"{run}_{name}.csv"))
            d = pd.read_csv(path)
            rows = pd.DataFrame(op.summarise(d, [8], rng))
            obs.append(rows[(rows.metric == "drank") & (rows.need == need)].assign(seed=s, patch=name))
            if need == "fed":   # the food arm shown low to fed agents: hunger
                t = pd_.table(d, "food", [8, 16], rng, DRAWS)
                where.append(t.assign(seed=s, patch="hunger (fed agents, observation patch)"))
        for name in ("water_thirst_lead12", "water_satiety_lead4"):
            d = pd.read_csv(one(os.path.join(iv("m3_prereturn"), f"{run}_{name}.csv")))
            table, _ = pr.summarise(d, STEPS, rng, DRAWS)
            pre.append(table.assign(seed=s, patch=name))
            if name == "water_thirst_lead12":
                t = pd_.table(d, "treated", [8, 16], rng, DRAWS)
                where.append(t.assign(seed=s, patch="thirst before the turn"))
    pd.concat(obs).to_csv(os.path.join(args.out_dir, "b_obs.csv"), index=False)
    pd.concat(pre).to_csv(os.path.join(args.out_dir, "c_prereturn.csv"), index=False)
    pd.concat(where).to_csv(os.path.join(args.out_dir, "d_where.csv"), index=False)
    ret = sorted(glob.glob(os.path.join(R, "main", "act3", "m3_retention", "raw", "retention_seeds_37bdc8e", "*.csv")))
    if len(ret) != 5:
        raise SystemExit(f"expected five retention files, found {len(ret)}")
    r = pd.concat([pd.read_csv(f) for f in ret], ignore_index=True)
    r = r[r.horizon == 8]
    r["seed"] = r.run.str.extract(r"_s(\d)$")[0].astype(int)
    r[["seed", "body", "target", "high_minus_low", "ci_low", "ci_high"]].to_csv(
        os.path.join(args.out_dir, "e_retention.csv"), index=False)
    print(f"wrote b_obs, c_prereturn, d_where, e_retention to {args.out_dir}")


if __name__ == "__main__":
    main()
