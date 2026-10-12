"""The numbers drawn in Fig. 4 (Act 3), as tidy CSVs, from the collected paper results.

    figdata_act3.py --results <Paper/paper_results> --out-dir <dir>

Through the analysis scripts' own functions:
  b_obs.csv        observation patch on B at 2,000: drinking and eating change (treated and food arm against noop)
                   and the unpatched rates, per seed, for fed agents shown thirst and thirsty agents shown satiety
                   (obs_patch.summarise)
  b_move.csv       where each arm of that observation patch sends the agent (treated: the water value; food: the food
                   value), against noop at 8 and 16 steps, per seed (patch_destination.table; closer_own is the
                   remembered water out of view that makes the event eligible, closer_home the main water)
  c_prereturn.csv  closer to the main water than the unpatched run, per follow step, per seed: thirst 12 and 4 steps
                   before the turn and satiety 4 before (prereturn.summarise)
  d_where.csv      where patched agents go: outward and closer to home / to the nearest remembered foliage at 16
                   steps, thirst before the turn (treated) and hunger shown to fed agents (food arm of the observation
                   patch) (patch_destination.table)
  e_retention.csv  retention at horizon 8 per seed, body and memory: the share surviving at the low, the true and the
                   high body level, and high minus low (retention replay)
  d_training.csv   thirst 12 steps before the turn over training (200, 400, 1,000, 2,000), five seeds: closer to the
                   main water at 8 steps and drinking, treated minus noop (prereturn.summarise)
  e_maps.csv       thirst 12 and 4 steps before the turn (column lead) at 2,000 on structured 64 and the neighbours
                   structured 45 and unstructured 64 (design A), five seeds each: outward and closer to home at 4, 8, 12 and
                   16 steps (patch_destination.table)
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
    obs, pre, where, move = [], [], [], []
    dA = os.path.join(R, "main", "act3", "m3_prereturn_designA", "raw", "interventions", "prereturn_core_c302344")
    with_parts = lambda main_: [main_] + sorted(glob.glob(main_[:-4] + "_from*.csv"))   # continued shards, pooled
    for s in range(1, 6):
        run = f"mt2_s64_structds_tiles0064_s{s}_002000"
        print(f"seed {s}", flush=True)
        for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
            path = one(os.path.join(iv("m3_obs_patch"), f"{run}_{name}.csv"))
            d = pd.read_csv(path)
            rows = pd.DataFrame(op.summarise(d, [8], rng))
            obs.append(rows[rows.metric.isin(["drank", "ate"]) & (rows.need == need)].assign(seed=s, patch=name))
            if need == "fed":   # the food arm shown low to fed agents: hunger
                t = pd_.table(d, "food", [8, 16], rng, DRAWS)
                where.append(t.assign(seed=s, patch="hunger (fed agents, observation patch)"))
            # b (12 Oct): where every arm of the observation patch sends the agent, treated (the water value) and food
            for arm in ("treated", "food"):
                move.append(pd_.table(d, arm, [8, 16], rng, DRAWS).assign(seed=s, patch=name, need=need, arm=arm))
        for name in ("water_thirst_lead12", "water_satiety_lead4"):
            d = pd.read_csv(one(os.path.join(iv("m3_prereturn"), f"{run}_{name}.csv")))
            table, _ = pr.summarise(d, STEPS, rng, DRAWS)
            pre.append(table.assign(seed=s, patch=name))
            if name == "water_thirst_lead12":
                t = pd_.table(d, "treated", [8, 16], rng, DRAWS)
                where.append(t.assign(seed=s, patch="thirst before the turn"))
        # thirst 4 steps before the turn, as satiety (13 Oct: Fig. 4a patches both at the same step; design A run)
        d = pr.pooled(with_parts(one(os.path.join(dA, f"{run}_water_thirst_lead4.csv"))))
        table, _ = pr.summarise(d, STEPS, rng, DRAWS)
        pre.append(table.assign(seed=s, patch="water_thirst_lead4"))
    pd.concat(obs).to_csv(os.path.join(args.out_dir, "b_obs.csv"), index=False)
    pd.concat(pre).to_csv(os.path.join(args.out_dir, "c_prereturn.csv"), index=False)
    pd.concat(where).to_csv(os.path.join(args.out_dir, "d_where.csv"), index=False)
    pd.concat(move).to_csv(os.path.join(args.out_dir, "b_move.csv"), index=False)
    ret = sorted(glob.glob(os.path.join(R, "main", "act3", "m3_retention", "raw", "retention_seeds_37bdc8e", "*.csv")))
    if len(ret) != 5:
        raise SystemExit(f"expected five retention files, found {len(ret)}")
    r = pd.concat([pd.read_csv(f) for f in ret], ignore_index=True)
    r = r[r.horizon == 8]
    r["seed"] = r.run.str.extract(r"_s(\d)$")[0].astype(int)
    r[["seed", "body", "target", "level_low", "level_high", "gain_low", "gain_real", "gain_high", "high_minus_low",
       "ci_low", "ci_high"]].to_csv(
        os.path.join(args.out_dir, "e_retention.csv"), index=False)
    # d (12 Oct): thirst 12 steps before the turn over training, five seeds at 200, 400, 1,000 and 2,000
    chk = os.path.join(R, "appendix", "act3", "a_act3_checks", "raw", "interventions")
    if not os.path.isdir(chk):
        raise SystemExit(f"{chk} missing: collect a_act3_checks first")
    train = []
    for ckp in (200, 400, 1000, 2000):
        for s in range(1, 6):
            run = f"mt2_s64_structds_tiles0064_s{s}_{ckp:06d}"
            if ckp == 2000:
                src = iv("m3_prereturn")
            elif ckp == 1000:
                src = os.path.join(chk, "update1000_dfe613a")
            elif s == 1:
                src = os.path.join(chk, "peak_B200_3bb7060" if ckp == 200 else "peak_body_509ef6e")
            else:
                src = os.path.join(chk, "trainlen_use_f833075")
            d = pd.read_csv(one(os.path.join(src, f"{run}_water_thirst_lead12.csv")))
            table, _ = pr.summarise(d, [8], rng, DRAWS)
            train.append(table[table.arm == "treated"].assign(seed=s, ckp=ckp))
    pd.concat(train).to_csv(os.path.join(args.out_dir, "d_training.csv"), index=False)

    # e (12 Oct): thirst before the turn across maps at 2,000 - structured 64, and the neighbours of design A,
    # toward home and outward at 8 and 16 steps; patched 12 steps before the turn (s45/u64 seeds 2-5 in
    # prereturn_core_c302344, seed 1 from the 5 October round) and, since 13 Oct the drawn one, 4 steps before (design
    # A: all seeds there, neighbour seed 1 in prereturn_neighbours_56669d5)
    maps = []
    for lead in (12, 4):
        for label, base in (("B", "structds_tiles0064"), ("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064")):
            for s in range(1, 6):
                run, name = f"mt2_s64_{base}_s{s}_002000", f"water_thirst_lead{lead}.csv"
                if lead == 12 and label == "B":
                    paths = [one(os.path.join(iv("m3_prereturn"), f"{run}_{name}"))]
                elif label != "B" and s == 1:
                    src = "trained2000_fa99519" if lead == 12 else "prereturn_neighbours_56669d5"
                    paths = [one(os.path.join(chk, src, f"{run}_{name}"))]
                else:
                    paths = with_parts(one(os.path.join(dA, f"{run}_{name}")))
                d = pr.pooled(paths)
                t = pd_.table(d, "treated", [4, 8, 12, 16], rng, DRAWS)   # 4 and 12: the turn for lead 4 and 12
                maps.append(t.assign(seed=s, map=label, lead=lead))
    pd.concat(maps).to_csv(os.path.join(args.out_dir, "e_maps.csv"), index=False)
    print(f"wrote b_obs, b_move, c_prereturn, d_where, e_retention, d_training, e_maps to {args.out_dir}")


if __name__ == "__main__":
    main()
