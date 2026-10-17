"""The numbers drawn in Fig. 4 (Act 3), as tidy CSVs, from the collected paper results.

    figdata_act3.py --results <Paper/paper_results> --out-dir <dir>

Through the analysis scripts' own functions:
  b_obs.csv        observation patch on B at 2,000: drinking and eating change (treated and food arm against noop)
                   and the unpatched rates, per seed, for fed agents shown thirst and thirsty agents shown satiety
                   (obs_patch.summarise); since 13 Oct from the rerun with per-step consumption (obs_consumption_f97ef5e,
                   same collection seeds, so the same events), within 4, 8 (the patched steps) and 16 steps (drank_k,
                   ate_k), next to the old "within the 16 followed steps" (drank, ate)
  b_move.csv       where each arm of that observation patch sends the agent (treated: the water value; food: the food
                   value), against noop at 8 and 16 steps, per seed (patch_destination.table; closer_own is the
                   remembered water out of view that makes the event eligible, closer_home the main water)
  c_prereturn.csv  closer to the main water than the unpatched run, per follow step, per seed: thirst 12 and 4 steps
                   before the turn and satiety 4 before (prereturn.summarise)
  d_where.csv      where patched agents go: outward and closer to home / to the nearest remembered foliage at 16
                   steps, thirst before the turn (treated) and hunger shown to fed agents (food arm of the observation
                   patch) (patch_destination.table)
  e_retention.csv  retention at horizon 8 per seed, body and memory: the share surviving at the low, the true and the
                   high body level, and high minus low (retention replay); the main water (home_water, retention_home_
                   2b49264, 13 Oct) with the memories of retention_seeds_37bdc8e
  f_retention_training.csv  the same over training on the four maps, seeds 1-3, updates 25-2,000
                   (retention_training_maps_45cb2dd; 13 Oct)
  d_training.csv   thirst 12 steps before the turn over training (200, 400, 1,000, 2,000), five seeds: closer to the
                   main water at 8 steps and drinking, treated minus noop (prereturn.summarise)
  e_maps.csv       thirst 12 and 4 steps before the turn (column lead) at 2,000 on structured 64 and the neighbours
                   structured 45 and unstructured 64 (design A), five seeds each: outward and closer to home at 4, 8, 12 and
                   16 steps (patch_destination.table)
  e_maps.csv       ... and, since 14 Oct, unstructured 45 (prereturn_u45_1075982)
  a_consumption.csv  Fig. 4a's events rerun with per-step consumption (prereturn_consumption_2b49264, same collection
                   seeds): thirst 12 and 4 steps before the turn, closer to the main water and drinking and eating within
                   the first k follow steps (prereturn.summarise within; since 15 Oct also reached_k and
                   drank_at_home_k), per seed, with the share of replays that agreed
  e_arrival_maps.csv  Fig. 4d since 15 Oct: the events of e_maps, by 4 steps after the turn (follow step lead + 4) the
                   share that has reached the main water and (17 Oct) that has drunk from any water (column measure),
                   treated, noop and their difference, per map, lead and seed; column patch: thirst, and satiety 4
                   before the turn on the same maps and seeds; from the reruns with per-step consumption (17 Oct)
  a_arrival.csv    the same events at every follow step 1-24 (Fig. 4a since 15 Oct): the share per arm that has reached
                   the main water, drunk, drunk first at the main water and eaten (prereturn.curves), per seed and lead;
                   thirst 12 and 4 and (17 Oct) satiety 4 steps before the turn (prereturn_consumption_satiety_faddb0c)
  e_obs_training.csv  the observation patch over training on the four maps, seeds 1-3, updates 25-2,000: drinking and
                   eating within 4, 8 and 16 steps, treated and food against noop (obs_patch.summarise within; 14 Oct)
Missing files stop the script (2026-10-08).
"""
import argparse
import glob
import importlib.util
import os
import re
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
STEPS = [1, 2, 4, 6, 8, 12, 16, 24]   # 1 (13 Oct): Fig. 4a's first measured step after the patch starts
ARRIVAL_STEPS = 24   # a_arrival (15 Oct): every follow step of the pre-return consumption run
MAP_TAGS = {"structds_tiles0064": "B", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45"}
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
    for item in ("m3_prereturn",):   # the observation patch: m3_obs_consumption_2000 since 13 Oct
        if not os.path.isdir(iv(item)):
            raise SystemExit(f"{iv(item)} missing: collect it first")
    obs_dir = os.path.join(R, "main", "act3", "m3_obs_consumption_2000", "raw", "interventions", "obs_consumption_f97ef5e")
    if not os.path.isdir(obs_dir):
        raise SystemExit(f"{obs_dir} missing: collect m3_obs_consumption_2000 first")
    obs, pre, where, move = [], [], [], []
    dA = os.path.join(R, "main", "act3", "m3_prereturn_designA", "raw", "interventions", "prereturn_core_c302344")
    with_parts = lambda main_: [main_] + sorted(glob.glob(main_[:-4] + "_from*.csv"))   # continued shards, pooled
    for s in range(1, 6):
        run = f"mt2_s64_structds_tiles0064_s{s}_002000"
        print(f"seed {s}", flush=True)
        for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
            path = one(os.path.join(obs_dir, f"{run}_{name}.csv"))
            d = pd.read_csv(path)
            rows = pd.DataFrame(op.summarise(d, [4, 8, 16], rng, within=True))
            keep = rows.metric.isin(["drank", "ate"] + [f"{m}_{k}" for m in ("drank", "ate") for k in (4, 8, 16)])
            obs.append(rows[keep & (rows.need == need)].assign(seed=s, patch=name))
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
    home = sorted(glob.glob(os.path.join(R, "main", "act3", "m3_retention_home", "raw", "retention_home_2b49264", "*.csv")))
    if len(home) != 5:
        raise SystemExit(f"expected five main-water retention files, found {len(home)}")
    r = pd.concat([pd.read_csv(f) for f in ret + home], ignore_index=True)
    r = r[r.horizon == 8]
    r["seed"] = r.run.str.extract(r"_s(\d)$")[0].astype(int)
    if r.duplicated(["seed", "body", "target"]).any():
        raise SystemExit("e_retention: a seed, body and memory twice")
    cols = ["seed", "body", "target", "level_low", "level_high", "gain_low", "gain_real", "gain_high", "high_minus_low",
            "ci_low", "ci_high"]
    r[cols].to_csv(os.path.join(args.out_dir, "e_retention.csv"), index=False)
    for water in ("home_water", "nearest_water"):   # the count the caption gives: cells where the needy level keeps more
        cells = r[r.target.isin([water, "nearest_foliage", "past_offset_8", "position"])]
        print(f"retention, {water} with the other three memories: needy keeps more in "
              f"{int((cells.gain_low > cells.gain_high).sum())} of {len(cells)} seed x body x memory cells")
    # bottom row (13 Oct): retention over training on the four maps, seeds 1-3, updates 25-2,000
    rt = sorted(glob.glob(os.path.join(R, "main", "act3", "m3_retention_training_maps", "raw",
                                       "retention_training_maps_45cb2dd", "*_age16.csv")))
    if len(rt) != 84:
        raise SystemExit(f"expected 84 retention-over-training files (4 maps x 3 seeds x 7 updates), found {len(rt)}")
    parts = []
    for f in rt:
        m = re.search(r"mt2_s64_(\w+?)_s(\d)_(\d{6})_age16\.csv$", os.path.basename(f))
        if m is None:
            raise SystemExit(f"unexpected retention file name {f}")
        d = pd.read_csv(f)
        parts.append(d[d.horizon == 8].assign(map=MAP_TAGS[m[1]], seed=int(m[2]), ckp=int(m[3])))
    rt = pd.concat(parts, ignore_index=True)
    if rt.duplicated(["map", "seed", "ckp", "body", "target"]).any():
        raise SystemExit("f_retention_training: a cell twice")
    rt[["map", "ckp"] + cols].to_csv(os.path.join(args.out_dir, "f_retention_training.csv"), index=False)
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
    # 14 Oct: unstructured 45 joins the maps, lead 12 and 4 (prereturn_u45_1075982, five seeds; drawn after the others
    # so their numbers keep their draws)
    u45 = os.path.join(R, "main", "act3", "m3_prereturn_u45", "raw", "interventions", "prereturn_u45_1075982")
    for lead in (12, 4):
        for s in range(1, 6):
            d = pr.pooled(with_parts(one(os.path.join(u45, f"mt2_s64_unstr_tiles0045_s{s}_002000_water_thirst_lead{lead}.csv"))))
            t = pd_.table(d, "treated", [4, 8, 12, 16], rng, DRAWS)
            maps.append(t.assign(seed=s, map="u45", lead=lead))
    pd.concat(maps).to_csv(os.path.join(args.out_dir, "e_maps.csv"), index=False)

    # a_consumption (14 Oct): Fig. 4a's events rerun with per-step drinking and eating (prereturn_consumption_2b49264,
    # same collection seeds): thirst 12 and 4 steps before the turn, closer to the main water and drinking and eating
    # within the first k follow steps, treated and food against noop, per seed
    pc = os.path.join(R, "main", "act3", "m3_prereturn_consumption", "raw", "interventions", "prereturn_consumption_2b49264")
    cons, arrival = [], []
    for s in range(1, 6):
        for name in ("water_thirst_lead12", "water_thirst_lead4"):
            d = pr.pooled(with_parts(one(os.path.join(pc, f"mt2_s64_structds_tiles0064_s{s}_002000_{name}.csv"))))
            table, _ = pr.summarise(d, STEPS, rng, DRAWS, within=True)
            cons.append(table.assign(seed=s, patch=name, agreed=d.replay_prefix_ok.mean()))
            arrival.append(pr.curves(d, ARRIVAL_STEPS).assign(seed=s, patch=name, lead=int(name.rsplit("lead", 1)[1])))
    # 17 Oct: satiety 4 steps before the turn at every follow step (prereturn_consumption_satiety_faddb0c, the events of
    # the satiety arm, same collection seeds; curves draws nothing, so the other files keep their numbers)
    pcs = os.path.join(R, "main", "act3", "m3_prereturn_consumption_satiety", "raw", "interventions",
                       "prereturn_consumption_satiety_faddb0c")
    for s in range(1, 6):
        d = pr.pooled(with_parts(one(os.path.join(pcs, f"mt2_s64_structds_tiles0064_s{s}_002000_water_satiety_lead4.csv"))))
        arrival.append(pr.curves(d, ARRIVAL_STEPS).assign(seed=s, patch="water_satiety_lead4", lead=4))
    pd.concat(cons).to_csv(os.path.join(args.out_dir, "a_consumption.csv"), index=False)
    pd.concat(arrival).to_csv(os.path.join(args.out_dir, "a_arrival.csv"), index=False)

    # e_obs_training (14 Oct): the observation patch over training on the four maps, seeds 1-3, updates 25-2,000
    # (obs_consumption_f97ef5e: 25-1,000 in m3_obs_training_maps, 2,000 in m3_obs_consumption_2000), drinking and
    # eating within 4, 8 and 16 steps, per arm against noop (obs_patch.summarise, as b)
    ot = os.path.join(R, "main", "act3", "m3_obs_training_maps", "raw", "interventions", "obs_consumption_f97ef5e")
    otr = []
    for tag, label in MAP_TAGS.items():
        for ckp in (25, 50, 100, 200, 400, 1000, 2000):
            for s in (1, 2, 3):
                for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
                    path = one(os.path.join(obs_dir if ckp == 2000 else ot, f"mt2_s64_{tag}_s{s}_{ckp:06d}_{name}.csv"))
                    rows = pd.DataFrame(op.summarise(pd.read_csv(path), [4, 8, 16], rng, within=True))
                    keep = rows.metric.isin([f"{m}_{k}" for m in ("drank", "ate") for k in (4, 8, 16)])
                    otr.append(rows[keep & (rows.need == need)].assign(map=label, ckp=ckp, seed=s, patch=name))
    pd.concat(otr).to_csv(os.path.join(args.out_dir, "e_obs_training.csv"), index=False)

    # e_arrival_maps (15 Oct, Fig. 4d; 17 Oct: both measures of Fig. 4b): the share that has reached the main water and
    # that has drunk from any water by 4 steps after the agent's own turn (follow step lead + 4), treated against noop,
    # per map, patch and seed (prereturn.arrival_table), from the reruns with per-step consumption on the same events
    # (structured 64: prereturn_consumption_2b49264, Fig. 4b's run, and prereturn_consumption_satiety_faddb0c;
    # structured 45, unstructured 64: prereturn_consumption_maps_b21ca1f; unstructured 45: prereturn_u45_1075982);
    # thirst 12 and 4 and satiety 4 steps before the turn; drawn after every other file so their numbers keep their draws
    pcm = os.path.join(R, "main", "act3", "m3_prereturn_consumption_maps", "raw", "interventions",
                       "prereturn_consumption_maps_b21ca1f")
    arr_maps = []
    for name, patch, lead in (("water_thirst_lead12", "thirst", 12), ("water_thirst_lead4", "thirst", 4),
                              ("water_satiety_lead4", "satiety", 4)):
        for label, base in (("B", "structds_tiles0064"), ("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064"),
                            ("u45", "unstr_tiles0045")):
            src = {"B": pcs if patch == "satiety" else pc, "s45": pcm, "u64": pcm, "u45": u45}[label]
            for s in range(1, 6):
                d = pr.pooled(with_parts(one(os.path.join(src, f"mt2_s64_{base}_s{s}_002000_{name}.csv"))))
                for measure in ("reached", "drank"):
                    arr_maps.append(pr.arrival_table(d, [lead + 4], rng, DRAWS, measure=measure)
                                    .assign(map=label, lead=lead, seed=s, patch=patch, measure=measure))
    pd.concat(arr_maps).to_csv(os.path.join(args.out_dir, "e_arrival_maps.csv"), index=False)
    print(f"wrote b_obs, b_move, c_prereturn, d_where, e_retention, f_retention_training, d_training, e_maps, "
          f"a_consumption, a_arrival, e_obs_training, e_arrival_maps to {args.out_dir}")


if __name__ == "__main__":
    main()
