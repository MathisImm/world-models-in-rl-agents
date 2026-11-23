"""The numbers drawn in Fig. 4 (Act 3), as tidy CSVs, from the collected paper results.

    figdata_act3.py --results <Paper/paper_results> --out-dir <dir> (--all | --only <file>,...) --workers N

Each output is built from units with their own generators (figdata_units.py, 22 Nov), so one file can be rebuilt alone
and the intervals do not depend on what else is built.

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
import glob
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "analysis")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from figdata_units import Unit, build, parse_args   # noqa: E402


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


# --- units: one analysis call on one run each, with its own generator (figdata_units, 22 Nov) ---------------------
def load(paths, loader):
    """A run's events: one CSV read as it is ("csv") or shards and continuations pooled (prereturn.pooled)."""
    if loader == "csv":
        if len(paths) != 1:
            raise SystemExit(f"loader csv reads one file, got {len(paths)}")
        return pr.agreed(pd.read_csv(paths[0]), paths[0])   # of a replayed run, the events that agreed (23 Nov)
    if loader == "pooled":
        return pr.pooled(paths)
    raise SystemExit(f"unknown loader {loader!r}")


def u_obs(rng, paths):
    return pd.DataFrame(op.summarise(load(paths, "csv"), [4, 8, 16], rng, within=True))


def u_dest(rng, paths, loader, arm, steps):
    return pd_.table(load(paths, loader), arm, list(steps), rng, DRAWS)


def u_pre(rng, paths, loader, steps, within):
    table, _ = pr.summarise(load(paths, loader), list(steps), rng, DRAWS, within=within)
    return table


def u_cons(rng, paths):
    raw = pr.pooled(paths, agreed_only=False)
    table, _ = pr.summarise(pr.agreed(raw, paths[0]), STEPS, rng, DRAWS, within=True)
    return table.assign(agreed=raw.replay_prefix_ok.mean())   # the share of events analysed


def u_curves(rng, paths):   # draws nothing
    return pr.curves(load(paths, "pooled"), ARRIVAL_STEPS)


def u_arrival(rng, paths, steps, measure):
    return pr.arrival_table(load(paths, "pooled"), list(steps), rng, DRAWS, measure=measure)


def outputs(R):
    rel = lambda path: os.path.relpath(path, R)

    def unit(kind, fn, paths, **kw):
        key = (kind,) + tuple(rel(p) for p in paths) + tuple(f"{k}={v!r}" for k, v in sorted(kw.items()))
        return Unit(key, fn, paths=list(paths), **kw)

    iv = lambda item: os.path.join(R, "main", "act3", item, "raw", "interventions", "trained2000_fa99519")
    for item in ("m3_prereturn",):   # the observation patch: m3_obs_consumption_2000 since 13 Oct
        if not os.path.isdir(iv(item)):
            raise SystemExit(f"{iv(item)} missing: collect it first")
    obs_dir = os.path.join(R, "main", "act3", "m3_obs_consumption_2000", "raw", "interventions", "obs_consumption_f97ef5e")
    if not os.path.isdir(obs_dir):
        raise SystemExit(f"{obs_dir} missing: collect m3_obs_consumption_2000 first")
    dA = os.path.join(R, "main", "act3", "m3_prereturn_designA", "raw", "interventions", "prereturn_core_c302344")
    with_parts = lambda main_: [main_] + sorted(glob.glob(main_[:-4] + "_from*.csv"))   # continued shards, pooled
    chk = os.path.join(R, "appendix", "act3", "a_act3_checks", "raw", "interventions")
    u45 = os.path.join(R, "main", "act3", "m3_prereturn_u45", "raw", "interventions", "prereturn_u45_1075982")
    pc = os.path.join(R, "main", "act3", "m3_prereturn_consumption", "raw", "interventions", "prereturn_consumption_2b49264")
    pcs = os.path.join(R, "main", "act3", "m3_prereturn_consumption_satiety", "raw", "interventions",
                       "prereturn_consumption_satiety_faddb0c")
    pcm = os.path.join(R, "main", "act3", "m3_prereturn_consumption_maps", "raw", "interventions",
                       "prereturn_consumption_maps_b21ca1f")
    ot = os.path.join(R, "main", "act3", "m3_obs_training_maps", "raw", "interventions", "obs_consumption_f97ef5e")

    # b_obs, b_move, d_where, c_prereturn: structured 64 at 2,000, per seed
    obs, move, where, pre = [], [], [], []
    for s in range(1, 6):
        run = f"mt2_s64_structds_tiles0064_s{s}_002000"
        for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
            path = [one(os.path.join(obs_dir, f"{run}_{name}.csv"))]
            obs.append((dict(seed=s, patch=name, need=need), unit("obs", u_obs, path)))
            if need == "fed":   # the food arm shown low to fed agents: hunger
                where.append((dict(seed=s, patch="hunger (fed agents, observation patch)"),
                              unit("destination", u_dest, path, loader="csv", arm="food", steps=(8, 16))))
            # b (12 Oct): where every arm of the observation patch sends the agent, treated (the water value) and food
            for arm in ("treated", "food"):
                move.append((dict(seed=s, patch=name, need=need, arm=arm),
                             unit("destination", u_dest, path, loader="csv", arm=arm, steps=(8, 16))))
        for name in ("water_thirst_lead12", "water_satiety_lead4"):
            path = [one(os.path.join(iv("m3_prereturn"), f"{run}_{name}.csv"))]
            pre.append((dict(seed=s, patch=name), unit("prereturn", u_pre, path, loader="csv", steps=tuple(STEPS),
                                                       within=False)))
            if name == "water_thirst_lead12":
                where.append((dict(seed=s, patch="thirst before the turn"),
                              unit("destination", u_dest, path, loader="csv", arm="treated", steps=(8, 16))))
        # thirst 4 steps before the turn, as satiety (13 Oct: Fig. 4a patches both at the same step; design A run)
        paths = with_parts(one(os.path.join(dA, f"{run}_water_thirst_lead4.csv")))
        pre.append((dict(seed=s, patch="water_thirst_lead4"),
                    unit("prereturn", u_pre, paths, loader="pooled", steps=tuple(STEPS), within=False)))

    # d (12 Oct): thirst 12 steps before the turn over training, five seeds at 200, 400, 1,000 and 2,000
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
            path = [one(os.path.join(src, f"{run}_water_thirst_lead12.csv"))]
            train.append((dict(seed=s, ckp=ckp), unit("prereturn", u_pre, path, loader="csv", steps=(8,), within=False)))

    # e (12 Oct): thirst before the turn across maps at 2,000 - structured 64, and the neighbours of design A,
    # toward home and outward at 8 and 16 steps; patched 12 steps before the turn (s45/u64 seeds 2-5 in
    # prereturn_core_c302344, seed 1 from the 5 October round) and, since 13 Oct the drawn one, 4 steps before (design
    # A: all seeds there, neighbour seed 1 in prereturn_neighbours_56669d5); unstructured 45 since 14 Oct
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
                maps.append((dict(seed=s, map=label, lead=lead),   # 4 and 12: the turn for lead 4 and 12
                             unit("destination", u_dest, paths, loader="pooled", arm="treated", steps=(4, 8, 12, 16))))
    for lead in (12, 4):
        for s in range(1, 6):
            paths = with_parts(one(os.path.join(u45, f"mt2_s64_unstr_tiles0045_s{s}_002000_water_thirst_lead{lead}.csv")))
            maps.append((dict(seed=s, map="u45", lead=lead),
                         unit("destination", u_dest, paths, loader="pooled", arm="treated", steps=(4, 8, 12, 16))))

    # a_consumption, a_arrival (14 Oct): Fig. 4a's events rerun with per-step drinking and eating
    # (prereturn_consumption_2b49264, same collection seeds); 17 Oct: satiety 4 steps before the turn at every follow
    # step (prereturn_consumption_satiety_faddb0c)
    cons, arrival = [], []
    for s in range(1, 6):
        for name in ("water_thirst_lead12", "water_thirst_lead4"):
            paths = with_parts(one(os.path.join(pc, f"mt2_s64_structds_tiles0064_s{s}_002000_{name}.csv")))
            cons.append((dict(seed=s, patch=name), unit("consumption", u_cons, paths)))
            arrival.append((dict(seed=s, patch=name, lead=int(name.rsplit("lead", 1)[1])),
                            unit("curves", u_curves, paths)))
    for s in range(1, 6):
        paths = with_parts(one(os.path.join(pcs, f"mt2_s64_structds_tiles0064_s{s}_002000_water_satiety_lead4.csv")))
        arrival.append((dict(seed=s, patch="water_satiety_lead4", lead=4), unit("curves", u_curves, paths)))

    # e_obs_training (14 Oct): the observation patch over training on the four maps, seeds 1-3, updates 25-2,000
    otr = []
    for tag, label in MAP_TAGS.items():
        for ckp in (25, 50, 100, 200, 400, 1000, 2000):
            for s in (1, 2, 3):
                for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
                    path = [one(os.path.join(obs_dir if ckp == 2000 else ot, f"mt2_s64_{tag}_s{s}_{ckp:06d}_{name}.csv"))]
                    otr.append((dict(map=label, ckp=ckp, seed=s, patch=name, need=need), unit("obs", u_obs, path)))

    # e_arrival_maps (15 Oct, Fig. 4d; 17 Oct: both measures of Fig. 4b): reached the main water and drunk from any
    # water by 4 steps after the agent's own turn (follow step lead + 4), treated against noop, per map, patch and seed
    arr_maps = []
    for name, patch, lead in (("water_thirst_lead12", "thirst", 12), ("water_thirst_lead4", "thirst", 4),
                              ("water_satiety_lead4", "satiety", 4)):
        for label, base in (("B", "structds_tiles0064"), ("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064"),
                            ("u45", "unstr_tiles0045")):
            src = {"B": pcs if patch == "satiety" else pc, "s45": pcm, "u64": pcm, "u45": u45}[label]
            for s in range(1, 6):
                paths = with_parts(one(os.path.join(src, f"mt2_s64_{base}_s{s}_002000_{name}.csv")))
                for measure in ("reached", "drank"):
                    arr_maps.append((dict(map=label, lead=lead, seed=s, patch=patch, measure=measure),
                                     unit("arrival", u_arrival, paths, steps=(lead + 4,), measure=measure)))

    us = lambda rows: [u for _, u in rows]
    tagged = lambda r, rows: [r[u.key].assign(**tags) for tags, u in rows]

    def b_obs(r):
        out = []
        for tags, u in obs:
            rows = r[u.key]
            keep = rows.metric.isin(["drank", "ate"] + [f"{m}_{k}" for m in ("drank", "ate") for k in (4, 8, 16)])
            out.append(rows[keep & (rows.need == tags["need"])].assign(seed=tags["seed"], patch=tags["patch"]))
        return pd.concat(out)

    def d_training(r):
        return pd.concat([r[u.key][r[u.key].arm == "treated"].assign(**tags) for tags, u in train])

    def e_obs_training(r):
        out = []
        for tags, u in otr:
            rows = r[u.key]
            keep = rows.metric.isin([f"{m}_{k}" for m in ("drank", "ate") for k in (4, 8, 16)])
            t = {k: v for k, v in tags.items() if k != "need"}
            out.append(rows[keep & (rows.need == tags["need"])].assign(**t))
        return pd.concat(out)

    return {
        "b_obs": (us(obs), b_obs),
        "b_move": (us(move), lambda r: pd.concat(tagged(r, move))),
        "c_prereturn": (us(pre), lambda r: pd.concat(tagged(r, pre))),
        "d_where": (us(where), lambda r: pd.concat(tagged(r, where))),
        "e_retention": ([], lambda r: retention(R)),
        "f_retention_training": ([], lambda r: retention_training(R)),
        "d_training": (us(train), d_training),
        "e_maps": (us(maps), lambda r: pd.concat(tagged(r, maps))),
        "a_consumption": (us(cons), lambda r: pd.concat(tagged(r, cons)).pipe(   # agreed last, as before 22 Nov
            lambda t: t[[c for c in t.columns if c != "agreed"] + ["agreed"]])),
        "a_arrival": (us(arrival), lambda r: pd.concat(tagged(r, arrival))),
        "e_obs_training": (us(otr), e_obs_training),
        "e_arrival_maps": (us(arr_maps), lambda r: pd.concat(tagged(r, arr_maps))),
    }


RETENTION_COLS = ["seed", "body", "target", "level_low", "level_high", "gain_low", "gain_real", "gain_high",
                  "high_minus_low", "ci_low", "ci_high"]


def retention(R):
    """e_retention: horizon 8, five seeds of B and the main water (no draws here: the intervals are retention.py's)."""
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
    for water in ("home_water", "nearest_water"):   # the count the caption gives: cells where the needy level keeps more
        cells = r[r.target.isin([water, "nearest_foliage", "past_offset_8", "position"])]
        print(f"retention, {water} with the other three memories: needy keeps more in "
              f"{int((cells.gain_low > cells.gain_high).sum())} of {len(cells)} seed x body x memory cells")
    return r[RETENTION_COLS]


def retention_training(R):
    """f_retention_training (13 Oct): retention over training on the four maps, seeds 1-3, updates 25-2,000
    (21 Nov: updates 500 and 750 from fill_500_750_1e21be6, same protocol)."""
    rtm = os.path.join(R, "main", "act3", "m3_retention_training_maps", "raw")
    rt = sorted(glob.glob(os.path.join(rtm, "retention_training_maps_45cb2dd", "*_age16.csv"))
                + glob.glob(os.path.join(rtm, "fill_500_750_1e21be6", "retention", "*_age16.csv")))
    if len(rt) != 108:
        raise SystemExit(f"expected 108 retention-over-training files (4 maps x 3 seeds x 9 updates), found {len(rt)}")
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
    return rt[["map", "ckp"] + RETENTION_COLS]


def main(argv=None):
    args = parse_args(__doc__, argv)
    build(outputs(args.results), args)


if __name__ == "__main__":
    main()
