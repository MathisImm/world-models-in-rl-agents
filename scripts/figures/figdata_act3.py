"""The numbers drawn in Fig. 4 and its supplementary figures, as tidy CSVs, from the collected paper results.

    figdata_act3.py --results <Paper/paper_results> --out-dir <dir> (--all | --only <file>,...) --workers N

Each output is built from units with their own generators (figdata_units.py), so one file can be rebuilt alone and the
intervals do not depend on what else is built. Through the analysis scripts' own functions:
  b_obs.csv        observation patch on structured 64 at 2,000: drinking and eating change (treated and food arm
                   against noop) and the unpatched rates, per seed, for fed agents shown thirst and thirsty agents shown
                   satiety (obs_patch.summarise), within 4, 8 (the patched steps) and 16 steps (drank_k, ate_k) and
                   within the 16 followed steps (drank, ate)
  b_move.csv       where each arm of that observation patch sends the agent (treated: the water value; food: the food
                   value), against noop at 8 and 16 steps, per seed (patch_destination.table; closer_own is the
                   remembered water out of view that makes the event eligible, closer_home the main water)
  e_retention.csv  retention at horizon 8 per seed, body and memory: the share surviving at the low, the true and the
                   high body level, and high minus low (retention replay), with the main water
  f_retention_training.csv  the same over training on the four maps, seeds 1-3, updates 25-2,000
  d_training.csv   thirst 12 steps before the turn over training (200, 400, 1,000, 2,000), five seeds: closer to the
                   main water at 8 steps and drinking, treated minus noop (prereturn.summarise)
  e_arrival_maps.csv  thirst 12 steps before the turn on the four maps: by 4 steps after the turn (follow step lead + 4)
                   the share that has reached the main water and that has drunk from any water (column measure),
                   treated, noop and their difference, per map and seed
  a_arrival.csv    thirst 12 steps before the turn at every follow step 1-24: the share per arm that has reached the
                   main water, drunk, drunk first at the main water and eaten (prereturn.curves), per seed
  a_arrival_lead4.csv  the same for thirst and satiety 4 steps before the turn
  e_obs_training.csv  the observation patch over training on the four maps, seeds 1-3, updates 25-2,000: drinking and
                   eating within 4, 8 and 16 steps, treated and food against noop (obs_patch.summarise)
The pre-return patches act on trips (--eligibility trip_turn): one returned trip per agent and episode, the patch L
steps before its turn, scored against the trip's main water. Missing files stop the script.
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
STEPS = [1, 2, 4, 6, 8, 12, 16, 24]   # follow steps after the patch starts
ARRIVAL_STEPS = 24   # a_arrival: every follow step
MAP_TAGS = {"structds_tiles0064": "B", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45"}
DRAWS = 2000


def one(pattern):
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {len(found)}")
    return found[0]


# --- units: one analysis call on one run each, with its own generator (figdata_units) ------------------------------
def load(paths, loader):
    """A run's events: one CSV read as it is ("csv") or shards and continuations pooled (prereturn.pooled)."""
    if loader == "csv":
        if len(paths) != 1:
            raise SystemExit(f"loader csv reads one file, got {len(paths)}")
        return pr.agreed(pd.read_csv(paths[0]), paths[0])   # of a replayed run, the events that agreed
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


def u_curves(rng, paths):   # draws nothing
    return pr.curves(load(paths, "pooled"), ARRIVAL_STEPS)


def u_arrival(rng, paths, steps, measure):
    return pr.arrival_table(load(paths, "pooled"), list(steps), rng, DRAWS, measure=measure)


def outputs(R):
    rel = lambda path: os.path.relpath(path, R)

    def unit(kind, fn, paths, **kw):
        key = (kind,) + tuple(rel(p) for p in paths) + tuple(f"{k}={v!r}" for k, v in sorted(kw.items()))
        return Unit(key, fn, paths=list(paths), **kw)

    obs_dir = os.path.join(R, "main", "act3", "m3_obs_consumption_2000", "raw", "interventions", "obs_consumption_f97ef5e")
    if not os.path.isdir(obs_dir):
        raise SystemExit(f"{obs_dir} missing: collect m3_obs_consumption_2000 first")
    with_parts = lambda main_: [main_] + sorted(glob.glob(main_[:-4] + "_from*.csv"))   # continued shards, pooled
    chk = os.path.join(R, "appendix", "act3", "a_act3_checks", "raw", "interventions")
    # the pre-return patches on trips: thirst 12 and 4 and satiety 4 before the turn, four maps, five seeds
    pt = os.path.join(R, "main", "act3", "m3_prereturn_trip", "raw", "interventions", "prereturn_trip_6f46848")
    ot = os.path.join(R, "main", "act3", "m3_obs_training_maps", "raw", "interventions", "obs_consumption_f97ef5e")

    # b_obs, b_move: structured 64 at 2,000, per seed
    obs, move = [], []
    for s in range(1, 6):
        run = f"mt2_s64_structds_tiles0064_s{s}_002000"
        for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
            path = [one(os.path.join(obs_dir, f"{run}_{name}.csv"))]
            obs.append((dict(seed=s, patch=name, need=need), unit("obs", u_obs, path)))
            # where every arm of the observation patch sends the agent, treated (the water value) and food
            for arm in ("treated", "food"):
                move.append((dict(seed=s, patch=name, need=need, arm=arm),
                             unit("destination", u_dest, path, loader="csv", arm=arm, steps=(8, 16))))

    # d: thirst 12 steps before the turn over training, five seeds at 200, 400, 1,000 and 2,000 (2,000 is the main
    # run, pt; the earlier checkpoints the training check on trips)
    tt = os.path.join(chk, "prereturn_trip_training_f347357")
    if not os.path.isdir(tt):
        raise SystemExit(f"{tt} missing: collect a_act3_checks first")
    train = []
    for ckp in (200, 400, 1000, 2000):
        for s in range(1, 6):
            run = f"mt2_s64_structds_tiles0064_s{s}_{ckp:06d}"
            path = with_parts(one(os.path.join(pt if ckp == 2000 else tt, f"{run}_water_thirst_lead12.csv")))
            train.append((dict(seed=s, ckp=ckp), unit("prereturn", u_pre, path, loader="csv", steps=(8,), within=False)))

    # the pre-return patches at every follow step, structured 64: thirst 12 before (main figure) in a_arrival, thirst
    # and satiety 4 before (supplement) in a_arrival_lead4, so that the main figure reads only the files it draws
    arrival, arrival4 = [], []
    for s in range(1, 6):
        for name, rows in (("water_thirst_lead12", arrival), ("water_thirst_lead4", arrival4),
                           ("water_satiety_lead4", arrival4)):
            paths = with_parts(one(os.path.join(pt, f"mt2_s64_structds_tiles0064_s{s}_002000_{name}.csv")))
            rows.append((dict(seed=s, patch=name, lead=int(name.rsplit("lead", 1)[1])), unit("curves", u_curves, paths)))

    # e_obs_training: the observation patch over training on the four maps, seeds 1-3, updates 25-2,000
    otr = []
    for tag, label in MAP_TAGS.items():
        for ckp in (25, 50, 100, 200, 400, 1000, 2000):
            for s in (1, 2, 3):
                for need, name in (("fed", "obs_fed_shown10"), ("thirsty", "obs_thirsty_shown95")):
                    path = [one(os.path.join(obs_dir if ckp == 2000 else ot, f"mt2_s64_{tag}_s{s}_{ckp:06d}_{name}.csv"))]
                    otr.append((dict(map=label, ckp=ckp, seed=s, patch=name, need=need), unit("obs", u_obs, path)))

    # e_arrival_maps: reached the main water and drunk from any water by 4 steps after the agent's own turn (follow
    # step lead + 4), treated against noop, per map, patch and seed
    arr_maps = []
    for name, patch, lead in (("water_thirst_lead12", "thirst", 12),):
        for label, base in (("B", "structds_tiles0064"), ("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064"),
                            ("u45", "unstr_tiles0045")):
            for s in range(1, 6):
                paths = with_parts(one(os.path.join(pt, f"mt2_s64_{base}_s{s}_002000_{name}.csv")))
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
        "e_retention": ([], lambda r: retention(R)),
        "f_retention_training": ([], lambda r: retention_training(R)),
        "d_training": (us(train), d_training),
        "a_arrival": (us(arrival), lambda r: pd.concat(tagged(r, arrival))),
        "a_arrival_lead4": (us(arrival4), lambda r: pd.concat(tagged(r, arrival4))),
        "e_obs_training": (us(otr), e_obs_training),
        "e_arrival_maps": (us(arr_maps), lambda r: pd.concat(tagged(r, arr_maps))),
    }


RETENTION_COLS = ["seed", "body", "target", "level_low", "level_high", "gain_low", "gain_real", "gain_high",
                  "high_minus_low", "ci_low", "ci_high"]
# the two further measures of the body effect (supplement, Retention): the value replaced by the population mean
# (natural) and by another agent's value (donor), high minus low
RETENTION_MEASURES = ["natural_high_minus_low", "donor_high_minus_low"]


def retention(R):
    """e_retention: horizon 8, five seeds of B and the main water (no draws here: the intervals are retention.py's),
    with the two further measures of the body effect."""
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
    return r[RETENTION_COLS + RETENTION_MEASURES]


def retention_training(R):
    """f_retention_training: retention over training on the four maps, seeds 1-3, updates 25-2,000 (500 and 750 from
    fill_500_750_1e21be6, same protocol)."""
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
