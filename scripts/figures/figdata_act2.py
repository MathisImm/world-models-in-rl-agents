"""The numbers drawn in Fig. 3 (Act 2), as tidy CSVs, from the collected paper results.

    figdata_act2.py --results <Paper/paper_results> --out-dir <dir>

Through the analysis scripts' own summaries (necessity.summarise, path_fade.summarise, position_edit.release), with
the settings of the reported reads (follow step 8, ended holds kept, shadow-drift events kept):

  b_path.csv       forward progress per arm (alpha ladder, blind, scramble) and the share accounted for, per seed and
                   need, B at 2,000
  b_turn.csv       the turn toward where a rotated trace points (scramble arm, turn_toward_installed: cosine with the
                   reverse of the installed offset minus that with the agent's own) at follow steps 2-16, per seed
                   and need, B at 2,000
  b_rotation.csv   the course turn against the planted rotation (rotation_follow.summarise, step 8, eight bins), per
                   seed and need, on the four maps (Fig. 3b: structured 64)
  c_water.csv      drinking per arm, the slope on alpha and the share accounted for, per seed (thirsty agents), fading
                   the nearest water (supplement since 13 Oct; its training curve feeds e_training)
  c_home.csv       the same for the main-water fade (II.2.f/g; Fig. 3c since 13 Oct), thirsty agents and, from the
                   second run, hungry and fed ones, per seed and need (seed 1's thirsty shards 1-2 from the pilot)
  d_edit.csv       walk-back against the false shift per follow step and arm, released and held, per seed
  d_training.csv   forward progress per move with the trace intact, removed (alpha = 1) and rotated, per seed and need,
                   at updates 200, 400, 1,000 and 2,000 (Fig. 3d)
  e_training.csv   share of forward progress accounted for by the path trace (hungry and thirsty) and the slope of
                   drinking on alpha, per seed, at updates 200, 400, 1,000 and 2,000
  f_maps.csv       the path fade at 2,000 on B, structured 45 and unstructured 64 and 45, five seeds each: forward
                   progress per arm, the share accounted for and the scramble turn at follow step 8
Shards of one run are pooled as the analyses pool them (necessity.pooled_runs): stopped shards and their continuations
(<shard>_from<K>.csv) together. Missing files stop the script (2026-10-08).
"""
import argparse
import glob
import importlib.util
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "analysis")


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ANALYSIS, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


nec = _module("necessity")
pf = _module("path_fade")
pe = _module("position_edit")
rf = _module("rotation_follow")
STEP = 8
TURN_STEPS = (2, 4, 8, 12, 16)   # follow steps of the rotated-trace panel


def files(pattern, at_least=1):
    found = sorted(glob.glob(pattern))
    if len(found) < at_least:
        raise SystemExit(f"expected at least {at_least} files for {pattern}, found {len(found)}")
    return found


def item(results, section, place, name):
    path = os.path.join(results, section, place, name, "raw", "interventions")
    if not os.path.isdir(path):
        raise SystemExit(f"{path} missing: collect it first (collect_paper_results.py)")
    return path


def one_run(paths):
    runs = nec.pooled_runs(paths)
    if len(runs) != 1:
        raise SystemExit(f"expected one run in {paths[:2]}..., got {[r for r, _ in runs]}")
    name, d = runs[0]
    d, _ = nec.ended_holds(d, "keep", name)
    return name, nec.shadow_drift(d, "keep", name)


def path_rows(paths, rng, seed, ckp, steps=(STEP,)):
    """Forward progress at follow step 8 (every arm, the slope and the share accounted for) and, with steps, the turn
    toward where a rotated trace points (scramble arm) at each of those follow steps."""
    name, d = one_run(paths)
    out = pd.DataFrame(pf.summarise(d, sorted(set(steps) | {STEP}), rng, name))
    keep = ((out.metric == "forward") & (out.step == STEP)) | (out.metric == "turn_toward_installed")
    return out[keep].assign(seed=seed, ckp=ckp)


def water_rows(paths, rng, seed, ckp):
    name, d = one_run(paths)
    out = pd.DataFrame(nec.summarise(d, [STEP], rng, name))
    return out[out.metric == "drank"].assign(seed=seed, ckp=ckp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    R = args.results
    pfd = os.path.join(item(R, "main", "act2", "m2_path_fade"), "trained2000_fa99519")
    wf = item(R, "main", "act2", "m2_water_fade")
    ed = os.path.join(item(R, "main", "act2", "m2_position_edit"), "trained2000_fa99519")
    use = item(R, "main", "act2", "m2_use_training")
    B = "mt2_s64_structds_tiles0064_s{s}"

    hf = item(R, "main", "act2", "m2_home_fade")
    hfn = os.path.join(item(R, "main", "act2", "m2_home_fade_needs"), "home_fade_needs_5d0b038")
    path, water, home, edit, train, rot = [], [], [], [], [], []
    for s in range(1, 6):
        run = B.format(s=s)
        print(f"seed {s}", flush=True)
        shards = files(os.path.join(pfd, f"{run}_002000_path_fade_shard*.csv"), 4)
        path.append(path_rows(shards, rng, s, 2000, TURN_STEPS))
        name, dd = nec.pooled_runs(shards)[0]
        rot.append(rf.summarise(name, dd, STEP, 8)[0].assign(seed=s, map="B"))
        shards = files(os.path.join(wf, "trained2000_fa99519", f"{run}_002000_fade_thirsty_shard*.csv"), 5)
        if s == 2:   # shards 3, 6, 7 from the complete reruns (the stopped originals are not collected)
            shards += files(os.path.join(wf, "seed2_wf_fd728f9", f"{run}_002000_fade_thirsty_shard*.csv"), 3)
        water.append(water_rows(shards, rng, s, 2000))
        shards = files(os.path.join(hf, "home_fade_*", f"{run}_002000_home_fade_thirsty_shard*.csv"), 5)
        home.append(water_rows(shards, rng, s, 2000))
        home.append(water_rows(files(os.path.join(hfn, f"{run}_002000_home_fade_hungry_fed_shard*.csv"), 4), rng, s,
                               2000))
        for hold, pat in (("released", f"{run}_002000_position_hold0*.csv"),
                          ("held", f"{run}_002000_position_hold16_shard*.csv")):
            d = pe.pooled(files(os.path.join(ed, pat), 1))
            edit.append(pe.release(d, rng, 2000).assign(seed=s, hold=hold))
    u1000 = os.path.join(item(R, "main", "act2", "m2_use_1000"), "update1000_fades_9fd6905")
    for ckp in (200, 400, 1000):
        c6 = f"{ckp:06d}"
        for s in range(1, 6):
            run = B.format(s=s)
            if ckp == 1000:
                src = u1000
            elif s == 1:
                src = os.path.join(use, "peak_B200_3bb7060" if ckp == 200 else "peak_body_509ef6e")
            else:
                src = os.path.join(use, "trainlen_use_f833075")
            train.append(path_rows(files(os.path.join(src, f"{run}_{c6}_path_fade_shard*.csv"), 4), rng, s, ckp))
            train.append(water_rows(files(os.path.join(src, f"{run}_{c6}_fade_thirsty_shard*.csv"), 8), rng, s, ckp))
    # f: between maps - the path fade on the neighbours at 2,000, five seeds each (seed 1 of s45 and u64 from the
    # 5 October round, a_act2_checks; the rest from neighbours_use_a778386), read as the B seeds are
    chk = os.path.join(item(R, "appendix", "act2", "a_act2_checks"), "trained2000_fa99519")
    nb = os.path.join(item(R, "main", "act2", "m2_path_fade_maps"), "neighbours_use_a778386")
    maps = []
    for label, base in (("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064"), ("u45", "unstr_tiles0045")):
        for s in range(1, 6):
            src = chk if (s == 1 and label != "u45") else nb
            shards = files(os.path.join(src, f"mt2_s64_{base}_s{s}_002000_path_fade_shard*.csv"), 4)
            rows = path_rows(shards, rng, s, 2000, (STEP,))
            maps.append(rows.assign(map=label))
            name, dd = nec.pooled_runs(shards)[0]
            rot.append(rf.summarise(name, dd, STEP, 8)[0].assign(seed=s, map=label))
    paths, waters = pd.concat(path), pd.concat(water)
    f = pd.concat(maps + [paths.assign(map="B")])
    f = f[f.step == STEP]
    f.to_csv(os.path.join(args.out_dir, "f_maps.csv"), index=False)
    turn = paths[(paths.metric == "turn_toward_installed") & (paths.arm == "scramble")]
    turn.to_csv(os.path.join(args.out_dir, "b_turn.csv"), index=False)
    pd.concat(rot).to_csv(os.path.join(args.out_dir, "b_rotation.csv"), index=False)
    paths = paths[paths.metric == "forward"]
    paths.to_csv(os.path.join(args.out_dir, "b_path.csv"), index=False)
    waters.to_csv(os.path.join(args.out_dir, "c_water.csv"), index=False)
    pd.concat(home).to_csv(os.path.join(args.out_dir, "c_home.csv"), index=False)
    pd.concat(edit).to_csv(os.path.join(args.out_dir, "d_edit.csv"), index=False)
    t = pd.concat(train + [paths, waters])
    keep = t.arm.isin(["share accounted (scramble floor)", "slope on alpha"])
    t[keep].to_csv(os.path.join(args.out_dir, "e_training.csv"), index=False)
    # Fig. 3d (11 Oct): forward progress with the trace intact (fade_000), removed (fade_100) and rotated (scramble), per
    # seed, need and checkpoint - the behaviour behind the share
    arms = t[(t.metric == "forward") & t.arm.isin(["fade_000", "fade_100", "scramble"])]
    arms.to_csv(os.path.join(args.out_dir, "d_training.csv"), index=False)
    print(f"wrote b_path, b_turn, b_rotation, c_water, c_home, d_edit, d_training, e_training, f_maps to {args.out_dir}")


if __name__ == "__main__":
    main()
