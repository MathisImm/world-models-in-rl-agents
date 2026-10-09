"""The numbers drawn in Fig. 3 (Act 2), as tidy CSVs, from the collected paper results.

    figdata_act2.py --results <Paper/paper_results> --out-dir <dir>

Through the analysis scripts' own summaries (necessity.summarise, path_fade.summarise, position_edit.release), with
the settings of the reported reads (follow step 8, ended holds kept, shadow-drift events kept):

  b_path.csv       forward progress per arm (alpha ladder, blind, scramble) and the share accounted for, per seed and
                   need, B at 2,000
  c_water.csv      drinking per arm, the slope on alpha and the share accounted for, per seed (thirsty agents)
  d_edit.csv       walk-back against the false shift per follow step and arm, released and held, per seed
  e_training.csv   share of forward progress accounted for by the path trace (hungry and thirsty) and the slope of
                   drinking on alpha, per seed, at updates 200, 400 and 2,000 (1,000 pending)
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
STEP = 8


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


def path_rows(paths, rng, seed, ckp):
    name, d = one_run(paths)
    out = pd.DataFrame(pf.summarise(d, [STEP], rng, name))
    return out[out.metric == "forward"].assign(seed=seed, ckp=ckp)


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

    path, water, edit, train = [], [], [], []
    for s in range(1, 6):
        run = B.format(s=s)
        print(f"seed {s}", flush=True)
        path.append(path_rows(files(os.path.join(pfd, f"{run}_002000_path_fade_shard*.csv"), 4), rng, s, 2000))
        shards = files(os.path.join(wf, "trained2000_fa99519", f"{run}_002000_fade_thirsty_shard*.csv"), 5)
        if s == 2:   # shards 3, 6, 7 from the complete reruns (the stopped originals are not collected)
            shards += files(os.path.join(wf, "seed2_wf_fd728f9", f"{run}_002000_fade_thirsty_shard*.csv"), 3)
        water.append(water_rows(shards, rng, s, 2000))
        for hold, pat in (("released", f"{run}_002000_position_hold0*.csv"),
                          ("held", f"{run}_002000_position_hold16_shard*.csv")):
            d = pe.pooled(files(os.path.join(ed, pat), 1))
            edit.append(pe.release(d, rng, 2000).assign(seed=s, hold=hold))
    for ckp, folder in ((200, None), (400, None)):
        c6 = f"{ckp:06d}"
        for s in range(1, 6):
            run = B.format(s=s)
            if s == 1:
                src = os.path.join(use, "peak_B200_3bb7060" if ckp == 200 else "peak_body_509ef6e")
            else:
                src = os.path.join(use, "trainlen_use_f833075")
            train.append(path_rows(files(os.path.join(src, f"{run}_{c6}_path_fade_shard*.csv"), 4), rng, s, ckp))
            train.append(water_rows(files(os.path.join(src, f"{run}_{c6}_fade_thirsty_shard*.csv"), 8), rng, s, ckp))
    paths, waters = pd.concat(path), pd.concat(water)
    paths.to_csv(os.path.join(args.out_dir, "b_path.csv"), index=False)
    waters.to_csv(os.path.join(args.out_dir, "c_water.csv"), index=False)
    pd.concat(edit).to_csv(os.path.join(args.out_dir, "d_edit.csv"), index=False)
    t = pd.concat(train + [paths, waters])
    keep = t.arm.isin(["share accounted (scramble floor)", "slope on alpha"])
    t[keep].to_csv(os.path.join(args.out_dir, "e_training.csv"), index=False)
    print(f"wrote b_path, c_water, d_edit, e_training to {args.out_dir}")


if __name__ == "__main__":
    main()
