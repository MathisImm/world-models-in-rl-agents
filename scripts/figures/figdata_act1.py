"""The numbers drawn in Fig. 2 (Act 1), as tidy CSVs, from the collected paper results.

    figdata_act1.py --results <Paper/paper_results> --out-dir <dir>

Reads the items of rl-mt-repro/paper/results_manifest.csv (m1_memory_B, m1_memoryless, m1_returns, m1_training,
m1_environment, a6_training_u64) through the analysis scripts' own functions and writes one CSV per panel:

  b_age.csv        gain of c beyond the frame, position family, per seed and age, B and the memoryless control
  c_bound.csv      gain of c beyond 8/16/32-frame buffers for the 8/16/32-step path offsets, the nearest water and
                   foliage out of view and the main water, per seed and age (B and the memoryless control to 256)
  c_view.csv       the same targets beyond the current view only, ages 16-256, B and the memoryless control
  d_returns.csv    trip outcomes per seed, B and the memoryless control (excursion summaries)
  e_training.csv   errors of c+X and of the shuffled control within the 12-20-tile bin of the 16-step offset at age 32,
                   per checkpoint and seed, B and unstructured 64 (per-bin refit)
  e_gain.csv       over training, the within-bin gain averaged with equal weight per distance bin (balanced refit,
                   refit_summary.bin_mean_gain) over the bins with 100 test records at every checkpoint of every
                   network compared, for the 8-step offset at age 16 and the 16-step offset at age 32,
                   per checkpoint and seed, B and unstructured 64
  e_gain_bins.csv  the same within-bin gain in every distance bin, with its test records (the supplement: every bin shows
                   the shape; bins under 100 records are not used in the main panel)
  e_returns.csv    share of trips returning to the main water per checkpoint and seed, B and unstructured 64
  e_survival.csv   median life and the share alive at age 64 per checkpoint and seed, B and unstructured 64 seeds 1-3
                   (survival.py, Kaplan-Meier; a5_survival)
  f_env.csv        within-bin gain at age 64 (8-step offset at 2-8 tiles; spawn offset, all bins), per network, four
                   maps, from the refit across 20 networks; and the share returned per network
Every file a panel needs must exist; a missing one stops the script (2026-10-08).
"""
import argparse
import glob
import importlib.util
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "analysis")


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ANALYSIS, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ps, bc, rs = _module("probe_summary"), _module("behaviour_curve"), _module("refit_summary")
B_REFIT = "matched_refit_B_full_b63cb9e"   # B seeds 1-3 over every checkpoint from update 0 (9 Oct; replaces 3f98818)
SEED = re.compile(r"_s(\d+)(_\d{6})?$")
MAPS = {"structds_tiles0064": "B", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45",
        "structds_tiles0064_nomem": "memoryless"}


def files(pattern, at_least=1):
    found = sorted(glob.glob(pattern))
    if len(found) < at_least:
        raise SystemExit(f"expected at least {at_least} files for {pattern}, found {len(found)}")
    return found


def item(results, section, place, name):
    path = os.path.join(results, section, place, name, "raw")
    if not os.path.isdir(path):
        raise SystemExit(f"{path} missing: collect it first (collect_paper_results.py)")
    return path


def run_map(run):
    base = SEED.sub("", run).replace("mt2_s64_", "")
    if base not in MAPS:
        raise SystemExit(f"{run}: map {base!r} not known")
    return MAPS[base], int(SEED.search(run).group(1))


def gains(root, part, baseline, folder=None):
    g = ps.gains(ps.load([root], folder or part), part, baseline)
    g[["map", "seed"]] = g.run.apply(lambda r: pd.Series(run_map(r)))
    return g.assign(baseline=baseline)


def within_bin(csv, bins, label_map):
    """1 - sum n e(c+X) / sum n e(shuffled) over the given bins (per-bin refit), per network label."""
    d = pd.read_csv(csv)
    d = d[(d["mode"] == "per_bin") & d["bin"].isin(bins)]
    x = d.input.str.extract(r"^c\+(.*)$")[0].dropna().unique()
    if len(x) != 1:
        raise SystemExit(f"{csv}: expected one c+X input, got {x}")
    x = x[0]
    rows = []
    for ckp, g in d.groupby("ckp"):
        a, b = g[g.input == f"c+{x}"].set_index("bin"), g[g.input == f"c_shuffled+{x}"].set_index("bin")
        common = a.index.intersection(b.index)
        w = a.loc[common, "n"]
        m, s = label_map(ckp)
        rows.append({"map": m, "seed": s, "gain": 1 - (a.loc[common, "error"] * w).sum() / (b.loc[common, "error"] * w).sum(),
                     "n": int(w.sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    R = args.results
    mem = os.path.join(item(R, "main", "act1", "m1_memory_B"), "probe_round2000_fa99519")
    nomem = os.path.join(item(R, "main", "act1", "m1_memoryless"), "probe_round_nomem2000_73fe140")

    ages = os.path.join(item(R, "main", "act1", "m1_memory_ages"), "probe_ages_66607ef")    # 128, 256; memory_view
    home = os.path.join(item(R, "main", "act1", "m1_home_water"), "probe_home_0ad4f63")     # the main water, 16-256
    nmbuf = os.path.join(item(R, "main", "act1", "m1_memoryless_buffers"), "probe_nomem_buffers_e5a6873")  # 16/32 views

    # b: position family by age (8-64 from the probe rounds, 128 and 256 from probe_ages; B and memoryless)
    b = pd.concat([gains(mem, "position", "frame"), gains(nomem, "position", "frame"), gains(ages, "position", "frame")])
    b[["map", "seed", "target", "age", "gain", "err_c_x", "err_shuffled_x", "n", "flag"]].to_csv(
        os.path.join(args.out_dir, "b_age.csv"), index=False)

    # c: beyond the buffers (8/16/32 views), and c_view: beyond the current view, for the path offsets, the nearest
    # water and foliage and the main water, ages 16-256, B and memoryless
    c = pd.concat([gains(r, "memory", f"buffer{k}") for r in (mem, nomem, ages, home, nmbuf) for k in (8, 16, 32)
                   if not (r == nomem and k != 8) and not (r == nmbuf and k == 8)])
    dup = c.duplicated(["map", "seed", "target", "age", "baseline"])
    if dup.any():
        raise SystemExit(f"c_bound: {dup.sum()} cells fitted in more than one round")
    c = c[c.target.str.startswith("past_offset_") | c.target.str.startswith("nearest_") | (c.target == "home_water")]
    c[["map", "seed", "target", "age", "baseline", "gain", "err_c_x", "err_shuffled_x", "n", "flag"]].to_csv(
        os.path.join(args.out_dir, "c_bound.csv"), index=False)
    v = pd.concat([gains(ages, "memory", "frame", folder="memory_view"), gains(ages, "memory", "frame"),
                   gains(home, "memory", "frame")])
    v[["map", "seed", "target", "age", "baseline", "gain", "err_c_x", "err_shuffled_x", "n", "flag"]].to_csv(
        os.path.join(args.out_dir, "c_view.csv"), index=False)

    # d: returns, B against the memoryless control
    ret = item(R, "main", "act1", "m1_returns")
    exc = files(os.path.join(ret, "behaviour_maps2000_6dae119", "mt2_s64_structds_tiles0064_s?_002000_excursions.csv"), 5) \
        + files(os.path.join(ret, "act1_controls_73fe140", "mt2_s64_structds_tiles0064_nomem_s?_002000_excursions.csv"), 5)
    d = bc.load(exc)
    d = d[d.metric.isin(["share_returned", "efficiency", "retrace_share", "share_ended"])]
    d = d.assign(map=d["map"].map({"structds_tiles0064": "B", "structds_tiles0064_nomem": "memoryless"}),
                 per_life=d.n / d.n_lives)
    d[["map", "seed", "metric", "value", "ci_low", "ci_high", "per_life"]].to_csv(
        os.path.join(args.out_dir, "d_returns.csv"), index=False)

    # e: training, within the 12-20-tile bin of the 16-step offset at age 32
    tr, u64 = item(R, "main", "act1", "m1_training"), item(R, "appendix", "A6_training", "a6_training_u64")
    parts = []
    for m, pat in (("B", os.path.join(tr, B_REFIT, "B_s?_past_offset_16_age32.csv")),
                   ("u64", os.path.join(u64, "trainlen_u64_s?_f9d5585", "refit", "u64_s?_past_offset_16_age32.csv"))):
        for f in files(pat, 3):
            t = pd.read_csv(f)
            t = t[(t["mode"] == "per_bin") & (t["bin"] == "12-20") & t.input.isin(["c+obs_hist8", "c_shuffled+obs_hist8"])]
            seed = int(re.search(r"_s(\d)_past", os.path.basename(f)).group(1))
            parts.append(t.assign(map=m, seed=seed)[["map", "seed", "ckp", "input", "error", "n"]])
    pd.concat(parts).to_csv(os.path.join(args.out_dir, "e_training.csv"), index=False)
    parts = []
    for target, age in (("past_offset_8", 16), ("past_offset_16", 32)):
        found = [(m, f) for m, pat in (("B", os.path.join(tr, B_REFIT, f"B_s?_{target}_age{age}.csv")),
                                       ("u64", os.path.join(u64, "trainlen_u64_s?_f9d5585", "refit",
                                                            f"u64_s?_{target}_age{age}.csv")))
                 for f in files(pat, 3)]
        tables = {f: pd.read_csv(f) for _, f in found}
        common = set.intersection(*(set(rs.well_sampled_bins(t, "obs_hist8")) for t in tables.values()))
        if not common:
            raise SystemExit(f"{target} at age {age}: no bin with 100 test records at every checkpoint of every network")
        for m, f in found:
            seed = int(re.search(r"_s(\d)_past", os.path.basename(f)).group(1))
            g = rs.bin_mean_gain(tables[f], "obs_hist8", "balanced", bins=sorted(common))
            parts.append(g.assign(map=m, seed=seed, target=target, age=age))
    pd.concat(parts)[["map", "seed", "target", "age", "ckp", "gain", "bins", "n"]].to_csv(
        os.path.join(args.out_dir, "e_gain.csv"), index=False)
    parts = []
    for target, age in (("past_offset_8", 16), ("past_offset_16", 32)):
        for m, pat in (("B", os.path.join(tr, B_REFIT, f"B_s?_{target}_age{age}.csv")),
                       ("u64", os.path.join(u64, "trainlen_u64_s?_f9d5585", "refit", f"u64_s?_{target}_age{age}.csv"))):
            for f in files(pat, 3):
                seed = int(re.search(r"_s(\d)_past", os.path.basename(f)).group(1))
                t = pd.read_csv(f)
                for b in sorted(set(t[t["mode"] == "balanced"].bin)):
                    g = rs.bin_mean_gain(t, "obs_hist8", "balanced", bins=[b])
                    parts.append(g.assign(map=m, seed=seed, target=target, age=age, bin=b))
    pd.concat(parts)[["map", "seed", "target", "age", "bin", "ckp", "gain", "n"]].to_csv(
        os.path.join(args.out_dir, "e_gain_bins.csv"), index=False)
    curve = bc.load(files(os.path.join(tr, "behaviour_curve_222d629", "*_excursions.csv"), 3)
                    + files(os.path.join(u64, "trainlen_u64_s?_f9d5585", "behaviour", "*_excursions.csv"), 3))
    curve = curve[curve.metric == "share_returned"].assign(
        map=lambda x: x["map"].map({"structds_tiles0064": "B", "unstr_tiles0064": "u64"}))
    if curve["map"].isna().any():
        raise SystemExit("unexpected map in the training excursions")
    curve[["map", "seed", "ckp", "value", "ci_low", "ci_high"]].to_csv(os.path.join(args.out_dir, "e_returns.csv"),
                                                                      index=False)

    # e: survival along the same training trajectories
    sv = item(R, "appendix", "A5_returns", "a5_survival")
    surv = pd.concat([pd.read_csv(f) for f in files(os.path.join(sv, "survival_3ed9a90", "trainlen_*_s?.csv"), 6)])
    surv[["map", "seed"]] = surv.run.apply(lambda r: pd.Series(run_map(r)))
    if not set(surv["map"]) == {"B", "u64"}:
        raise SystemExit(f"unexpected maps in the training survival: {sorted(set(surv['map']))}")
    surv[["map", "seed", "ckp", "median", "alive_64", "lives"]].to_csv(os.path.join(args.out_dir, "e_survival.csv"),
                                                                    index=False)

    # f: environment at matched distance, and returns per map
    env = item(R, "main", "act1", "m1_environment")
    label = lambda k: (k.split("_s")[0], int(k.split("_s")[1]))
    f8 = within_bin(os.path.join(env, "refit_maps2000_u45_6dae119", "past_offset_8_age64.csv"), ["2-4", "4-6", "6-8"], label)
    fs = within_bin(os.path.join(env, "refit_maps2000_u45_6dae119", "spawn_offset_age64.csv"),
                    ["0-5", "5-10", "10-20", "20-30", "30+"], label)
    f = pd.concat([f8.assign(target="8-step path (2-8 tiles)"), fs.assign(target="spawn offset")])
    ex = bc.load(files(os.path.join(env, "behaviour_maps2000_6dae119", "*_002000_excursions.csv"), 15)
                 + files(os.path.join(ret, "behaviour_maps2000_6dae119", "mt2_s64_structds_tiles0064_s?_002000_excursions.csv"), 5))
    ex = ex[ex.metric == "share_returned"].assign(map=lambda x: x["map"].map(
        {"structds_tiles0064": "B", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45"}),
        seed=lambda x: x.seed.astype(int))
    f = pd.concat([f, ex[["map", "seed", "value"]].rename(columns={"value": "gain"}).assign(target="returned")])
    f.to_csv(os.path.join(args.out_dir, "f_env.csv"), index=False)
    print(f"wrote b_age, c_bound, c_view, d_returns, e_training, e_gain, e_gain_bins, e_returns, e_survival, f_env to "
          f"{args.out_dir}")


if __name__ == "__main__":
    main()
