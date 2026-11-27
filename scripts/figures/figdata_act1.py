"""The numbers drawn in Fig. 2 (Act 1), as tidy CSVs, from the collected paper results.

    figdata_act1.py --results <Paper/paper_results> --out-dir <dir> (--all | --only <file>,...) --workers N

The command line of figdata_units.py (22 Nov); nothing here draws, so --workers has no effect.

Reads the items of rl-mt-repro/paper/results_manifest.csv (m1_memory_B, m1_memoryless, m1_returns, m1_training,
m1_environment, a6_training_u64) through the analysis scripts' own functions and writes one CSV per panel:

  b_age.csv        gain of c beyond the frame, position family, per seed and age, B and the memoryless control
  c_bound.csv      gain of c beyond 8/16/32-frame buffers for the 8/16/32-step path offsets, the nearest water and
                   foliage out of view and the main water, per seed and age (B and the memoryless control to 256)
  c_view.csv       the same targets beyond the current view only, ages 16-256, B and the memoryless control
  d_returns.csv    trip outcomes per seed, B and the memoryless control (excursion summaries), and the median life
                   (metric median_life, survival.py; a5_survival)
  e_gain.csv       over training, the within-bin gain averaged with equal weight per distance bin (balanced refit,
                   refit_summary.bin_mean_gain; per-bin refit since 11 Oct) over the bins with 100 test records at every checkpoint of every
                   network compared, from 2 tiles up (common_bins), for the 8-step offset at age 16 and the 16-step offset at age 32,
                   per checkpoint and seed, B, structured 45 and unstructured 64
  e_returns.csv    share of trips returning to the main water per checkpoint and seed, B, structured 45 and
                   unstructured 64 (the supplement since 11 Oct)
  e_survival.csv   median life and the share alive at age 64 per checkpoint and seed, the four maps, seeds 1-3 (17 Oct)
                   (survival.py, Kaplan-Meier; a5_survival)
  e_direction.csv  the share of predictions within 45 degrees of the true direction, 16 steps back at age 32 on straight
                   paths with an 8-12-tile true offset, c with the last 8 views against its shuffled control, per
                   checkpoint up to 2,000, B seed 1 (matched_distance.py on the training-length probes; a6_training)
  f_env.csv        Fig. 2e: the 8-step offset beyond 8 views at ages 16, 32 and 64, averaged with equal weight over the
                   bins common to all 20 networks at every age (common_bins, the rule of e_gain), per network, four
                   maps, from the per-bin refit across the networks on d's edges; and the share of trips returned
                   per network (stated in the text)
Every file a panel needs must exist; a missing one stops the script (2026-10-08).
"""
import glob
import importlib.util
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "analysis")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from figdata_units import build, parse_args   # noqa: E402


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


EDGE = 2   # bins below 2 tiles are an edge effect of a probe fitted across distances (negative gains; figS_act1 c)


MODE = "per_bin"   # Fig. 2d-e (11 Oct): one probe per bin, so the gain within a bin does not depend on the distance mix


def common_bins(tables, x):
    """The bins of true distance used for a comparison (Fig. 2d and e, one rule): at least 100 test records for c+X at
    every checkpoint or network of every table compared (refit_summary.well_sampled_bins), from EDGE tiles up."""
    common = set.intersection(*(set(rs.well_sampled_bins(t, x, MODE)) for t in tables))
    bins = sorted(b for b in common if float(b.split("-")[0].rstrip("+")) >= EDGE)
    if not bins:
        raise SystemExit(f"no bin from {EDGE} tiles with 100 test records in every table compared")
    return bins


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


def outputs(R):
    """Every output reads tables the analyses wrote (their intervals included) and draws nothing, so it has no units."""
    mem = os.path.join(item(R, "main", "act1", "m1_memory_B"), "probe_round2000_fa99519")
    nomem = os.path.join(item(R, "main", "act1", "m1_memoryless"), "probe_round_nomem2000_73fe140")
    ages = os.path.join(item(R, "main", "act1", "m1_memory_ages"), "probe_ages_66607ef")    # 128, 256; memory_view
    home = os.path.join(item(R, "main", "act1", "m1_home_water"), "probe_home_0ad4f63")     # the main water, 16-256
    nmbuf = os.path.join(item(R, "main", "act1", "m1_memoryless_buffers"), "probe_nomem_buffers_e5a6873")  # 16/32 views
    nm256 = os.path.join(item(R, "main", "act1", "m1_memoryless_256"), "probe_nomem256_f3af173")  # the control at 256
    ret = item(R, "main", "act1", "m1_returns")
    tr, u64 = item(R, "main", "act1", "m1_training"), item(R, "appendix", "A6_training", "a6_training_u64")
    s45 = item(R, "appendix", "A6_training", "a6_training_s45")
    u45 = item(R, "appendix", "A6_training", "a6_training_u45")
    curves = {"B": lambda t, a: os.path.join(tr, B_REFIT, f"B_s?_{t}_age{a}.csv"),
              "u64": lambda t, a: os.path.join(u64, "trainlen_u64_s?_f9d5585", "refit", f"u64_s?_{t}_age{a}.csv"),
              "s45": lambda t, a: os.path.join(s45, "trainlen_s45_s?_6e21b70", "refit", f"s45_s?_{t}_age{a}.csv"),
              "u45": lambda t, a: os.path.join(u45, "trainlen_u45_s?_ed2d0d5", "refit", f"u45_s?_{t}_age{a}.csv")}
    COLS = ["map", "seed", "target", "age", "baseline", "gain", "err_c_x", "err_shuffled_x", "n", "flag"]

    def control_256(d, new):
        """The memoryless control at age 256 from its 9,600-episode collection (every seed has 100 test records there);
        the fits of the 2,000 pools at 256 (cells withheld on up to four seeds) are dropped."""
        old = (d["map"] == "memoryless") & (d.age == 256)
        if new.empty or set(new["map"]) != {"memoryless"} or set(new.age) != {256}:
            raise SystemExit("the age-256 control collection holds no memoryless fits at 256")
        return pd.concat([d[~old], new])

    def b_age():   # position family by age (8-64 from the probe rounds, 128 and 256 from probe_ages; B and memoryless)
        b = pd.concat([gains(mem, "position", "frame"), gains(nomem, "position", "frame"),
                       gains(ages, "position", "frame")])
        b = control_256(b, gains(nm256, "position", "frame"))
        return b[["map", "seed", "target", "age", "gain", "err_c_x", "err_shuffled_x", "n", "flag"]]

    def c_bound():   # beyond the buffers (8/16/32 views): the path offsets, nearest water and foliage, the main water
        c = pd.concat([gains(r, "memory", f"buffer{k}") for r in (mem, nomem, ages, home, nmbuf) for k in (8, 16, 32)
                       if not (r == nomem and k != 8) and not (r == nmbuf and k == 8)])
        dup = c.duplicated(["map", "seed", "target", "age", "baseline"])
        if dup.any():
            raise SystemExit(f"c_bound: {dup.sum()} cells fitted in more than one round")
        c = control_256(c, pd.concat([gains(nm256, "memory", f"buffer{k}") for k in (8, 16, 32)]))
        c = c[c.target.str.startswith("past_offset_") | c.target.str.startswith("nearest_") | (c.target == "home_water")]
        return c[COLS]

    def c_view():   # the same targets beyond the current view, ages 16-256, B and memoryless
        v = pd.concat([gains(ages, "memory", "frame", folder="memory_view"), gains(ages, "memory", "frame"),
                       gains(home, "memory", "frame")])
        return control_256(v, gains(nm256, "memory", "frame"))[COLS]

    def d_returns():   # returns, B against the memoryless control
        exc = files(os.path.join(ret, "behaviour_maps2000_6dae119", "mt2_s64_structds_tiles0064_s?_002000_excursions.csv"), 5) \
            + files(os.path.join(ret, "act1_controls_73fe140", "mt2_s64_structds_tiles0064_nomem_s?_002000_excursions.csv"), 5)
        d = bc.load(exc)
        d = d[d.metric.isin(["share_returned", "efficiency", "retrace_share", "share_ended"])]
        d = d.assign(map=d["map"].map({"structds_tiles0064": "B", "structds_tiles0064_nomem": "memoryless"}),
                     per_life=d.n / d.n_lives)
        sv = item(R, "appendix", "A5_returns", "a5_survival")   # the median life, the third measure of Fig. S3 (26 Nov)
        life = pd.concat([pd.read_csv(f) for f in files(os.path.join(sv, "survival_3ed9a90", "B2000.csv"))
                          + files(os.path.join(sv, "survival_3ed9a90", "memoryless2000.csv"))])
        life[["map", "seed"]] = life.run.apply(lambda r: pd.Series(run_map(r)))
        if sorted(life.groupby("map").size().items()) != [("B", 5), ("memoryless", 5)]:
            raise SystemExit(f"median life: expected five seeds each, got {life.groupby('map').size().to_dict()}")
        life = life.assign(metric="median_life", value=life["median"], ci_low=life.median_lo, ci_high=life.median_hi,
                           per_life=float("nan"))
        d = pd.concat([d, life], ignore_index=True)
        return d[["map", "seed", "metric", "value", "ci_low", "ci_high", "per_life"]]

    def e_gain():
        parts = []
        for target, age in (("past_offset_8", 16), ("past_offset_16", 32)):
            found = [(m, f) for m, pat in curves.items() for f in files(pat(target, age), 3)]
            tables = {f: pd.read_csv(f) for _, f in found}
            common = common_bins(tables.values(), "obs_hist8")
            for m, f in found:
                seed = int(re.search(r"_s(\d)_past", os.path.basename(f)).group(1))
                g = rs.bin_mean_gain(tables[f], "obs_hist8", MODE, bins=common)
                parts.append(g.assign(map=m, seed=seed, target=target, age=age))
        return pd.concat(parts)[["map", "seed", "target", "age", "ckp", "gain", "bins", "n"]]

    def e_returns():
        curve = bc.load(files(os.path.join(tr, "behaviour_curve_222d629", "*_excursions.csv"), 3)
                        + files(os.path.join(u64, "trainlen_u64_s?_f9d5585", "behaviour", "*_excursions.csv"), 3)
                        + files(os.path.join(s45, "trainlen_s45_s?_6e21b70", "behaviour", "*_excursions.csv"), 3)
                        + files(os.path.join(u45, "trainlen_u45_s?_ed2d0d5", "behaviour", "*_excursions.csv"), 3))
        curve = curve[curve.metric == "share_returned"].assign(
            map=lambda x: x["map"].map({"structds_tiles0064": "B", "unstr_tiles0064": "u64", "structds_tiles0045": "s45",
                                        "unstr_tiles0045": "u45"}))
        if curve["map"].isna().any():
            raise SystemExit("unexpected map in the training excursions")
        return curve[["map", "seed", "ckp", "value", "ci_low", "ci_high"]]

    def e_direction():   # Fig. S4d: the direction share, which ridge shrinkage cannot produce (26 Nov)
        tl = item(R, "appendix", "A6_training", "a6_training")
        d = pd.read_csv(files(os.path.join(tl, "trainlen_B_dba2c7b", "matched_82e9f7d", "path.csv"))[0])
        d = d[(d.target == "past_offset_16") & (d.age == 32) & (d.bin == "8-12") & (d.path == "straight")
              & d.input.isin(["c+obs_hist8", "c_shuffled+obs_hist8"]) & (d.ckp > 0) & (d.ckp <= 2000)]
        if d.groupby("input").size().nunique() != 1 or len(d) == 0:
            raise SystemExit("direction share: the two inputs must cover the same checkpoints")
        return d[["ckp", "input", "n", "within45"]].sort_values(["input", "ckp"])

    def e_survival():   # survival along the same training trajectories
        sv = item(R, "appendix", "A5_returns", "a5_survival")
        # B and unstructured 64 from the 9 Oct run, structured 45 and unstructured 45 from the 17 Oct run (seeds 1-3 each)
        surv = pd.concat([pd.read_csv(f) for f in files(os.path.join(sv, "survival_3ed9a90", "trainlen_*_s?.csv"), 6)
                          + files(os.path.join(sv, "survival_2fc3e9c", "trainlen_*_s?.csv"), 6)])
        surv[["map", "seed"]] = surv.run.apply(lambda r: pd.Series(run_map(r)))
        if not set(surv["map"]) == {"B", "s45", "u64", "u45"}:
            raise SystemExit(f"unexpected maps in the training survival: {sorted(set(surv['map']))}")
        return surv[["map", "seed", "ckp", "median", "alive_64", "lives"]]

    def f_env():
        # e (written as f_env.csv): between maps, the 8-step offset beyond 8 views at ages 16, 32 and 64 within the bins
        # of true distance common to all 20 networks at every age (the rule of panel d; balanced refit across the
        # networks), and the share of trips returning to the main water per network
        env = item(R, "main", "act1", "m1_environment")    # the excursions per map
        eb_root = os.path.join(item(R, "main", "act1", "m1_environment_bins"), "refit_maps2000_d_edges_09e5df5")  # d's edges
        T = {age: pd.read_csv(os.path.join(eb_root, f"past_offset_8_age{age}.csv")) for age in (16, 32, 64)}
        eb = common_bins(T.values(), "obs_hist8")
        parts = []
        for age, t in T.items():
            g = rs.bin_mean_gain(t, "obs_hist8", MODE, bins=eb)
            g[["map", "seed"]] = g.ckp.apply(lambda k: pd.Series((k.split("_s")[0], int(k.split("_s")[1]))))
            parts.append(g.assign(measure="8 steps back", age=age))
        f = pd.concat(parts)
        if f.gain.isna().any() or set(f["map"]) != set(MAPS.values()) - {"memoryless"}:
            raise SystemExit("f_env: a network lacks a common bin, or the maps are not the four of the comparison")
        ex = bc.load(files(os.path.join(env, "behaviour_maps2000_6dae119", "*_002000_excursions.csv"), 15)
                     + files(os.path.join(ret, "behaviour_maps2000_6dae119", "mt2_s64_structds_tiles0064_s?_002000_excursions.csv"), 5))
        ex = ex[ex.metric == "share_returned"].assign(map=lambda x: x["map"].map(
            {"structds_tiles0064": "B", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45"}),
            seed=lambda x: x.seed.astype(int))
        return pd.concat([f[["map", "seed", "measure", "age", "gain", "bins", "n"]],
                          ex[["map", "seed"]].assign(measure="returned", gain=ex.value.to_numpy())])

    fns = (b_age, c_bound, c_view, d_returns, e_gain, e_returns, e_survival, e_direction, f_env)
    return {fn.__name__: ([], lambda r, fn=fn: fn()) for fn in fns}


def main(argv=None):
    args = parse_args(__doc__, argv)
    build(outputs(args.results), args)


if __name__ == "__main__":
    main()
