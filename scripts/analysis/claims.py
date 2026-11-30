"""The paper's reported numbers, each computed from the collected results: the registry check_claims.py reads.

Every number in the text that is wrapped as \\claim{key}{text} has an entry here: key -> (what it is, a function of the
results folder returning the numbers the text states). The text's numbers and the computed ones are compared by
check_claims.py after rounding the computed ones to the decimals typed, as a sorted list (so "-8 to -22" and a computed
[-22, -8] agree). A function returns exactly the numbers the wrapped text contains, in any order: a range is [min, max],
a count is [k] or [k, n] for "k of n". Sources are the figure data (figdata_act*.py), the supplement's generated CSVs
(sample_tables.py, probe_tables.py) and, where nothing else holds the
number, a probe round read through probe_summary. A missing file stops the check (2026-10-13).
"""
import functools
import glob
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@functools.lru_cache(maxsize=None)
def _csv(results, rel):
    path = os.path.join(results, rel)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing (rebuild the figure data or the supplement tables)")
    return pd.read_csv(path)


def _replay_agreement(r):
    """replay_agreement.csv: the 20 runs behind Fig. 4b, c (four map types x five seeds, thirst 12 before the turn)."""
    d = _csv(r, "replay_agreement.csv")
    maps = d.run.str.replace(r"_s\d+$", "", regex=True)
    if len(d) != 20 or maps.nunique() != 4 or (maps.value_counts() != 5).any() or set(d.design) != {"water_thirst_lead12"}:
        raise ValueError(f"replay_agreement.csv: expected four map types x five seeds of water_thirst_lead12, got {len(d)} rows")
    return d


def rng(values, scale=1.0, absolute=False):
    """[min, max] of a series, scaled (points: 100) and optionally as magnitudes; refuses an empty series."""
    v = np.asarray(values, float) * scale
    v = v[np.isfinite(v)]
    if not len(v):
        raise ValueError("no values")
    if absolute:
        v = np.abs(v)
    return [float(v.min()), float(v.max())]


# --- Act 2: the main-water fade (Fig. 3c; figdata act2/c_home.csv, c_water.csv) -----------------------------------
NEEDS3 = ("thirsty", "hungry", "fed")


def _path_arm(r, arm):
    """Fig. 3b: forward progress per move in one arm (fade_000 intact, fade_100 removed), thirsty and hungry walking
    agents, per seed (18 Oct: the fade reported against the intact agent, beside the blind write)."""
    d = _act2(r, "b_path")
    v = d[(d.metric == "forward") & (d.arm == arm) & d.need.isin(["thirsty", "hungry"])].value
    if len(v) != 10:
        raise ValueError(f"b_path {arm}: {len(v)} rows, expected 2 needs x 5 seeds")
    return v


def _home_first(r, need, k, arm):
    """Fig. 3c (c_home_first_drink.csv, 19 Oct): the first drink within k follow steps taken at the main water, one arm
    per seed."""
    d = _act2(r, "c_home_first_drink")
    v = d[(d.need == need) & (d.step == k) & (d.arm == arm) & (d.metric == "drank_at_home")]
    if len(v) != 5:
        raise ValueError(f"c_home_first_drink {need} {k} {arm}: {len(v)} seeds")
    return v


def _all_below(v):
    """Magnitudes in points of changes that must all be below zero; stops otherwise."""
    if (v >= 0).any():
        raise ValueError(f"not every change is below zero: {sorted(v.round(4))}")
    return rng(v, 100, True)


def _home_removed(r, table, metric, need, step=None):
    """Supplementary Fig. S5a, b (27 Nov): fully removed minus intact (fade_100 - fade_000) per seed, one need; c_home
    (drank, drinking from any water in the 16 follow steps) or c_home_arrival (reached by follow step `step`)."""
    d = _act2(r, table)
    d = d[(d.need == need) & (d.metric == metric) & d.arm.isin(["fade_000", "fade_100"])]
    if step is not None:
        d = d[d.step == step]
    p = d.pivot_table(index="seed", columns="arm", values="value")
    if len(p) != 5 or p.isna().any().any():
        raise ValueError(f"{table} {need} {metric}: {len(p)} seeds")
    return p.fade_100 - p.fade_000


# --- Supplement: the main-water fade at the turn home (II.2.h; figdata_prereturn_fade.py, 16 Nov) -------------------
# --- Act 3 (figdata act3) -------------------------------------------------------------------------------------------
def _obs(r, patch, need, metric, arm):
    d = _csv(r, "figdata/act3/b_obs.csv")
    v = d[(d.patch == patch) & (d.need == need) & (d.metric == metric) & (d.contrast == f"{arm} - noop")].value
    if len(v) != 5:
        raise ValueError(f"b_obs {patch} {metric} {arm}: {len(v)} seeds")
    return v


def _arrival(r, measure, arm, step, lead=12):
    """Fig. 4b (a_arrival.csv): the share of events that have reached the main water or drunk by follow step k, per seed."""
    d = _csv(r, "figdata/act3/a_arrival.csv")
    v = d[(d.lead == lead) & (d.arm == arm) & (d.step == step)][measure]
    if len(v) != 5:
        raise ValueError(f"a_arrival {lead} {arm} {step} {measure}: {len(v)} seeds")
    return v


def _retention_real_between(r):
    """Seed x body x memory cells where retention with the agent's own level fed in lies between the low and the high
    level (18 Oct; moved from the Fig. 4 caption to the supplement)."""
    d = _csv(r, "figdata/act3/e_retention.csv")
    c = d[d.target.isin(["home_water", "nearest_foliage", "past_offset_8", "position"])]
    lo, hi = c[["gain_low", "gain_high"]].min(axis=1), c[["gain_low", "gain_high"]].max(axis=1)
    return [int(((c.gain_real >= lo) & (c.gain_real <= hi)).sum()), len(c)]


def _retention_cells(r):
    d = _csv(r, "figdata/act3/e_retention.csv")
    c = d[d.target.isin(["home_water", "nearest_foliage", "past_offset_8", "position"])]
    return [int((c.gain_low > c.gain_high).sum()), len(c)]


@functools.lru_cache(maxsize=None)
def _table_seed_values(r):
    """Every seed value of the probe tables at 2,000 (probe_tables.seed_values: the control at 256 from its own
    collection), withheld ones as gain NaN; the shuffled control's error over the constant predictor as "ratio"."""
    g = _module("probe_tables").seed_values(r)
    g = g[~g.flag.astype(str).str.startswith("missing")]
    return g.assign(ratio=g.err_shuffled_x / g.err_constant)


def _tables_hold_fig1(r):
    """Fig. 1a-c's probe values (figdata_act1: b_age, c_bound, c_view; seed means) found in the probe tables at 2,000
    (probe_cells_2000.csv, written by probe_tables.py) - each must be there and equal, else the claim fails."""
    spec = importlib.util.spec_from_file_location("figdata_act1", os.path.join(HERE, "..", "figures", "figdata_act1.py"))
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    out = f.outputs(r)
    fig = pd.concat([out["b_age"][1](None).assign(baseline="frame", part="position"),
                     out["c_bound"][1](None).assign(part="memory"),
                     out["c_view"][1](None).assign(baseline="frame", part="memory")])
    fig = fig.groupby(["part", "baseline", "map", "target", "age"], observed=True).gain.mean().dropna().reset_index()
    t = _csv(r, "probe_cells_2000.csv")
    t = t[t.seeds > 0].assign(map=lambda x: x["map"].map({"structds_tiles0064": "B",
                                                            "structds_tiles0064_nomem": "memoryless"}))
    j = fig.merge(t.dropna(subset=["map"]), on=["part", "baseline", "map", "target", "age"], how="left")
    if j["mean"].isna().any():
        raise ValueError(f"Fig. 1 values missing from the tables: {len(j[j['mean'].isna()])}")
    if (j.gain - j["mean"]).abs().max() > 1e-9:
        raise ValueError(f"Fig. 1 and the tables differ by up to {(j.gain - j['mean']).abs().max()}")
    return [len(j)]


def _table_means(r, run_map, baseline, target, ages):
    """Seed means of the probe tables at 2,000 (probe_cells_2000.csv) for one map, baseline and target at the given
    ages, in age order; every age must be there with a reported value."""
    t = _csv(r, "probe_cells_2000.csv")
    t = t[(t["map"] == run_map) & (t.baseline == baseline) & (t.target == target) & t.age.isin(ages) & (t.seeds > 0)]
    if sorted(t.age) != sorted(ages):
        raise ValueError(f"{run_map} {target} beyond {baseline}: ages {sorted(t.age)}, expected {sorted(ages)}")
    return list(t.sort_values("age")["mean"])


def _main_fig_withheld(r):
    """Seed values of Fig. 1's probe panels (figdata_act1: b_age, c_bound, c_view) withheld, of all."""
    spec = importlib.util.spec_from_file_location("figdata_act1", os.path.join(HERE, "..", "figures", "figdata_act1.py"))
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    out = f.outputs(r)
    d = pd.concat([out[k][1](None) for k in ("b_age", "c_bound", "c_view")])
    if d.empty:
        raise ValueError("Fig. 1: no probe values")
    return [int(d.gain.isna().sum()), len(d)]


def _table_withheld(r):
    g = _table_seed_values(r)
    w = g[g.gain.isna()]
    if not w.flag.str.contains("test records").all():
        raise ValueError(f"probe tables: a value withheld for another reason: {sorted(set(w.flag))[:3]}")
    return [len(w), len(g)]


def _positive_control_max(r):
    """Largest error of the coordinate ridge on path-plus-spawn for position, ages 8-32, in the probe tables' rounds."""
    pt = _module("probe_tables")
    files = []
    for section, place, item, folder in pt.ROUNDS:
        files += glob.glob(os.path.join(r, section, place, item, "raw", folder, "position", "age_*", "*", "results.csv"))
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[(d.input == "path32_spawn") & (d.target == "position") & (d.model == "ridge_coord")
          & (d.metric == "distance_error_tiles") & d.fixed_age.isin([8, 16, 32])]
    if d.run.nunique() < 20 or set(d.fixed_age) != {8, 16, 32}:
        raise ValueError(f"positive control: {d.run.nunique()} runs, ages {sorted(set(d.fixed_age))}")
    return [float(d.value.max())]


RETENTION_MEMORIES = ("home_water", "nearest_foliage", "past_offset_8", "position")
RETENTION_MEASURES = ("high_minus_low", "natural_high_minus_low", "donor_high_minus_low")


def _retention_measures_agree(r):
    """Seed x body x memory cells (horizon 8, the cells of Fig. 4e) where the perturbation, replacing the value by the
    population mean and replacing it by another agent's value give high minus low of the same sign (25 Nov; from the
    Fig. S6 source data since 26 Nov)."""
    d = _csv(r, "figdata/act3/e_retention.csv")
    c = d[d.target.isin(RETENTION_MEMORIES)]
    if c.duplicated(["seed", "body", "target"]).any():
        raise ValueError("retention: a seed, body and memory twice")
    signs = np.sign(c[list(RETENTION_MEASURES)].to_numpy(float))
    agree = (signs == signs[:, :1]).all(axis=1) & (signs[:, 0] != 0)
    return [int(agree.sum()), len(c)]


# The cells the supplement names as reversed (17 Nov): thirst on the main-water memory, seeds 2 and 4.
RETENTION_REVERSED = {("water", "home_water", 2), ("water", "home_water", 4)}


def _retention_reversed(r):
    """How much less the needy body keeps in the cells where it keeps less; stops if they are not the named cells."""
    d = _csv(r, "figdata/act3/e_retention.csv")
    c = d[d.target.isin(["home_water", "nearest_foliage", "past_offset_8", "position"])]
    rev = c[c.gain_low <= c.gain_high]
    cells = {(b, t, int(s)) for b, t, s in zip(rev.body, rev.target, rev.seed)}
    if cells != RETENTION_REVERSED:
        raise ValueError(f"reversed retention cells are {sorted(cells)}, the text names {sorted(RETENTION_REVERSED)}")
    return rng(rev.gain_high - rev.gain_low)


def _retention_training_2000(r, target):
    d = _csv(r, "figdata/act3/f_retention_training.csv")
    g = d[(d.ckp == 2000) & (d.body == "water") & (d.target == target)]
    return (g.gain_low - g.gain_high).groupby(g["map"]).mean()


def _move(r, measure, step):
    d = _csv(r, "figdata/act3/b_move.csv")
    return d[(d.patch == "obs_fed_shown10") & (d.arm == "food") & (d.measure == measure) & (d.step == step)].minus_noop


# --- supplement ------------------------------------------------------------------------------------------------------
def _sweep5000_runs(r, target, age):
    """Seed 1 at 5,000 beyond the last 32 views on the maps probed at both updates (probe_tables.compare_values)."""
    d = _module("probe_tables").compare_values(r)
    return d[(d["update"] == 5000) & (d.target == target) & (d.age == age)]


def _sweep5000(r, target, age):
    return _sweep5000_runs(r, target, age).gain.dropna()


# --- Act 1 (figdata act1; a5_survival; the behaviour curve of m1_training) ---------------------------------------
def _act1(r, name):
    return _csv(r, f"figdata/act1/{name}.csv")


def _means(d, **where):
    """Mean over seeds per (target, age) of the rows matching where (column == value, or in a tuple)."""
    for k, v in where.items():
        d = d[d[k].isin(v)] if isinstance(v, tuple) else d[d[k] == v]
    if d.empty:
        raise ValueError(f"no rows for {where}")
    return d.groupby(["target", "age"]).gain.mean()


def _cell(r, frame, target, age, map_="B", **where):
    """[mean, min, max] over seeds of one target and age (the text's "0.38 [0.37, 0.41]")."""
    d = _act1(r, frame)
    d = d[(d["map"] == map_) & (d.target == target) & (d.age == age)]
    for k, v in where.items():
        d = d[d[k] == v]
    if len(d) != 5:
        raise ValueError(f"{frame} {target} {age}: {len(d)} seeds")
    return [float(d.gain.mean()), float(d.gain.min()), float(d.gain.max())]


def _view(r, map_="B"):
    """Gains beyond the current view: the position family (b_age) and the memory targets (c_view)."""
    return pd.concat([_act1(r, "b_age"), _act1(r, "c_view")])[lambda d: d["map"] == map_]


def _floor_drawn(r):
    """Memoryless control as Fig. 2a-c draw it, seed means per target and age: position, spawn offset, main water and
    nearest foliage beyond the view (a, b), 8 and 32 steps back beyond the views of those steps (c) (17 Oct)."""
    v = _view(r, "memoryless")
    v = v[v.target.isin(["position", "spawn_offset", "home_water", "nearest_foliage"])]
    c = _act1(r, "c_bound")
    c = c[(c["map"] == "memoryless") & (((c.target == "past_offset_8") & (c.baseline == "buffer8"))
                                         | ((c.target == "past_offset_32") & (c.baseline == "buffer32")))]
    if v.target.nunique() != 4 or c.target.nunique() != 2:
        raise ValueError(f"memoryless rows: {sorted(v.target.unique())}, {sorted(c.target.unique())}")
    return pd.concat([v, c]).groupby(["target", "age"]).gain.mean()


def _returns(r, map_, metric, scale=100):
    d = _act1(r, "d_returns")
    v = d[(d["map"] == map_) & (d.metric == metric)].value
    if len(v) != 5:
        raise ValueError(f"d_returns {map_} {metric}: {len(v)} seeds")
    return rng(v, scale)


def _trips_beyond(r, lead):
    """Share of returned trips on structured 64 at 2,000 (Fig. 2 trip tables, five seeds) whose step lead before the
    turn lies after the trip's start - the trips --eligibility trip_turn can draw (intervene.trip_turn_choice), % per seed."""
    import glob
    files = sorted(glob.glob(os.path.join(r, "main", "act1", "m1_returns", "raw", "behaviour_maps2000_6dae119",
                                          "mt2_s64_structds_tiles0064_s*_002000_excursions_trips.csv")))
    if len(files) != 5:
        raise ValueError(f"expected five structured-64 trip tables, got {len(files)}")
    out = []
    for f in files:
        t = pd.read_csv(f, usecols=["start", "apex", "outcome"])
        t = t[t.outcome == "returned"]
        out.append(100.0 * float((t.apex - lead > t.start).mean()))
    return rng(out)


def _survival(r, name):
    return _csv(r, f"appendix/A5_returns/a5_survival/raw/survival_3ed9a90/{name}.csv")


@functools.lru_cache(maxsize=None)
def _behaviour(r):
    import glob
    bc = _module("behaviour_curve")
    files = sorted(glob.glob(os.path.join(r, "main", "act1", "m1_training", "raw", "behaviour_curve_222d629",
                                          "*_excursions.csv")))
    if not files:
        raise FileNotFoundError("m1_training behaviour curve missing")
    return bc.load(files)


def _behaviour_at(r, metric, ckps):
    d = _behaviour(r)
    return d[(d.metric == metric) & d.ckp.isin(ckps)]


def _within(r, map_, target, ckp=None, peak=False):
    """Within-bin gain over training (e_gain): per seed at one checkpoint, or each seed's peak up to 2,000."""
    d = _act1(r, "e_gain")
    d = d[(d["map"] == map_) & (d.target == target) & (d.ckp > 0) & (d.ckp <= 2000)]
    if peak:
        return d.groupby("seed").gain.max()
    return d[d.ckp == ckp].gain


def _train_loss(r, maps=("B", "s45", "u64", "u45")):
    """Share of each seed's peak of the 8-step offset (age 16, within bin) lost by 2,000, on the four maps (17 Oct)."""
    out = []
    for m in maps:
        peak, d = _within(r, m, "past_offset_8", peak=True), _act1(r, "e_gain")
        end = d[(d["map"] == m) & (d.target == "past_offset_8") & (d.ckp == 2000)].set_index("seed").gain
        if sorted(end.index) != sorted(peak.index):
            raise ValueError(f"e_gain {m}: seeds at 2,000 {sorted(end.index)} against peaks {sorted(peak.index)}")
        out.extend((1 - end / peak.loc[end.index]).tolist())
    return out


def _train_peak_ckp(r, maps=("B", "s45", "u64", "u45")):
    """The checkpoint of each seed's peak of the 8-step offset (age 16, within bin), on the four maps (17 Oct)."""
    d = _act1(r, "e_gain")
    d = d[d["map"].isin(maps) & (d.target == "past_offset_8") & (d.ckp > 0) & (d.ckp <= 2000)]
    return d.loc[d.groupby(["map", "seed"]).gain.idxmax(), "ckp"]


def _env(r, maps, age):
    d = _act1(r, "f_env")
    return d[(d.measure == "8 steps back") & d["map"].isin(maps) & (d.age == age)].gain


# --- Act 2, the path trace and the position edit (figdata act2) -----------------------------------------------------
def _act2(r, name):
    return _csv(r, f"figdata/act2/{name}.csv")


def _needs_mean(d):
    """Per seed (and map, checkpoint, arm), the mean over thirsty and hungry agents, as Fig. 3d and 3f draw it."""
    d = d[d.need.isin(["thirsty", "hungry"])]
    keys = [k for k in ("map", "ckp", "arm") if k in d.columns] + ["seed"]
    g = d.groupby(keys)
    if (g.need.nunique() != 2).any():
        raise ValueError("a seed lacks thirsty or hungry agents")
    return g.value.mean().reset_index()


def _rotation_dev(r):
    """Mean absolute deviation of the binned course turn from the planted rotation, per map, seed and need (Fig. 3a, e)."""
    b = _act2(r, "b_rotation")
    dev = np.abs((b.turn_deg - b.planted_deg + 180) % 360 - 180)
    return b.assign(dev=dev).groupby(["map", "seed", "need"]).dev.mean().reset_index()


def _edit(r, hold, step, column, arm="treated"):
    d = _act2(r, "d_edit")
    v = d[(d.hold == hold) & (d.step == step) & (d.arm == arm)][column]
    if len(v) != 5:
        raise ValueError(f"d_edit {hold} {step} {arm}: {len(v)} seeds")
    return v


# --- the text-only results (textdata.py) ---------------------------------------------------------------------------
def _text(r, name):
    return _csv(r, f"textdata/{name}.csv")


# --- supplement, probe trust: ridge against perceptron on B (a1_mlp_B with the m1_memory_B round for the constant) ---
@functools.lru_cache(maxsize=None)
def _probe(r, part, baseline, model):
    """Probe gains and errors on the five B seeds at 2,000 (probe_summary.gains), primary or perceptron."""
    ps = _module("probe_summary")
    roots = [os.path.join(r, "main", "act1", "m1_memory_B", "raw", "probe_round2000_fa99519")]
    if model == "mlp":
        roots.append(os.path.join(r, "appendix", "A1_probe_trust", "a1_mlp_B", "raw",
                                  "mlp_coord_B2000_fac4d8b" if part == "position" else "mlp_B2000_ac615b7"))
    g = ps.gains(ps.load(roots, part), part, baseline, model=model)
    return g[g.run.str.contains("structds_tiles0064") & ~g.run.str.contains("nomem")]


def _probe_cell(r, part, target, age, baseline, model, column):
    g = _probe(r, part, baseline, model)
    v = g[(g.target == target) & (g.age == age)][column]
    if len(v) != 5 or v.isna().any():
        raise ValueError(f"probe {model} {target} {age} {baseline}: {len(v)} seeds or withheld")
    return [float(v.mean())]


# the rows of Table supp_mlp (target, age, part, baseline X) and the extra ages the text quotes
MLP_ROWS = [("position", 8, "position", "frame"), ("position", 32, "position", "frame"),
            ("spawn_offset", 8, "position", "frame"), ("spawn_offset", 32, "position", "frame"),
            ("past_offset_8", 16, "memory", "buffer8"), ("past_offset_16", 32, "memory", "buffer8"),
            ("nearest_water", 16, "memory", "buffer8"), ("nearest_foliage", 32, "memory", "buffer8")]
MLP_COLUMNS = {"cx": "err_c_x", "shuffled": "err_shuffled_x", "gain": "gain"}


# --- supplement, the bound, resources and spawn ----------------------------------------------------------------------
# --- supplement, returns: the return state and turn anticipation (a5_returns, five B seeds at 2,000) ---------------
# --- supplement, training length (B seed 1 unless stated; m1_training refits, a6_training probes) ------------------
def _width_pilot(r, part, sub):
    ps = _module("probe_summary")
    root = os.path.join(r, "appendix", "A8_width", "a8_width_horizon", "raw", "probe_round_fcf0120")
    roots = [os.path.join(root, s_) for s_ in sub]
    g = ps.gains(ps.load(roots, part), part, "frame" if part == "position" else "buffer8")
    return g.set_index(["target", "age"]).gain


def _width_matched_spawn64(r, run):
    ps = _module("probe_summary")
    root = os.path.join(r, "appendix", "A8_width", "a8_width_horizon", "raw", "width_matched_f4eb6c0", "pilots")
    g = ps.gains(ps.load([root], "position"), "position", "frame")
    v = g[(g.run == run) & (g.target == "spawn_offset") & (g.age == 64)].gain
    if len(v) != 1:
        raise ValueError(f"width_matched {run}: {len(v)} cells")
    return v.iloc[0]


def _width_equal(r):
    """The width pairs whose two networks have equally many test records (position family at age 32): the 64-unit
    partners of the regrowth maps were collected from half-size pools, which handicaps the perceptron. A pair between
    the two cases is refused rather than sorted."""
    d = _text(r, "width_mlp")
    n = d[(d.target == "spawn_offset") & (d.age == 32)].set_index("k")
    ratio = n.n_64 / n.n_256
    if ((ratio > 0.6) & (ratio < 0.95)).any():
        raise ValueError(f"width pairs neither equal nor half pools: {ratio.round(2).to_dict()}")
    keep = set(ratio[ratio >= 0.95].index)
    return d[d.k.isin(keep)]


@functools.lru_cache(maxsize=None)
def _width_projection(r):
    """Size check of the width pairs (R.10): each twin's full 256-unit state and its 64-dimensional PCA projection, each
    against its own shuffled version (coordinate ridge, spawn offset at age 32 beyond the view), on the equal-pool
    pairs (_width_equal)."""
    import glob
    ps, wp = _module("probe_summary"), _module("width_pairs")
    root = os.path.join(r, "appendix", "A8_width", "a8_width_horizon", "raw")
    pairs = set(_width_equal(r).k)
    out = {}
    for label, roots, state in (("full", sorted(glob.glob(os.path.join(root, "probe_round_fcf0120", "w_*"))), "c"),
                                ("pca", [os.path.join(root, "width_matched_03be995")], "c_pca64")):
        d = ps.load(roots, "position")
        g = ps.gains(d[d.run.str.contains("_h256")], "position", "frame", state)
        g = g[(g.target == "spawn_offset") & (g.age == 32)].assign(k=lambda x: x.run.map(wp.key))
        out[label] = g[g.k.isin(pairs)].set_index("k")
    if set(out["full"].index) != pairs or set(out["pca"].index) != pairs:
        raise ValueError(f"width projection: pairs {sorted(pairs)}, full {sorted(out['full'].index)}, "
                         f"pca {sorted(out['pca'].index)}")
    return out


def _bptt_max_difference(r):
    """BPTT 8 against BPTT 16 on the pilot map: the largest absolute gain difference over every code and age."""
    d8 = pd.concat([_width_pilot(r, "memory", ["bptt8"]), _width_pilot(r, "position", ["bptt8_position_92a8ce9", "bptt8"])])
    d16 = pd.concat([_width_pilot(r, "memory", ["bptt16"]), _width_pilot(r, "position", ["bptt16"])])
    return [float((d8 - d16).dropna().abs().max())]


@functools.lru_cache(maxsize=None)
def _edit_check(r, pattern):
    """Position edit of the Act 2 checks (a_act2_checks): the walk-back table, read as position_edit.py prints it
    (fresh rng(0), 2,000 draws), and the goal-point coefficients."""
    import glob
    pe = _module("position_edit")
    paths = sorted(glob.glob(os.path.join(r, "appendix", "act2", "a_act2_checks", "raw", "interventions", pattern)))
    if not paths:
        raise FileNotFoundError(f"a_act2_checks {pattern}")
    d = pe.pooled(paths)
    walk = pe.release(d, np.random.default_rng(0), 2000)
    goals = pe.goal_points(d)[0].set_index("predictor").coefficient
    return walk, goals


def _edit_walk16(r, pattern, columns=("walk",)):
    w, _ = _edit_check(r, pattern)
    row = w[(w.step == 16) & (w.arm == "treated")]
    return [float(row[c].iloc[0]) for c in columns]


@functools.lru_cache(maxsize=None)
def _readout_consistency(r):
    """The read-out consistency logs (readout_consistency.py prints one line per age and target; the collected results
    are those logs): the principal cosines of each comparison, k = 0 the largest, per seed, age and target."""
    import glob
    import re
    pat = re.compile(r"^age (\d+) (\S+)\s+n\s+(\d+)\s+cos\(saved, c-only\) ([\d./]+)\s+cos\(saved, c of c\+\S+\) "
                     r"([\d./]+)\s+cos\(c-only, c of c\+X\) ([\d./]+)")
    files = sorted(glob.glob(os.path.join(r, "appendix", "act2", "a_readout_consistency", "raw",
                                          "readout_consistency_5535879", "*_002000.txt")))
    if len(files) != 5:
        raise FileNotFoundError(f"readout consistency: {len(files)} seeds")
    rows = []
    for f in files:
        for line in open(f):
            m = pat.match(line.strip())
            if m:
                age, target, _, *cmps = m.groups()
                for name, v in zip(("saved_conly", "saved_cX", "conly_cX"), cmps):
                    rows += [{"file": os.path.basename(f), "age": int(age), "target": target, "cmp": name, "k": k,
                              "cos": float(c)} for k, c in enumerate(v.split("/"))]
    d = pd.DataFrame(rows)
    if d.empty or d.groupby("file").size().nunique() != 1:
        raise ValueError("readout consistency logs: no lines, or seeds with different line counts")
    return d


@functools.lru_cache(maxsize=None)
def _ladder_file(r, name):
    """A held body ladder of seed 1 (a_act3_body body_held_858ae4e), summarised as body_causality.py does (rng(0))."""
    import contextlib
    import io
    bc, nec = _module("body_causality"), _module("necessity")
    path = os.path.join(r, "appendix", "act3", "a_act3_body", "raw", "interventions", "body_held_858ae4e", name)
    with contextlib.redirect_stdout(io.StringIO()):
        d = nec.shadow_drift(pd.read_csv(path), None, path)
        return pd.DataFrame(bc.summarise(d, [8], np.random.default_rng(0), path))


def _ladder(r, name, metric, arm="sigma_2p4 - sigma_0", columns=("value",)):
    t = _ladder_file(r, name)
    row = t[(t.metric == metric) & (t.arm == arm)]
    if len(row) != 1:
        raise ValueError(f"{name} {metric} {arm}: {len(row)} rows")
    return [float(row[c].iloc[0]) for c in columns]


def _body_c_seeds(r, metric, arm, step):
    d = _text(r, "body_c")
    v = d[(d.metric == metric) & (d.arm == arm) & (d.step.astype(str) == step)].sort_values("seed").value
    if len(v) != 5:
        raise ValueError(f"body_c {metric} {arm} {step}: {len(v)} seeds")
    return v


def _pretrain_closer8(r, ckps):
    """Thirst 12 steps before the turn, closer to the main water at 8 steps (patched minus unpatched, tiles), per seed
    at the given checkpoints of 200, 400, 1,000 and 2,000. The text says every seed is closer from 400 on and two of
    five are not at 200; a cell against that refuses."""
    d = _csv(r, "figdata/act3/d_training.csv").query("measure == 'closer_8' and arm == 'treated'")
    if len(d) != 20 or set(d.ckp) != {200, 400, 1000, 2000} or (d.groupby("ckp").seed.nunique() != 5).any():
        raise ValueError(f"d_training closer_8: {len(d)} cells")
    if (d[d.ckp >= 400].minus_noop <= 0).any():
        raise ValueError("d_training closer_8: a seed is not closer at 400 or later")
    if (d[d.ckp == 200].minus_noop <= 0).sum() != 2:
        raise ValueError("d_training closer_8: not two of five seeds not closer at 200")
    return d[d.ckp.isin(ckps)].minus_noop


def _gate_percentiles(r, body):
    """The body value's 10th and 90th percentile over each seed's recorded states, as the text gives them."""
    g = _gates(r, body)
    return sorted({float(v) for v in pd.concat([g.low, g.high])})


@functools.lru_cache(maxsize=None)
def _obs5000(r, name):
    """Seed 1 at 5,000, the observation patch (a_act3_checks confirm_fcf0120): drinking within the 16 followed steps,
    unpatched and patched, in %. These files predate the per-step logging, so the whole followed window is read."""
    op, pr = _module("obs_patch"), _module("prereturn")
    path = os.path.join(r, "appendix", "act3", "a_act3_checks", "raw", "interventions", "confirm_fcf0120",
                        f"mt2_s64_structds_tiles0064_s1_{name}.csv")
    d = pr.agreed(pd.read_csv(path), path)
    if (d.ckp != 5000).any():
        raise ValueError(f"{path}: not update 5,000")
    t = pd.DataFrame(op.summarise(d, [16], np.random.default_rng(0)))
    t = t[t.metric == "drank"].set_index("contrast").value
    return [100 * float(t["noop mean"]), 100 * float(t["treated mean"])]


def _obs_training(r, column):
    """The observation patch over training (Supplementary Fig. S7b; e_obs_training): thirsty agents shown satiety,
    drinking within the 8 patched steps, means over seeds 1-3 per map and checkpoint, in %: the change relative to the
    unpatched drinking (column "relative") or the control's change in points (column "control")."""
    d = _csv(r, "figdata/act3/e_obs_training.csv")
    x = d[(d.metric == "drank_8") & (d.patch == "obs_thirsty_shown95")]
    p = x.pivot_table(index=["map", "ckp", "seed"], columns="contrast", values="value")
    if (p.groupby(["map", "ckp"]).size() != 3).any():
        raise ValueError("e_obs_training: expected seeds 1-3 per map and checkpoint")
    m = p.groupby(["map", "ckp"]).mean()
    if column == "relative":
        return (100 * m["treated - noop"] / m["noop mean"]).unstack()
    return (100 * m["food - noop"]).unstack()


XTALK_OFFSET_PAIRS = [("home_water", "past_offset_8"), ("home_water", "nearest_foliage"), ("home_water", "spawn_offset"),
                      ("past_offset_8", "nearest_foliage"), ("past_offset_8", "spawn_offset"),
                      ("nearest_foliage", "spawn_offset")]


def _xtalk(r, kind, edited, read, entries):
    """Edit cross-talk (edit_crosstalk.py, a2_edit_crosstalk): the values of the given entries over the five seeds
    (crosstalk entries name the read axis first; cosine entries "1", "2")."""
    t = _csv(r, "appendix/act2/a2_edit_crosstalk/raw/edit_crosstalk_893548e/edit_crosstalk.csv")
    t["entry"] = t.entry.astype(str)
    reads = [read] if isinstance(read, str) else read
    v = t[(t.kind == kind) & (t.edited == edited) & t.read.isin(reads) & t.entry.isin(entries)]
    if len(v) != 5 * len(reads) * len(entries):
        raise ValueError(f"cross-talk {kind} {edited}:{reads} {entries}: {len(v)} rows, expected one per seed")
    return v.value


def _gates(r, body=None, route=None, update=2000):
    g = _text(r, "gates")
    g = g[g["update"] == update]
    if body is not None:
        g = g[g.body == body]
    if route == "each":
        g = g[g.route != "all"]
    elif route is not None:
        g = g[g.route == route]
    if g.empty:
        raise ValueError(f"gates {body} {route} {update}: no rows")
    return g


def _within45(r, inp):
    """Share of predicted directions within 45 degrees, 16 steps back at age 32, 8-12 tiles, straight paths, c (or its
    shuffled control) with the last 8 views, by checkpoint (matched on distance and straightness; B seed 1)."""
    d = _csv(r, "appendix/A6_training/a6_training/raw/trainlen_B_dba2c7b/matched_82e9f7d/path.csv")
    d = d[(d.target == "past_offset_16") & (d.age == 32) & (d.bin == "8-12") & (d.path == "straight")
          & (d.input == inp)]
    return d.set_index("ckp").within45


A1 = "main.tex, Act 1"
A2 = "main.tex, Act 2"
A3 = "main.tex, Act 3"
S = "supplements.tex"
M = "main.tex, Methods"
CLAIMS = {
    # Act 1, what the agents do (d_returns: B against the memoryless control at 2,000; a5_survival)
    "a1.returns.B": (A1, "trips returned to the main water, trained, %", lambda r: _returns(r, "B", "share_returned")),
    "a1.returns.nomem": (A1, "the same, memoryless", lambda r: _returns(r, "memoryless", "share_returned")),
    "a1.efficiency.B": (A1, "efficiency of the way back, trained", lambda r: _returns(r, "B", "efficiency", 1)),
    "a1.efficiency.nomem": (A1, "memoryless", lambda r: _returns(r, "memoryless", "efficiency", 1)),
    "a1.life.B": (A1, "median life at 2,000, trained, five seeds", lambda r: rng(_survival(r, "B2000")["median"])),
    "a1.life.nomem": (A1, "memoryless", lambda r: rng(_survival(r, "memoryless2000")["median"])),
    # Act 1, measuring memory: the memoryless floor
    "a1.floor.drawn": (A1, "memoryless, as Fig. 2a-c draw it: seed means over targets and ages", lambda r: rng(_floor_drawn(r))),
    "a1.floor.buffer32": (A1, "memoryless, beyond the last 32 views: seed means", lambda r: rng(
        _means(_act1(r, "c_bound"), map="memoryless", baseline="buffer32"))),
    "a1.floor.max_seed": (A1, "memoryless: the largest single seed over every target, age and baseline", lambda r: [
        float(pd.concat([_view(r, "memoryless").gain, _act1(r, "c_bound").query("map == 'memoryless'").gain]).max())]),
    # Act 1, what the state carries (structured 64 at 2,000)
    "a1.spawnoff.8.range": (A1, "spawn offset at 8, range over seeds", lambda r: _cell(r, "b_age", "spawn_offset", 8)[1:]),
    "a1.spawnoff.64.range": (A1, "spawn offset at 64, range over seeds", lambda r: _cell(r, "b_age", "spawn_offset", 64)[1:]),
    "a1.resources.view": (A1, "main water and nearest foliage beyond the view, 16-256 (both targets' means)",
                          lambda r: rng(_means(_act1(r, "c_view"), map="B", target=("home_water", "nearest_foliage")))),
    "a1.foliage.buffer32": (A1, "nearest foliage beyond 32 views", lambda r: rng(_means(_act1(r, "c_bound"), map="B", target="nearest_foliage", baseline="buffer32"))),
    # Act 1, training (seeds 1-3; e_gain within one bin; a5_survival onset; the behaviour curve)
    "a1.train.loss": (A1, "8 steps back at 16, share of each seed's peak lost by 2,000, four maps, %",
                      lambda r: rng(_train_loss(r), 100)),
    "a1.train.peak.ckp": (A1, "8 steps back at 16, update of each seed's peak, four maps",
                          lambda r: rng(_train_peak_ckp(r))),
    "a1.train.life.400": (A1, "median life on structured 64 at update 400 (mean over seeds 1-3)", lambda r: [
        float(_act1(r, "e_survival").query("map == 'B' and ckp == 400")["median"].mean())]),
    "a1.train.life.1000": (A1, "the same at 1,000", lambda r: [
        float(_act1(r, "e_survival").query("map == 'B' and ckp == 1000")["median"].mean())]),
    "a1.train.death": (A1, "trips ending in death at update 0 and 150, %, mean over seeds", lambda r: [
        float(_behaviour_at(r, "share_ended", [c]).value.mean() * 100) for c in (0, 150)]),
    "a1.train.roam": (A1, "trips returning to one water while agents roam, updates 150-400, per seed, %",
                      lambda r: rng(_behaviour_at(r, "share_returned", [150, 200, 250, 300, 400]).value, 100)),
    "a1.train.routine": (A1, "trips returning at updates 750-1,000, per seed, %", lambda r: rng(
        _behaviour_at(r, "share_returned", [750, 1000]).value, 100)),
    # Act 1, between worlds (f_env, the 8-step offset in the 2-5-tile bin)
    "a1.env.struct.64": (A1, "structured 64 and 45 at 64", lambda r: rng(_env(r, ["B", "s45"], 64))),
    "a1.env.unstr.64": (A1, "unstructured 64 and 45 at 64", lambda r: rng(_env(r, ["u45", "u64"], 64))),
    # Act 1, from textdata
    "a1.width.256": (A1, "spawn offset at 32, perceptron, 256-unit twins", lambda r: rng(
        _width_equal(r).query("target == 'spawn_offset' and age == 32").gain_256)),
    "a1.width.64": (A1, "the same, 64-unit partners", lambda r: rng(
        _width_equal(r).query("target == 'spawn_offset' and age == 32").gain_64)),
    "a1.width.p32.256": (A1, "32-step offset at 32 beyond the last 8 views, perceptron, 256-unit twins", lambda r: rng(
        _width_equal(r).query("target == 'past_offset_32' and age == 32").gain_256)),
    "a1.width.p32.64": (A1, "the same, 64-unit partners", lambda r: rng(
        _width_equal(r).query("target == 'past_offset_32' and age == 32").gain_64)),
    # Act 2, from textdata
    # Act 3, from textdata and the figure data
    # Act 2, the path trace keeps the agent going (structured 64 at 2,000; over training; across maps)
    "a2.rot.B": (A2, "course off the rotated trace, thirsty and hungry, structured 64, per seed", lambda r: rng(
        _rotation_dev(r).query("map == 'B' and need in ['thirsty', 'hungry']").dev)),
    "a2.path.intact": (A2, "forward progress per move, path intact, thirsty and hungry, per seed",
                       lambda r: rng(_path_arm(r, "fade_000"))),
    "a2.path.removed": (A2, "forward progress per move at alpha = 1, thirsty and hungry, per seed",
                        lambda r: rng(_path_arm(r, "fade_100"))),
    "a2.maps.forward.unstr": (A2, "forward progress, trace intact, unstructured maps, needs averaged per seed",
                              lambda r: rng(_needs_mean(_act2(r, "f_maps").query(
                                  "metric == 'forward' and arm == 'fade_000' and map in ['u64', 'u45']")).value)),
    "a2.maps.forward.B": (A2, "the same on structured 64", lambda r: rng(_needs_mean(_act2(r, "f_maps").query(
        "metric == 'forward' and arm == 'fade_000' and map == 'B'")).value)),
    "a2.maps.rot.fed.structured": (A2, "fed agents on the structured maps", lambda r: rng(
        _rotation_dev(r).query("need == 'fed' and map in ['B', 's45']").dev)),
    "a2.maps.rot.fed.unstructured": (A2, "fed agents on the unstructured maps", lambda r: rng(
        _rotation_dev(r).query("need == 'fed' and map in ['u64', 'u45']").dev)),
    # Act 2, the position edit (d_edit: walk-back toward the true position, decoded shift still installed)
    "a2.edit.released16": (A2, "walk-back after one write, 16 steps", lambda r: rng(_edit(r, "released", 16, "walk"))),
    "a2.edit.held16": (A2, "walk-back held, 16 steps", lambda r: rng(_edit(r, "held", 16, "walk"))),
    # Act 2, the remembered main water is used for drinking
    "a2.home.drank16.removed": (A2, "Fig. S5a: drinking from any water within 16 steps, fully removed minus intact, "
                                "every need and seed, points (magnitudes; all below zero)",
                                lambda r: _all_below(pd.concat([_home_removed(r, "c_home", "drank", n) for n in NEEDS3]))),
    "a2.home.first16.slope": (A2, "first drink at the main water within 16 steps, slope per unit alpha, thirsty, hungry "
                              "and fed, points (magnitudes)", lambda r: rng(pd.concat(
        [_home_first(r, n, 16, "slope on alpha").value for n in NEEDS3]), 100, True)),
    # Act 3, perceived need steers consumption (Fig. 4b, within the 8 patched steps; and over 16)
    "a3.obs.satiety.drank8": (A3, "satiety to thirsty, drinking within 8, points (magnitudes)",
                              lambda r: rng(_obs(r, "obs_thirsty_shown95", "thirsty", "drank_8", "treated"), 100, True)),
    "a3.obs.thirst.drank8": (A3, "thirst to fed, drinking within 8", lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "drank_8", "treated"), 100)),
    # Act 3, pre-return
    "a3.arrive.reached16.treated": (A3, "thirst 12 before, at the main water by 4 steps after the turn, patched, %",
                                    lambda r: rng(_arrival(r, "reached", "treated", 16), 100)),
    "a3.arrive.reached16.noop": (A3, "the same, unpatched", lambda r: rng(_arrival(r, "reached", "noop", 16), 100)),
    # Supplementary Fig. S6e (27 Nov): the first drink taken at another water than the trip's main water, 12 steps after
    # the turn (follow step 24), drank minus drank_at_home
    "a3.arrive.elsewhere24.treated": (A3, "thirst 12 before, first drink at another water by 12 steps after the turn, "
                                      "patched, %", lambda r: rng(_arrival(r, "drank", "treated", 24)
                                                                  - _arrival(r, "drank_at_home", "treated", 24), 100)),
    "a3.arrive.elsewhere24.noop": (A3, "the same, unpatched, the largest seed, %",
                                   lambda r: [100 * float((_arrival(r, "drank", "noop", 24)
                                                           - _arrival(r, "drank_at_home", "noop", 24)).max())]),
    "a3.hunger.outward16": (A3, "hunger shown to fed agents, outward at 16 steps", lambda r: rng(_move(r, "outward", 16))),
    "a3.retention.cells": (A3, "seed x body x memory cells where the needy body keeps more", _retention_cells),
    "a3.retention.reversed": (A3, "the two cells where the needy body keeps less (thirst, main water, seeds 2 and 4): "
                              "high minus low", _retention_reversed),
    "a3.retention.measures_agree": (A3, "cells where the three retention measures give high minus low of the same "
                                    "sign, horizon 8", _retention_measures_agree),
    "a3.retention.real_between": (A3, "cells where retention at the agent's own level lies between low and high",
                                  _retention_real_between),
    "a3.retention.path2000": (A3, "8-step path over training: needy minus sated at 2,000, map means",
                              lambda r: rng(_retention_training_2000(r, "past_offset_8"))),
    # Methods, State Edits: the 10-SD write limit on the fades of the Act 2 figures (edit_limit_shares.csv), per network
    "m.limit.skipped": (M, "events skipped before the edit was drawn, % per network, range",
                        lambda r: rng(_csv(r, "edit_limit_shares.csv").skipped_share, 100)),
    "m.limit.ended": (M, "events whose edit stopped at the limit, % per network, largest",
                      lambda r: [rng(_csv(r, "edit_limit_shares.csv").ended_share, 100)[1]]),
    "m.shadow.flagged": (M, "alpha = 0 events drifting more than 1e-3 from the shadow, % per network, largest",
                         lambda r: [rng(_csv(r, "edit_limit_shares.csv").shadow_share, 100)[1]]),
    # Methods, Perceived Body: the replayed pre-return run repeated the unpatched one up to the patch (Fig. 4b, c runs;
    # replay_agreement.csv), % of events per run, range
    "m.trips.beyond12": (M, "returned trips on structured 64 whose step 12 before the turn lies on the trip, % per seed",
                         lambda r: _trips_beyond(r, 12)),
    "m.replay.agreed": (M, "pre-return events whose replay agreed with the unpatched run up to the patch, % per run",
                        lambda r: rng(_replay_agreement(r).agreed_share, 100)),
    # supplement
    "s.sweep.p32.age64": (S, "seed 1 at 5,000, 32 steps back beyond 32 views at age 64, the four map types",
                          lambda r: rng(_sweep5000(r, "past_offset_32", 64))),
    "s.refit.within45.peak": (S, "directions within 45 degrees at 8-12 tiles, straight paths, state + 8 views: the "
                              "peak up to update 2,000", lambda r: [float(_within45(r, "c+obs_hist8").loc[1:2000].max())]),
    "s.refit.within45.peak_update": (S, "the update of that peak", lambda r: [
        int(_within45(r, "c+obs_hist8").loc[1:2000].idxmax())]),
    "s.refit.within45.2000": (S, "the same share at update 2,000", lambda r: [float(_within45(r, "c+obs_hist8")[2000])]),
    "s.refit.within45.control": (S, "the shuffled control with the last 8 views, at the state's peak update and at 2,000",
                                 lambda r: [float(_within45(r, "c_shuffled+obs_hist8")[c]) for c in (
                                     int(_within45(r, "c+obs_hist8").loc[1:2000].idxmax()), 2000)]),
    "s.original.p8.32": (S, "8 steps back at 32 beyond 8 views, Original Easy and Hard, seed means", lambda r: [
        float(_csv(r, "probe_cells_2000.csv").query(
            f"map == '{m}' and target == 'past_offset_8' and age == 32 and baseline == 'buffer8'")["mean"].iloc[0])
        for m in ("orig_easy_h64", "orig_hard_h64")]),
    "s.width.512": (S, "spawn offset at 64 beyond the view: the 512-unit BPTT-32 pilot and the 64-unit BPTT-16 pilot "
                       "(same map, width-matched round)", lambda r: [float(_width_matched_spawn64(r, run)) for run in (
        "pilot_m96_struct_h512bptt32_s1", "pilot_m96_struct_bptt16_s1")]),
    "s.width.full": (S, "spawn offset at 32 beyond the view, ridge, the twins' full 256-unit state", lambda r: rng(
        _width_projection(r)["full"].gain)),
    "s.width.pca": (S, "the same, the twins' state projected to 64 dimensions (PCA)", lambda r: rng(
        _width_projection(r)["pca"].gain)),
    "s.width.shuffled": (S, "largest difference between the shuffled errors of the full and the projected state, tiles",
                         lambda r: [float((_width_projection(r)["full"].err_shuffled_x
                                           - _width_projection(r)["pca"].err_shuffled_x).abs().max())]),
    "s.width.bptt": (S, "BPTT 8 against 16 on the pilot map: largest gain difference over every code and age",
                     _bptt_max_difference),
    "s.edit5000.released": (S, "seed 1 at 5,000: walk back toward the true position 16 steps after one write, tiles",
                            lambda r: _edit_walk16(r, "confirm_fcf0120/*_s1_position_hold0.csv")),
    "s.edit5000.held": (S, "the same, held for 16 steps", lambda r: _edit_walk16(r, "confirm_fcf0120/*_s1_position_hold16_shard*.csv")),
    "s.path.arms.2000": (S, "forward progress with the path removed (alpha = 1) or rotated, the four maps at 2,000, thirsty and "
                            "hungry averaged per seed", lambda r: rng(_needs_mean(_act2(r, "f_maps").query(
                                "metric == 'forward' and arm in ['fade_100', 'scramble'] and step == 8")).value)),
    "s.edit.hard": (S, "Original Hard, seed 1 at 2,000: walk back 16 steps after one write with its interval", lambda r:
                    _edit_walk16(r, "trained2000_fa99519/mt2_t1_orig_hard*_position_hold0.csv", ("walk", "walk_lo", "walk_hi"))),
    "s.readout.same": (S, "intervention-style c-only read-out against the c-block of the Act 1 probe on the same records: "
                          "largest whitened principal cosine, every seed, age and target", lambda r: rng(
        _readout_consistency(r).query("cmp == 'conly_cX' and k == 0").cos)),
    "s.obstrain.struct200": (S, "satiety shown to thirsty agents: drinking cut relative to unpatched, structured maps at 200, % "
                             "(magnitudes)", lambda r: rng(_obs_training(r, "relative").loc[["B", "s45"], 200], 1, True)),
    "s.obstrain.struct2000": (S, "the same at 2,000", lambda r: rng(_obs_training(r, "relative").loc[["B", "s45"], 2000], 1, True)),
    "s.obstrain.unstr": (S, "the same, unstructured maps, 200-2,000", lambda r: rng(
        _obs_training(r, "relative").loc[["u64", "u45"], [200, 400, 1000, 2000]].to_numpy().ravel(), 1, True)),
    "s.obstrain.control": (S, "the control (thirsty shown food 95), largest change in drinking from update 100, points",
                           lambda r: [float(_obs_training(r, "control").loc[:, [100, 200, 400, 1000, 2000]].abs().to_numpy().max())]),
    "s.pretrain.early": (S, "thirst 12 before the turn (trips), closer to the main water at 8 steps, seeds at 200",
                         lambda r: rng(_pretrain_closer8(r, (200,)))),
    "s.pretrain.mid": (S, "the same at 400, every seed closer", lambda r: rng(_pretrain_closer8(r, (400,)))),
    "s.pretrain.late": (S, "the same at 1,000 and 2,000, every seed closer",
                        lambda r: rng(_pretrain_closer8(r, (1000, 2000)))),
    "s.gates.pct.water": (S, "water's 10th and 90th percentile per seed", lambda r: _gate_percentiles(r, "water")),
    "s.gates.pct.food": (S, "the same, food", lambda r: _gate_percentiles(r, "food")),
    "s.gates.pct.health": (S, "the same, health", lambda r: _gate_percentiles(r, "hp")),
    "s.obs5000.thirst": (S, "seed 1 at 5,000: sated agents shown thirst, drinking within 16 steps, unpatched and patched, %",
                         lambda r: _obs5000(r, "obs_fed_shown10")),
    "s.obs5000.satiety": (S, "the same, thirsty agents shown satiety", lambda r: _obs5000(r, "obs_thirsty_shown95")),
    "s.gates.water": (S, "gate pre-activation change, root-mean-square over units in each unit's sd over the recorded "
                         "states (27 Nov), water raised from its 10th to 90th percentile, every gate and seed",
                      lambda r: rng(_gates(r, "water", "each").per_unit)),
    "s.gates.food": (S, "the same, food", lambda r: rng(_gates(r, "food", "each").per_unit)),
    "s.gates.health": (S, "the same, health", lambda r: rng(_gates(r, "hp", "each").per_unit)),
    "s.gates.move": (S, "share of each gate's effect on h in the move head's directions", lambda r: rng(_gates(r, route="each").in_move)),
    "s.gates.chance": (S, "the same for directions unrelated to the head: mean [band], averaged over seeds", lambda r: [
        float(_gates(r).chance_mean.mean()), float(_gates(r).chance_lo.mean()), float(_gates(r).chance_hi.mean())]),
    "s.gates.all": (S, "all four gates together", lambda r: rng(_gates(r, route="all").in_move)),
    "s.xtalk.home_path.x": (S, "one-tile main-water edit: decoded path moves, x to x, seeds 1-5",
                            lambda r: rng(_xtalk(r, "crosstalk", "home_water", "past_offset_8", ["xx"]))),
    "s.xtalk.home_path.y": (S, "the same, y to y", lambda r: rng(_xtalk(r, "crosstalk", "home_water", "past_offset_8", ["yy"]))),
    "s.xtalk.path_home.x": (S, "one-tile path edit: decoded main water moves, x to x",
                            lambda r: rng(_xtalk(r, "crosstalk", "past_offset_8", "home_water", ["xx"]))),
    "s.xtalk.path_home.y": (S, "the same, y to y", lambda r: rng(_xtalk(r, "crosstalk", "past_offset_8", "home_water", ["yy"]))),
    "s.xtalk.path_spawn": (S, "one-tile path edit: decoded spawn moves, same axis, both axes",
                           lambda r: rng(_xtalk(r, "crosstalk", "past_offset_8", "spawn_offset", ["xx", "yy"]))),
    "s.xtalk.cos.home_path": (S, "largest principal cosine, main-water and path edit directions",
                              lambda r: rng(_xtalk(r, "cosine", "home_water", "past_offset_8", ["1"]))),
    "s.xtalk.cos.offsets": (S, "largest principal cosine, every pair of the four offset read-outs (main water, path, "
                                "nearest foliage, spawn)", lambda r: rng(pd.concat(
                                    [_xtalk(r, "cosine", a, b, ["1"]) for a, b in XTALK_OFFSET_PAIRS]))),
    "s.xtalk.cos.position": (S, "largest principal cosine of the position edit direction with each offset read-out's",
                             lambda r: rng(pd.concat([_xtalk(r, "cosine", a, "position", ["1"])
                                                      for a in ("home_water", "past_offset_8")]
                                                     + [_xtalk(r, "cosine", "position", b, ["1"])
                                                        for b in ("nearest_foliage", "spawn_offset")]))),
    "s.ladder.drank": (S, "thirst written into c of sated agents (2.4 sd, held 16 steps): drinking, seeds 1-5, points",
                       lambda r: rng(_body_c_seeds(r, "drank", "sigma_2p4 - sigma_0", "window"), 100)),
    "s.ladder.ate": (S, "the same, eating", lambda r: rng(_body_c_seeds(r, "ate", "sigma_2p4 - sigma_0", "window"), 100)),
    "s.ladder.blind": (S, "a blind write of the same size, drinking, points", lambda r: rng(
        _body_c_seeds(r, "drank", "blind - sigma_0", "window"), 100)),
    "s.ladder.heading": (S, "the heading toward water at 8 steps, seeds 1-5", lambda r: rng(
        _body_c_seeds(r, "toward_own", "sigma_2p4 - sigma_0", "8"))),
    "s.ladder.h": (S, "thirst written into h, seed 1 at 2,000 and 5,000: largest change in drinking or eating, points",
                   lambda r: [100 * max(abs(_ladder(r, f"mt2_s64_structds_tiles0064_s1_{c}_body_h_thirst.csv", m)[0])
                                        for c in ("002000", "005000") for m in ("drank", "ate"))]),
    "s.ladder5000.heading": (S, "seed 1 at 5,000, thirst in c: heading toward water at 8", lambda r: _ladder(
        r, "mt2_s64_structds_tiles0064_s1_005000_body_c_thirst.csv", "toward_own")[:1]),
    "s.ladder5000.drank": (S, "the same, drinking, points", lambda r: [100 * _ladder(
        r, "mt2_s64_structds_tiles0064_s1_005000_body_c_thirst.csv", "drank")[0]]),
    "s.ladder5000.ate": (S, "the same, eating, points", lambda r: [100 * _ladder(
        r, "mt2_s64_structds_tiles0064_s1_005000_body_c_thirst.csv", "ate")[0]]),
    "s.param.min_records": (S, "a seed's gain needs at least this many test records (probe_summary.MIN_TEST_RECORDS)",
                            lambda r: [_module("probe_summary").MIN_TEST_RECORDS]),
    "s.param.mlp_control": (S, "a perceptron cell is withheld where its shuffled control errs more than this % above "
                               "the constant predictor (probe_summary.MLP_CONTROL_RATIO)",
                            lambda r: [round(100 * (_module("probe_summary").MLP_CONTROL_RATIO - 1), 6)]),
    "s.withheld.tables": (S, "seed values withheld in the probe tables at 2,000, all for too few test records, of all",
                          _table_withheld),
    "s.tables.fig1": (S, "Fig. 1a-c values (map x target x age seed means) in the probe tables, all equal",
                      _tables_hold_fig1),
    "s.bound.far.late": (S, "32 steps back, nearest water and main water beyond the last 32 views, structured 64, ages "
                            "64-256: the largest seed mean", lambda r: [max(
        v for t in ("past_offset_32", "nearest_water", "home_water")
        for v in _table_means(r, "structds_tiles0064", "buffer32", t, [64, 128, 256]))]),
    "s.withheld.main": (S, "seed values of Fig. 1's probe panels withheld, of all", _main_fig_withheld),
    "s.control.max_above": (S, "largest error of a reported shuffled control above the constant predictor, %",
                            lambda r: [100 * (_table_seed_values(r).dropna(subset=["gain"]).ratio.max() - 1)]),
    "s.control.median_below": (S, "median error of the reported shuffled controls below the constant predictor, %",
                               lambda r: [100 * (1 - _table_seed_values(r).dropna(subset=["gain"]).ratio.median())]),
    "s.posctl.max_error": (S, "positive control: largest error of the coordinate ridge on path plus spawn, ages 8-32, "
                              "tiles", _positive_control_max),
    "s.param.broken_control": (S, "a probe cell is withheld where the shuffled control errs more than this times the "
                                  "constant predictor (probe_summary.BROKEN_CONTROL_RATIO)",
                               lambda r: [_module("probe_summary").BROKEN_CONTROL_RATIO]),
    "s.param.ladder_dose": (S, "the largest step of the held body ladder, in standard deviations", lambda r: [
        float(_text(r, "body_c").dose.max())]),
}


# the bound beyond 32 views on B (c_bound), quoted per target and age: s.bound.<target>.<age>
for _t, _a in (("past_offset_8", 16), ("past_offset_8", 64)):
    CLAIMS[f"s.bound.{_t}.{_a}"] = (S, f"B, {_t} beyond 32 views at age {_a}, mean over seeds",
                                    lambda r, a=(_t, _a): _cell(r, "c_bound", a[0], a[1], baseline="buffer32")[:1])

# Table supp_mlp and the perceptron paragraph: one claim per cell, s.mlp.<target>.<age>.<ridge|mlp>.<cx|shuffled|gain>
for _i, (_t, _a, _part, _base) in enumerate(MLP_ROWS):
    for _model, _tag in (("primary", "ridge"), ("mlp", "mlp")):
        for _col, _column in MLP_COLUMNS.items():
            if _i >= 8 and _col != "gain":   # the extra ages: the text quotes only the gain
                continue
            CLAIMS[f"s.mlp.{_t}.{_a}.{_tag}.{_col}"] = (
                S, f"B at 2,000, {_tag} probe, {_t} at age {_a} beyond {_base}: {_column}, mean over seeds",
                lambda r, a=(_part, _t, _a, _base, _model, _column): _probe_cell(r, *a))

# Each claim's node in the results tree (Paper/methods_notes/ledger/progress.json): the longest matching key prefix.
# check_claims.py --tree refuses a claim without a node, or a node the tree does not have.
TREE = {
    "a1.returns": "I.4.c", "a1.efficiency": "I.4.c",
    "a1.life": "I.4.g", "a1.floor": "I.4.c",
    "a1.spawnoff": "I.1.c",
   
   
    "a1.home": "I.2.e", "a1.foliage": "I.2.d",
    "a1.train.loss": "I.5", "a1.train.peak": "I.5",   # four maps, 17 Oct
   
    "a1.train.life": "I.4.g",
    "a1.train.death": "I.5.e", "a1.train.roam": "I.5.e", "a1.train.routine": "I.5.e",
    "a1.env": "I.1.h", "a1.width": "L2.3.a",
   
   
    "a2.path": "II.1.d", "a2.rot": "II.1.e",
    "a2.maps": "II.6", "a2.edit": "II.3.e",
    "a2.home": "II.2.f",
   
    "a3.obs": "III.2.d", "a3.arrive": "III.1.g", "a3.arrival": "III.1.h",
    "a3.hunger.outward16": "III.2.d", "a3.retention": "R.11",
    "s.sweep": "I.2.b", "s.mlp": "R.1", "s.bound": "I.2.a",
   
    "s.refit": "I.5.a", "s.original": "L2.6",
    "s.width": "L2.4", "s.width.512": "L2.3",
    "s.edit5000": "II.3.b", "s.edit.hard": "II.3.c", "s.path.arms": "II.6", "s.readout": "R.13",
    "s.pretrain": "L2.5.b", "s.gates": "III.5.d", "s.xtalk": "II.2.d", "s.obs5000": "III.1.b", "s.obstrain": "III.1.b", "s.ladder": "III.5.c", "s.ladder5000": "III.5.b",
    "s.param.broken_control": "I.1.d", "s.param.mlp_control": "I.1.d", "s.param.min_records": "I.1.d", "s.withheld": "I.1.d",
    "s.control": "I.1.d", "s.tables": "I.1.d", "s.posctl": "I.1.d", "s.param.ladder_dose": "III.5.c",
   
    "m.limit": "R.6",
    "m.shadow": "R.6",
    "m.replay": "III.1.g",
}


def tree_node(key):
    """The node of a claim: the longest TREE prefix of its key (a prefix ends at a dot or the key's end)."""
    best = None
    for prefix, node in TREE.items():
        if (key == prefix or key.startswith(prefix + ".") or key.startswith(prefix)) and \
                (best is None or len(prefix) > len(best[0])):
            best = (prefix, node)
    return best[1] if best else None
