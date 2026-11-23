"""The paper's reported numbers, each computed from the collected results: the registry check_claims.py reads.

Every number in the text that is wrapped as \\claim{key}{text} has an entry here: key -> (what it is, a function of the
results folder returning the numbers the text states). The text's numbers and the computed ones are compared by
check_claims.py after rounding the computed ones to the decimals typed, as a sorted list (so "-8 to -22" and a computed
[-22, -8] agree). A function returns exactly the numbers the wrapped text contains, in any order: a range is [min, max],
a count is [k] or [k, n] for "k of n". Sources are the figure data (figdata_act*.py), the supplement's generated CSVs
(sample_tables.py, path_fade_phase.py, prereturn_variants.py, probe_tables.py) and, where nothing else holds the
number, a probe round read through probe_summary. A missing file stops the check (2026-10-13).
"""
import functools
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


def _home(r, need, metric, arm):
    d = _csv(r, "figdata/act2/c_home.csv")
    v = d[(d.need == need) & (d.metric == metric) & (d.arm == arm) & (d.step == 8)].value
    if len(v) != 5:
        raise ValueError(f"c_home {need} {metric} {arm}: {len(v)} seeds")
    return v


def _home_arrival(r, need, k, arm):
    """The main-water fade's arrival at the main water by follow step k (c_home_arrival.csv: first passage), one arm
    per seed (18 Oct)."""
    d = _act2(r, "c_home_arrival")
    v = d[(d.need == need) & (d.step == k) & (d.arm == arm) & (d.metric == "reached")]
    if len(v) != 5:
        raise ValueError(f"c_home_arrival {need} {k} {arm}: {len(v)} seeds")
    return v


def _path_arm(r, arm):
    """Fig. 3b: forward progress per move in one arm (fade_000 intact, fade_100 removed), thirsty and hungry walking
    agents, per seed (18 Oct: the fade reported against the intact agent, beside the blind write)."""
    d = _act2(r, "b_path")
    v = d[(d.metric == "forward") & (d.arm == arm) & d.need.isin(["thirsty", "hungry"])].value
    if len(v) != 10:
        raise ValueError(f"b_path {arm}: {len(v)} rows, expected 2 needs x 5 seeds")
    return v


def _path_blind(r):
    """Fig. 3b's blind arm: forward progress with the content written where the read-out cannot see it, minus intact,
    thirsty and hungry walking agents, per seed (17 Oct)."""
    d = _act2(r, "b_path")
    v = d[(d.metric == "forward") & (d.arm == "blind - fade_000") & d.need.isin(["thirsty", "hungry"])].value
    if len(v) != 10:
        raise ValueError(f"b_path blind: {len(v)} rows, expected 2 needs x 5 seeds")
    return v


def _home_first(r, need, k, arm):
    """Fig. 3c (c_home_first_drink.csv, 19 Oct): the first drink within k follow steps taken at the main water, one arm
    per seed."""
    d = _act2(r, "c_home_first_drink")
    v = d[(d.need == need) & (d.step == k) & (d.arm == arm) & (d.metric == "drank_at_home")]
    if len(v) != 5:
        raise ValueError(f"c_home_first_drink {need} {k} {arm}: {len(v)} seeds")
    return v


# The cells the supplement names as unresolved (17 Nov): thirsty agents on seeds 1 and 5, sated agents on seed 3.
FIRST16_UNRESOLVED = {("thirsty", 1), ("thirsty", 5), ("fed", 3)}


def _home_first_unresolved(r):
    """Magnitudes (points) of the first-drink slopes whose interval includes zero; stops if they are not the named cells."""
    d = pd.concat([_home_first(r, n, 16, "slope on alpha") for n in NEEDS3])
    open_ = d[(d.ci_low <= 0) & (d.ci_high >= 0)]
    cells = {(n, int(s)) for n, s in zip(open_.need, open_.seed)}
    if cells != FIRST16_UNRESOLVED:
        raise ValueError(f"unresolved first-drink cells are {sorted(cells)}, the text names {sorted(FIRST16_UNRESOLVED)}")
    return rng(open_.value, 100, True)


def _home_heading_falls(r):
    d = _csv(r, "figdata/act2/c_home.csv")
    s = d[(d.need == "thirsty") & (d.metric == "toward_own") & (d.arm == "slope on alpha") & (d.step == 8)]
    return s[s.ci_high < 0].value


# --- Supplement: the main-water fade at the turn home (II.2.h; figdata_prereturn_fade.py, 16 Nov) -------------------
def _pfade(r, need, arm, column="value", metric="reached", step=32):
    """ladder.csv: one arm (or 'slope on alpha', 'blind - fade_000') per seed, by follow step 32."""
    d = _csv(r, "figdata/prereturn_fade/ladder.csv")
    v = d[(d.need == need) & (d.arm == arm) & (d.metric == metric) & (d.step == step)][column]
    if len(v) != 5:
        raise ValueError(f"prereturn_fade ladder {need} {arm} {metric} {step}: {len(v)} seeds")
    return v


def _pfade_drop(r, need, arm):
    """A fall in reaching the main water, as magnitudes in points: refuses a seed whose change is not a fall."""
    v = _pfade(r, need, arm)
    if (v >= 0).any():
        raise ValueError(f"prereturn_fade {need} {arm}: not a fall on every seed")
    return rng(v, 100, True)


def _pfade_trips(r, column, needs):
    d = _csv(r, "figdata/prereturn_fade/trips.csv")
    v = d[d.need.isin(needs)][column]
    if len(v) != 5 * len(needs):
        raise ValueError(f"prereturn_fade trips {column}: {len(v)} rows")
    return v


# --- Act 3 (figdata act3) -------------------------------------------------------------------------------------------
def _obs(r, patch, need, metric, arm):
    d = _csv(r, "figdata/act3/b_obs.csv")
    v = d[(d.patch == patch) & (d.need == need) & (d.metric == metric) & (d.contrast == f"{arm} - noop")].value
    if len(v) != 5:
        raise ValueError(f"b_obs {patch} {metric} {arm}: {len(v)} seeds")
    return v


def _pre(r, patch, measure, arm="treated"):
    d = _csv(r, "figdata/act3/c_prereturn.csv")
    v = d[(d.patch == patch) & (d.arm == arm) & (d.measure == measure)].minus_noop
    if len(v) != 5:
        raise ValueError(f"c_prereturn {patch} {measure}: {len(v)} seeds")
    return v


def _train(r, ckp):
    d = _csv(r, "figdata/act3/d_training.csv")
    return d[(d.ckp == ckp) & (d.measure == "closer_8")].minus_noop


def _maps(r, m, lead, step, measure):
    d = _csv(r, "figdata/act3/e_maps.csv")
    v = d[(d["map"] == m) & (d.lead == lead) & (d.step == step) & (d.measure == measure)].minus_noop
    if len(v) != 5:
        raise ValueError(f"e_maps {m} {lead} {step} {measure}: {len(v)} seeds")
    return v


def _arrival(r, measure, arm, step, lead=12):
    """Fig. 4b (a_arrival.csv): the share of events that have reached the main water or drunk by follow step k, per seed."""
    d = _csv(r, "figdata/act3/a_arrival.csv")
    v = d[(d.lead == lead) & (d.arm == arm) & (d.step == step)][measure]
    if len(v) != 5:
        raise ValueError(f"a_arrival {lead} {arm} {step} {measure}: {len(v)} seeds")
    return v


def _arrival_maps(r, maps, column, lead=12, patch="thirst", measure="reached"):
    """Fig. 4d (e_arrival_maps.csv): at the main water (or, measure "drank", drunk from any water; 17 Oct) by 4 steps
    after the turn, per map and seed."""
    d = _csv(r, "figdata/act3/e_arrival_maps.csv")
    v = d[d["map"].isin(maps) & (d.lead == lead) & (d.patch == patch) & (d.step == lead + 4)
          & (d.measure == measure)][column]
    if len(v) != 5 * len(maps):
        raise ValueError(f"e_arrival_maps {maps} {lead} {measure} {column}: {len(v)} rows")
    return v


def _body_readout_r2(r):
    d = _csv(r, "body_readouts.csv")
    return d[d.metric == "r2"].value


def _neighbours_at_16(r, measure):
    return pd.concat([_maps(r, m, lead, 16, measure) for m in ("s45", "u64") for lead in (12, 4)])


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


def _variant(r, map_name, variant, measure, step):
    d = _csv(r, "prereturn_variants_s1.csv")
    g = d[(d["map"] == map_name) & (d.variant == variant) & (d.measure == measure)]
    g = g[g.step == step] if step is not None else g[g.step.isna()]
    if len(g) != 1:
        raise ValueError(f"prereturn_variants {map_name} {variant} {measure}")
    return [float(g.minus_noop.iloc[0])]


# --- supplement ------------------------------------------------------------------------------------------------------
PHASE_THRESHOLD = 0.80   # the phase paragraph's "0.80 or above" (shares compared at two decimals)


def _phase(r):
    d = _csv(r, "path_fade_phase.csv")
    return d[d.need.isin(["thirsty", "hungry"])]


def _sweep5000_runs(r, target, age):
    ps = _module("probe_summary")
    root = os.path.join(r, "appendix", "A2_bound", "a2_sweep5000", "raw", "probe_round_d4dabde")
    g = ps.gains(ps.load([root], "memory"), "memory", "buffer32")
    return g[(g.target == target) & (g.age == age)]


def _sweep5000(r, target, age):
    ps = _module("probe_summary")
    root = os.path.join(r, "appendix", "A2_bound", "a2_sweep5000", "raw", "probe_round_d4dabde")
    g = ps.gains(ps.load([root], "memory"), "memory", "buffer32")
    return g[(g.target == target) & (g.age == age)].gain.dropna()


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


def _survival(r, name):
    return _csv(r, f"appendix/A5_returns/a5_survival/raw/survival_3ed9a90/{name}.csv")


def _onset_median(r):
    d = pd.concat([_csv(r, f"appendix/A5_returns/a5_survival/raw/survival_d5d9de8/onset_s{s}.csv") for s in (1, 2)])
    return d[d.ckp <= 20]["median"]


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


def _within_mean(r, map_, target, ckp):
    return [float(_within(r, map_, target, ckp).mean())]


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


def _share(d, needs=("thirsty", "hungry")):
    return d[(d.metric == "forward") & (d.arm == "share accounted (scramble floor)") & d.need.isin(needs)].value


def _edit(r, hold, step, column, arm="treated"):
    d = _act2(r, "d_edit")
    v = d[(d.hold == hold) & (d.step == step) & (d.arm == arm)][column]
    if len(v) != 5:
        raise ValueError(f"d_edit {hold} {step} {arm}: {len(v)} seeds")
    return v


# --- the text-only results (textdata.py) ---------------------------------------------------------------------------
def _text(r, name):
    return _csv(r, f"textdata/{name}.csv")


def _random_walk(r, nomem):
    import glob
    pat = "mt2_s64_structds_tiles0064_nomem_s?_002000" if nomem else "mt2_s64_structds_tiles0064_s?_002000"
    found = sorted(glob.glob(os.path.join(r, "appendix", "A5_returns", "a5_retrace_null", "raw", "retrace_null_2000_ee2c2ec",
                                          f"{pat}_retrace_null.csv")))
    if len(found) != 5:
        raise FileNotFoundError(f"retrace_null_2000: {len(found)} files for {pat}")
    return [float(pd.read_csv(f).walk_return_rate.mean() * 100) for f in found]


def _spec_foliage(r):
    d = _text(r, "specificity")
    return d[(d.baseline == "buffer8") & (d.target == "nearest_foliage")]


def _body_c(r, metric, arm):
    d = _text(r, "body_c")
    v = d[(d.metric == metric) & (d.arm == arm) & (d.step.astype(str) == "window")].value
    if len(v) != 5:
        raise ValueError(f"body_c {metric} {arm}: {len(v)} seeds")
    return v


def _fold(r, measure):
    v = _pre(r, "water_thirst_lead12", measure)
    return [float(v.max() / v.min())]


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
            ("nearest_water", 16, "memory", "buffer8"), ("nearest_foliage", 32, "memory", "buffer8"),
            ("position", 16, "position", "frame"), ("position", 64, "position", "frame")]
MLP_COLUMNS = {"cx": "err_c_x", "shuffled": "err_shuffled_x", "gain": "gain"}


# --- supplement, the bound, resources and spawn ----------------------------------------------------------------------
def _sweep5000_spec(r, target, ages):
    """Resource specificity on structured 32 at 5,000 (seed 1) beyond 8 views: state minus shuffled share of
    predictions nearer the probe's own resource, where water and foliage lie in opposite directions."""
    ps = _module("probe_summary")
    root = os.path.join(r, "appendix", "A2_bound", "a2_sweep5000", "raw", "probe_round_d4dabde")
    s = ps.specificity(ps.load([root], "memory"), "buffer8")
    s = s[s.run.str.contains("structds_tiles0032") & (s.target == target) & s.fixed_age.isin(ages)]
    p = s.pivot_table(index="fixed_age", columns="input", values="value")
    if len(p) != len(ages):
        raise ValueError(f"structured 32 specificity {target}: ages {list(p.index)}")
    return list(p["c+obs_hist8"] - p["c_shuffled+obs_hist8"])


def _spawn_home(r):
    import glob
    files = sorted(glob.glob(os.path.join(r, "appendix", "A3_spawn", "a3_spawn", "raw", "act1_controls_73fe140",
                                          "spawn_home", "*.csv")))
    if len(files) != 10:   # five seeds x ages 32 and 64
        raise FileNotFoundError(f"spawn_home: {len(files)} files, expected 10")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _spawn(r, age, stratum):
    d = _spawn_home(r)
    d = d[(d.age == age) & (d.stratum == stratum)]
    if len(d) != 5:
        raise ValueError(f"spawn_home {age} {stratum}: {len(d)} seeds")
    return d


# --- supplement, returns: the return state and turn anticipation (a5_returns, five B seeds at 2,000) ---------------
@functools.lru_cache(maxsize=None)
def _a5(r, part):
    import glob
    files = sorted(glob.glob(os.path.join(r, "appendix", "A5_returns", "a5_returns", "raw", "act1_controls_73fe140",
                                          part, "*", "results.csv")))
    if len(files) != 5:
        raise FileNotFoundError(f"a5_returns {part}: {len(files)} seeds")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _return_state(r, check, variant, stratum):
    d = _a5(r, "return_state")
    v = d[(d.check == check) & (d.variant == variant) & (d.stratum == stratum)].value
    if len(v) != 5:
        raise ValueError(f"return_state {check} {variant} {stratum}: {len(v)} seeds")
    return v


def _turn_gain(r, base, k, stratum="pooled"):
    """Turn anticipation k steps ahead: AUC of c + covariates minus that of the shuffled state + covariates, per seed."""
    d = _a5(r, "turn")
    p = d[(d.analysis == "anticipation") & (d.stratum == stratum)].pivot_table(index="pool", columns="name", values="value")
    return p[f"c+{base}_k{k}"] - p[f"c_shuffled+{base}_k{k}"]


# --- supplement, training length (B seed 1 unless stated; m1_training refits, a6_training probes) ------------------
def _refit(r, seed, target):
    """Per-bin refit gain along training (matched_refit_B_full: one probe per bin of true distance), by checkpoint."""
    rs = _module("refit_summary")
    path = os.path.join(r, "main", "act1", "m1_training", "raw", "matched_refit_B_full_b63cb9e", f"B_s{seed}_{target}.csv")
    d = _csv(r, os.path.relpath(path, r))
    p = rs.pooled(d, "obs" if target.startswith("spawn") else "obs_hist8")
    return p[p["mode"] == "per_bin"].set_index("ckp").gain


@functools.lru_cache(maxsize=None)
def _trainlen(r, sub):
    import glob
    root = os.path.join(r, "appendix", "A6_training", "a6_training", "raw", "trainlen_B_dba2c7b", "probes", sub)
    files = glob.glob(os.path.join(root, "**", "results.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"trainlen_B probes {sub} missing")
    d = pd.concat([pd.read_csv(f).assign(pool=os.path.basename(os.path.dirname(f))) for f in files], ignore_index=True)
    e = d[(d.metric == "distance_error_tiles") & (d.stratum == "all")]
    return e.assign(ckp=e.pool.str[-6:].astype(int))


def _trainlen_gain(r, sub, model, target, age, x):
    """Gain 1 - e(c+X)/e(c_shuffled+X) by checkpoint, B seed 1 (training-length probes)."""
    e = _trainlen(r, sub)
    e = e[(e.model == model) & (e.target == target) & (e.fixed_age == age)]
    p = e.pivot_table(index="ckp", columns="input", values="value")
    return 1 - p[f"c+{x}"] / p[f"c_shuffled+{x}"]


def _refit_bins(r, target, mode="balanced", run="B_s{seed}", seeds=(1, 2, 3)):
    """Within-bin gain 1 - e(c+X)/e(c_shuffled+X) by bin of true distance and checkpoint, mean over the seeds that have
    the bin (matched_refit_B_full; Structured Big from matched_refit_3f98818 with run="sbig", seeds=(None,))."""
    out = []
    for sd in seeds:
        name = run.format(seed=sd)
        sub = "matched_refit_3f98818" if name == "sbig" else "matched_refit_B_full_b63cb9e"
        d = _csv(r, f"main/act1/m1_training/raw/{sub}/{name}_{target}.csv")
        x = "obs" if target.startswith("spawn") else "obs_hist8"
        g = d[d["mode"] == mode].pivot_table(index=["bin", "ckp"], columns="input", values="error")
        out.append((1 - g[f"c+{x}"] / g[f"c_shuffled+{x}"]).rename("gain").reset_index())
    return pd.concat(out).groupby(["bin", "ckp"]).gain.mean().unstack("ckp")


def _bin_course(r, target, b):
    """[the bin's peak over checkpoints, its value at 2,000] (balanced refit, mean over seeds 1-3)."""
    row = _refit_bins(r, target).loc[b]
    return [float(row.max()), float(row[2000])]


def _sbig_pooled(r):
    rs = _module("refit_summary")
    p = rs.pooled(_csv(r, "main/act1/m1_training/raw/matched_refit_3f98818/sbig_past_offset_16_age32.csv"), "obs_hist8")
    return p[p["mode"] == "per_bin"].set_index("ckp").gain


def _u64_refit(r, seed, target):
    """Unstructured 64 (a6_training_u64), per-bin refit gain along training, by checkpoint."""
    rs = _module("refit_summary")
    d = _csv(r, f"appendix/A6_training/a6_training_u64/raw/trainlen_u64_s{seed}_f9d5585/refit/u64_s{seed}_{target}.csv")
    p = rs.pooled(d, "obs" if target.startswith("spawn") else "obs_hist8")
    return p[p["mode"] == "per_bin"].set_index("ckp").gain


def _map_bins(r, rel, x, bins, maps):
    """Within-bin gains of a refit across networks (refit_summary.map_bins, per-bin mode): the seed means of the given
    bins and maps."""
    rs = _module("refit_summary")
    a = rs.map_bins(_csv(r, rel), x, "per_bin", rel)
    a = a[a["map"].isin(maps)]
    if bins is not None:
        a = a[a.bin.isin(bins)]
    if a.empty or set(a["map"]) != set(maps):
        raise ValueError(f"{rel}: maps {sorted(set(a['map']))}, expected {sorted(maps)}")
    return a.gain


ENV2000 = "main/act1/m1_environment/raw/refit_maps2000_u45_6dae119"
SWEEP5000 = "appendix/A7_environment/a7_environment/raw/refit_sweep5000_b351bcc"


def _original(r, m, metric):
    d = _text(r, "original")
    return d[(d["map"] == m) & (d.metric == metric)]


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
def _water5000_alignment(r):
    """Seed 1 at 5,000, the nearest-water fade split by how aligned the remembered water is with the 8-step path
    (necessity.py --ended-holds keep --split-alignment, as the a_act2_checks summary runs it): drinking per unit alpha
    at follow step 8, per alignment bin."""
    import glob
    nec = _module("necessity")
    paths = sorted(glob.glob(os.path.join(r, "appendix", "act2", "a_act2_checks", "raw", "interventions", "confirm_fcf0120",
                                          "*_fade_thirsty_shard*.csv")))
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):   # the analysis prints its hold and drift checks
        (name, d), = nec.pooled_runs(paths)
        d, _ = nec.ended_holds(d, "keep", name)
        d = nec.shadow_drift(d, None, name)
    align = nec.path_alignment(d)
    out = {}
    rng_ = np.random.default_rng(0)
    for label, lo, hi in nec.ALIGNMENT_BINS:
        t = pd.DataFrame(nec.summarise(d[(align >= lo) & (align < hi)], [8], rng_, name))
        out[label] = float(t[(t.metric == "drank") & (t.arm == "slope on alpha")].value.iloc[0])
    return out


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


def _turn_model(r, name, stratum):
    d = _a5(r, "turn")
    v = d[(d.analysis == "turn_model") & (d.name == name) & (d.stratum == stratum)].value
    if len(v) != 5:
        raise ValueError(f"turn model {name} {stratum}: {len(v)} seeds")
    return v


def _maps_seeds(r, maps, lead, measure, step, seeds=(2, 3, 4, 5)):
    """e_maps (thirst before the turn across maps), per map and seed: the patched-minus-unpatched values."""
    d = _csv(r, "figdata/act3/e_maps.csv")
    d = d[d["map"].isin(maps) & (d.lead == lead) & (d.measure == measure) & d.seed.isin(seeds)]
    d = d[d.step.isna()] if step is None else d[d.step == step]
    if len(d) != len(maps) * len(seeds):
        raise ValueError(f"e_maps {maps} {lead} {measure} {step}: {len(d)} rows")
    return d.sort_values(["map", "seed"])


def _satiety_seeds(r, maps, measure, step, seeds=(2, 3, 4, 5)):
    d = _text(r, "satiety_maps")
    d = d[d["map"].isin(maps) & (d.measure == measure) & d.seed.isin(seeds)]
    d = d[d.step.isna()] if step is None else d[d.step == step]
    if len(d) != len(maps) * len(seeds):
        raise ValueError(f"satiety_maps {maps} {measure} {step}: {len(d)} rows")
    return d.minus_noop


def _variants(r, maps, variants, measure, step):
    return [_variant(r, m, v, measure, step)[0] for m in maps for v in variants]


NEIGHBOURS_S1 = ("structured 45", "unstructured 64")


def _wtrain(r, metric, arm, ckp, column="value"):
    """The nearest-water fade over training (figdata act2 e_water_training), per seed in seed order."""
    d = _act2(r, "e_water_training")
    v = d[(d.metric == metric) & (d.arm == arm) & (d.ckp == ckp)].sort_values("seed")[column]
    if len(v) != 5:
        raise ValueError(f"e_water_training {metric} {arm} {ckp}: {len(v)} seeds")
    return v


def _wtrain_blind(r):
    """The blind write against alpha 0 at every checkpoint and seed (drinking, points): the cells by size."""
    d = _act2(r, "e_water_training")
    return d[(d.metric == "drank") & (d.arm == "blind - fade_000")].assign(points=lambda x: 100 * x.value)


def _within45(r):
    """Share of predicted directions within 45 degrees, 16 steps back at age 32, 8-12 tiles, straight paths, c with the
    last 8 views, by checkpoint (matched on distance and straightness; B seed 1)."""
    d = _csv(r, "appendix/A6_training/a6_training/raw/trainlen_B_dba2c7b/matched_82e9f7d/path.csv")
    d = d[(d.target == "past_offset_16") & (d.age == 32) & (d.bin == "8-12") & (d.path == "straight")
          & (d.input == "c+obs_hist8")]
    return d.set_index("ckp").within45


def _between(series, lo, hi):
    return series[(series.index >= lo) & (series.index <= hi)]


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
    "a1.retrace.B": (A1, "share retracing, trained", lambda r: _returns(r, "B", "retrace_share", 1)),
    "a1.retrace.nomem": (A1, "memoryless", lambda r: _returns(r, "memoryless", "retrace_share", 1)),
    "a1.death.B": (A1, "trips ending in death, trained, %", lambda r: _returns(r, "B", "share_ended")),
    "a1.death.nomem": (A1, "memoryless", lambda r: _returns(r, "memoryless", "share_ended")),
    "a1.life.B": (A1, "median life at 2,000, trained, five seeds", lambda r: rng(_survival(r, "B2000")["median"])),
    "a1.life.nomem": (A1, "memoryless", lambda r: rng(_survival(r, "memoryless2000")["median"])),
    # Act 1, measuring memory: the memoryless floor
    "a1.floor.view": (A1, "memoryless, beyond the view: seed means over targets and ages",
                      lambda r: rng(_means(_view(r, "memoryless")))),
    "a1.floor.drawn": (A1, "memoryless, as Fig. 2a-c draw it: seed means over targets and ages", lambda r: rng(_floor_drawn(r))),
    "a1.floor.buffer32": (A1, "memoryless, beyond the last 32 views: seed means", lambda r: rng(
        _means(_act1(r, "c_bound"), map="memoryless", baseline="buffer32"))),
    "a1.floor.max_seed": (A1, "memoryless: the largest single seed over every target, age and baseline", lambda r: [
        float(pd.concat([_view(r, "memoryless").gain, _act1(r, "c_bound").query("map == 'memoryless'").gain]).max())]),
    "a1.trained.young": (A1, "trained, position family beyond the view at ages 8-16, seed means", lambda r: rng(
        _means(_act1(r, "b_age"), map="B", age=(8, 16)))),
    # Act 1, what the state carries (structured 64 at 2,000)
    "a1.position.8": (A1, "position beyond the view at age 8, mean [min, max]", lambda r: _cell(r, "b_age", "position", 8)),
    "a1.position.8.mean": (A1, "position beyond the view at age 8, mean", lambda r: _cell(r, "b_age", "position", 8)[:1]),
    "a1.position.8.range": (A1, "position beyond the view at age 8, range over seeds", lambda r: _cell(r, "b_age", "position", 8)[1:]),
    "a1.spawnoff.8": (A1, "spawn offset at 8", lambda r: _cell(r, "b_age", "spawn_offset", 8)),
    "a1.spawnoff.8.mean": (A1, "spawn offset at 8, mean", lambda r: _cell(r, "b_age", "spawn_offset", 8)[:1]),
    "a1.spawnoff.8.range": (A1, "spawn offset at 8, range over seeds", lambda r: _cell(r, "b_age", "spawn_offset", 8)[1:]),
    "a1.spawnoff.64.range": (A1, "spawn offset at 64, range over seeds", lambda r: _cell(r, "b_age", "spawn_offset", 64)[1:]),
    "a1.path8.16": (A1, "8 steps back beyond the view at 16, mean", lambda r: _cell(r, "c_view", "past_offset_8", 16)[:1]),
    "a1.path32.32": (A1, "32 steps back beyond the view at 32, mean", lambda r: _cell(r, "c_view", "past_offset_32", 32)[:1]),
    "a1.path8.buffer8": (A1, "8 steps back beyond 8 views, seed means at every age", lambda r: rng(
        _means(_act1(r, "c_bound"), map="B", baseline="buffer8", target="past_offset_8"))),
    "a1.path8.buffer32": (A1, "8 steps back beyond 32 views, seed means", lambda r: rng(
        _means(_act1(r, "c_bound"), map="B", baseline="buffer32", target="past_offset_8"))),
    "a1.path32.at64": (A1, "32 steps back beyond the view at 64, mean", lambda r: _cell(r, "c_view", "past_offset_32", 64)[:1]),
    "a1.path32.fall.buffer32": (A1, "32 steps back beyond 32 views at 32 and 64", lambda r: [
        _cell(r, "c_bound", "past_offset_32", a, baseline="buffer32")[0] for a in (32, 64)]),
    "a1.spawnoff.64.mean": (A1, "spawn offset at 64, mean", lambda r: _cell(r, "b_age", "spawn_offset", 64)[:1]),
    "a1.spawnoff.64": (A1, "spawn offset at 64, mean [min, max]", lambda r: _cell(r, "b_age", "spawn_offset", 64)),
    "a1.path8.view.late": (A1, "8 steps back beyond the view, seed means at ages 32 and older", lambda r: rng(
        _means(_act1(r, "c_view"), map="B", target="past_offset_8", age=(32, 64, 128, 256)))),
    "a1.position.late": (A1, "position at 128 and 256", lambda r: rng(_means(_act1(r, "b_age"), map="B", target="position", age=(128, 256)))),
    "a1.spawnoff.late": (A1, "spawn offset at 128 and 256", lambda r: rng(_means(_act1(r, "b_age"), map="B", target="spawn_offset", age=(128, 256)))),
    "a1.home.view": (A1, "main water beyond the view, 16-256", lambda r: rng(_means(_act1(r, "c_view"), map="B", target="home_water"))),
    "a1.foliage.view": (A1, "nearest foliage beyond the view, 16-256", lambda r: rng(_means(_act1(r, "c_view"), map="B", target="nearest_foliage"))),
    "a1.foliage.buffer32": (A1, "nearest foliage beyond 32 views", lambda r: rng(_means(_act1(r, "c_bound"), map="B", target="nearest_foliage", baseline="buffer32"))),
    "a1.home.buffer32.16": (A1, "main water beyond 32 views at 16", lambda r: _cell(r, "c_bound", "home_water", 16, baseline="buffer32")[:1]),
    "a1.home.buffer32.late": (A1, "main water beyond 32 views, 64 and older", lambda r: rng(_means(
        _act1(r, "c_bound"), map="B", target="home_water", baseline="buffer32", age=(64, 128, 256)))),
    "a1.home.buffer32.control": (A1, "memoryless, main water beyond 32 views, seed means from age 64 on", lambda r: rng(
        _means(_act1(r, "c_bound"), map="memoryless", target="home_water", baseline="buffer32", age=(64, 128, 256)))),
    # Act 1, training (seeds 1-3; e_gain within one bin; a5_survival onset; the behaviour curve)
    "a1.onset.life": (A1, "median life in the onset runs up to update 20", lambda r: rng(_onset_median(r))),
    "a1.train.loss": (A1, "8 steps back at 16, share of each seed's peak lost by 2,000, four maps, %",
                      lambda r: rng(_train_loss(r), 100)),
    "a1.train.peak.ckp": (A1, "8 steps back at 16, update of each seed's peak, four maps",
                          lambda r: rng(_train_peak_ckp(r))),
    "a1.train.B.peak": (A1, "8 steps back at 16, peak per seed, structured 64", lambda r: rng(_within(r, "B", "past_offset_8", peak=True))),
    "a1.train.B.2000": (A1, "the same at 2,000", lambda r: rng(_within(r, "B", "past_offset_8", 2000))),
    "a1.train.s45.peak": (A1, "structured 45, peak", lambda r: rng(_within(r, "s45", "past_offset_8", peak=True))),
    "a1.train.s45.2000": (A1, "structured 45 at 2,000", lambda r: rng(_within(r, "s45", "past_offset_8", 2000))),
    "a1.train.u64.peak": (A1, "unstructured 64, peak", lambda r: rng(_within(r, "u64", "past_offset_8", peak=True))),
    "a1.train.u64.2000": (A1, "unstructured 64 at 2,000", lambda r: rng(_within(r, "u64", "past_offset_8", 2000))),
    "a1.train.u45.peak": (A1, "unstructured 45, peak", lambda r: rng(_within(r, "u45", "past_offset_8", peak=True))),
    "a1.train.u45.2000": (A1, "unstructured 45 at 2,000", lambda r: rng(_within(r, "u45", "past_offset_8", 2000))),
    "a1.train16.B.peak": (A1, "16 steps back at 32, peak, structured 64", lambda r: rng(_within(r, "B", "past_offset_16", peak=True))),
    "a1.train16.B.2000": (A1, "at 2,000", lambda r: rng(_within(r, "B", "past_offset_16", 2000))),
    "a1.train16.u64.peak": (A1, "16 steps back, peak, unstructured 64", lambda r: rng(_within(r, "u64", "past_offset_16", peak=True))),
    "a1.train16.u64.2000": (A1, "at 2,000", lambda r: rng(_within(r, "u64", "past_offset_16", 2000))),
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
    "a1.train16.B.step": (A1, "16 steps back on structured 64 at updates 500 and 750, mean", lambda r: [
        _within_mean(r, "B", "past_offset_16", c)[0] for c in (500, 750)]),
    "a1.train16.s45.step": (A1, "structured 45 at updates 400 and 500", lambda r: [
        _within_mean(r, "s45", "past_offset_16", c)[0] for c in (400, 500)]),
    "a1.train.unstr.returns": (A1, "trips returning on the unstructured maps, every checkpoint from 25, per seed, %",
                               lambda r: rng(_act1(r, "e_returns").query("map in ['u64', 'u45'] and ckp > 0 and ckp <= 2000").value, 100)),
    # Act 1, between worlds (f_env, the 8-step offset in the 2-5-tile bin)
    "a1.env.B.64": (A1, "structured 64 at 64", lambda r: rng(_env(r, ["B"], 64))),
    "a1.env.s45.64": (A1, "structured 45 at 64", lambda r: rng(_env(r, ["s45"], 64))),
    "a1.env.u45.64": (A1, "unstructured 45 at 64", lambda r: rng(_env(r, ["u45"], 64))),
    "a1.env.u64.64": (A1, "unstructured 64 at 64", lambda r: rng(_env(r, ["u64"], 64))),
    "a1.env.struct.64": (A1, "structured 64 and 45 at 64", lambda r: rng(_env(r, ["B", "s45"], 64))),
    "a1.env.unstr.64": (A1, "unstructured 64 and 45 at 64", lambda r: rng(_env(r, ["u45", "u64"], 64))),
    "a1.env.all.16": (A1, "the four maps at 16", lambda r: rng(_env(r, ["B", "s45", "u64", "u45"], 16))),
    "a1.env.all.32": (A1, "the four maps at 32", lambda r: rng(_env(r, ["B", "s45", "u64", "u45"], 32))),
    # Act 1, from textdata
    "a1.spec.range": (A1, "foliage specificity beyond 8 views: range over the cells where the state beats its shuffled "
                          "control", lambda r: rng(_spec_foliage(r).query("difference > 0").difference)),
    "a1.spec.cells": (A1, "cells where it does, of all seed x age cells", lambda r: [
        int((_spec_foliage(r).difference > 0).sum()), len(_spec_foliage(r))]),
    "a1.width.256": (A1, "spawn offset at 32, perceptron, 256-unit twins", lambda r: rng(
        _text(r, "width_mlp").query("target == 'spawn_offset' and age == 32").gain_256)),
    "a1.width.64": (A1, "the same, 64-unit partners", lambda r: rng(
        _text(r, "width_mlp").query("target == 'spawn_offset' and age == 32").gain_64)),
    "a1.width.pairs": (A1, "matched pairs", lambda r: [len(_text(r, "width_mlp").query("target == 'spawn_offset' and age == 32"))]),
    "a1.rw.nomem": (A1, "a random walk as long as the way back, from the trip's farthest point, reaches the main water: "
                        "memoryless control's returned trips, %, per seed", lambda r: rng(_random_walk(r, True))),
    "a1.rw.B": (A1, "the same on the trained agents' returned trips", lambda r: rng(_random_walk(r, False))),
    "a1.original.easy": (A1, "trips ending in death, Original Easy, %", lambda r: [float(
        _text(r, "original").query("metric == 'share_ended' and map == 'orig_easy_h64'").value.mean() * 100)]),
    "a1.original.hard": (A1, "trips ending in death, Original Hard, %", lambda r: [float(
        _text(r, "original").query("metric == 'share_ended' and map == 'orig_hard_h64'").value.mean() * 100)]),
    # Act 2, from textdata
    "a2.edit.placebo16": (A2, "distance from the start after 16 steps under the placebo, one write", lambda r: rng(
        _text(r, "placebo_moved").query("measure == 'moved_16' and arm == 'placebo' and hold == 'released'")["mean"])),
    # Act 3, from textdata and the figure data
    "a3.pre.fold.drank": (A3, "thirst 12 before: largest over smallest seed effect, drinking", lambda r: _fold(r, "drank")),
    "a3.pre.fold.closer": (A3, "the same, closer at 8 steps", lambda r: _fold(r, "closer_8")),
    "a3.maps.satiety.drank": (A3, "satiety 4 before, drinking on structured 64, 45 and unstructured 64, points", lambda r: rng(
        _text(r, "satiety_maps").query("measure == 'drank'").minus_noop, 100)),
    "a3.gates.water": (A3, "the water value moves each gate by this many times its spread", lambda r: rng(
        _text(r, "gates").query("body == 'water' and route != 'all'").vs_sd)),
    "a3.cwrite.drank": (A3, "thirst written into c: drinking, top dose minus none, points", lambda r: rng(
        _body_c(r, "drank", "sigma_2p4 - sigma_0"), 100)),
    "a3.cwrite.ate": (A3, "eating", lambda r: rng(_body_c(r, "ate", "sigma_2p4 - sigma_0"), 100)),
    # Act 2, the path trace keeps the agent going (structured 64 at 2,000; over training; across maps)
    "a2.path.share": (A2, "share of forward progress the trace accounts for, thirsty and hungry, per seed", lambda r: rng(
        _share(_act2(r, "b_path").query("step == 8")))),
    "a2.rot.B": (A2, "course off the rotated trace, thirsty and hungry, structured 64, per seed", lambda r: rng(
        _rotation_dev(r).query("map == 'B' and need in ['thirsty', 'hungry']").dev)),
    "a2.path.fed": (A2, "fed agents' forward progress, trace intact and removed (means over seeds)", lambda r: [
        float(_act2(r, "b_path").query("step == 8 and need == 'fed' and arm == @a").value.mean())
        for a in ("fade_000", "fade_100")]),
    "a2.path.momentum.200": (A2, "forward progress with the trace intact at update 200, needs averaged, mean",
                             lambda r: [float(_needs_mean(_act2(r, "d_training").query("arm == 'fade_000'")).query(
                                 "ckp == 200").value.mean())]),
    "a2.path.momentum.2000": (A2, "the same at 2,000", lambda r: [float(_needs_mean(_act2(r, "d_training").query(
        "arm == 'fade_000'")).query("ckp == 2000").value.mean())]),
    "a2.path.intact": (A2, "forward progress per move, path intact, thirsty and hungry, per seed",
                       lambda r: rng(_path_arm(r, "fade_000"))),
    "a2.path.removed": (A2, "forward progress per move at alpha = 1, thirsty and hungry, per seed",
                        lambda r: rng(_path_arm(r, "fade_100"))),
    "a2.path.blind": (A2, "blind write minus intact, forward progress per move, thirsty and hungry, per seed",
                      lambda r: rng(_path_blind(r))),
    "a2.path.share.training": (A2, "share at 200, 400, 1,000 and 2,000, thirsty and hungry, per seed",
                               lambda r: rng(_share(_act2(r, "e_training")))),
    "a2.maps.forward.unstr": (A2, "forward progress, trace intact, unstructured maps, needs averaged per seed",
                              lambda r: rng(_needs_mean(_act2(r, "f_maps").query(
                                  "metric == 'forward' and arm == 'fade_000' and map in ['u64', 'u45']")).value)),
    "a2.maps.forward.B": (A2, "the same on structured 64", lambda r: rng(_needs_mean(_act2(r, "f_maps").query(
        "metric == 'forward' and arm == 'fade_000' and map == 'B'")).value)),
    "a2.maps.share": (A2, "share on the four maps, thirsty and hungry, per seed", lambda r: rng(_share(_act2(r, "f_maps")))),
    "a2.maps.rot": (A2, "course off the rotated trace on every map, thirsty and hungry", lambda r: rng(
        _rotation_dev(r).query("need in ['thirsty', 'hungry']").dev)),
    "a2.maps.rot.fed.structured": (A2, "fed agents on the structured maps", lambda r: rng(
        _rotation_dev(r).query("need == 'fed' and map in ['B', 's45']").dev)),
    "a2.maps.rot.fed.unstructured": (A2, "fed agents on the unstructured maps", lambda r: rng(
        _rotation_dev(r).query("need == 'fed' and map in ['u64', 'u45']").dev)),
    # Act 2, the position edit (d_edit: walk-back toward the true position, decoded shift still installed)
    "a2.edit.released16": (A2, "walk-back after one write, 16 steps", lambda r: rng(_edit(r, "released", 16, "walk"))),
    "a2.edit.held16": (A2, "walk-back held, 16 steps", lambda r: rng(_edit(r, "held", 16, "walk"))),
    "a2.edit.belief16": (A2, "cells of the false shift still decoded 16 steps after one write", lambda r: rng(
        _edit(r, "released", 16, "belief"))),
    # Act 2, the remembered main water is used for drinking
    "a2.home.slope.thirsty": (A2, "drinking per unit alpha, thirsty, points (magnitudes)",
                              lambda r: rng(_home(r, "thirsty", "drank", "slope on alpha"), 100, True)),
    "a2.home.share.thirsty": (A2, "share accounted, thirsty", lambda r: rng(_home(r, "thirsty", "drank",
                                                                                   "share accounted (scramble floor)"))),
    "a2.home.rotated.thirsty": (A2, "drinking drop with the memory rotated, thirsty, points",
                                lambda r: rng(_home(r, "thirsty", "drank", "scramble - fade_000"), 100, True)),
    "a2.home.unedited.thirsty": (A2, "unedited drinking, thirsty, %", lambda r: rng(_home(r, "thirsty", "drank", "fade_000"), 100)),
    "a2.home.unedited.hungry_fed": (A2, "unedited drinking, hungry and fed, %", lambda r: rng(pd.concat(
        [_home(r, n, "drank", "fade_000") for n in ("hungry", "fed")]), 100)),
    "a2.home.blind": (A2, "blind write minus intact, drinking within the 16 follow steps, thirsty, hungry and fed, points", lambda r: rng(
        pd.concat([_home(r, n, "drank", "blind - fade_000") for n in ("thirsty", "hungry", "fed")]), 100)),
    "a2.home.reached8.thirsty": (A2, "reached the main water by 8 steps, slope per unit alpha, thirsty, points (magnitudes)",
                                 lambda r: rng(_home_arrival(r, "thirsty", 8, "slope on alpha").value, 100, True)),
    "a2.home.reached8.thirsty.seeds": (A2, "seeds whose arrival slope interval lies below zero, thirsty, by 8 steps",
                                       lambda r: [int((_home_arrival(r, "thirsty", 8, "slope on alpha").ci_high < 0).sum())]),
    "a2.home.slope.all": (A2, "drinking per unit alpha, thirsty, hungry and fed, points (magnitudes)", lambda r: rng(
        pd.concat([_home(r, n, "drank", "slope on alpha") for n in ("thirsty", "hungry", "fed")]), 100, True)),
    "a2.home.first16.slope": (A2, "first drink at the main water within 16 steps, slope per unit alpha, thirsty, hungry "
                              "and fed, points (magnitudes)", lambda r: rng(pd.concat(
        [_home_first(r, n, 16, "slope on alpha").value for n in NEEDS3]), 100, True)),
    "a2.home.first16.seeds": (A2, "seed and need cells (of 15) whose slope interval lies below zero, 16 steps",
                              lambda r: [int(sum((_home_first(r, n, 16, "slope on alpha").ci_high < 0).sum()
                                                 for n in NEEDS3))]),
    "a2.home.first16.sign": (A2, "seed and need cells (of 15) whose slope is below zero, 16 steps",
                             lambda r: [int(sum((_home_first(r, n, 16, "slope on alpha").value < 0).sum()
                                                for n in NEEDS3))]),
    "a2.home.first16.unresolved": (A2, "the slopes whose interval includes zero (thirsty seeds 1 and 5, sated seed 3), "
                                   "16 steps, points (magnitudes)", _home_first_unresolved),
    "a2.home.first16.blind": (A2, "blind write minus intact, first drink at the main water within 16 steps, thirsty, "
                              "hungry and fed, points", lambda r: rng(pd.concat(
        [_home_first(r, n, 16, "blind - fade_000").value for n in NEEDS3]), 100)),
    "a2.home.first16.unedited": (A2, "first drink at the main water within 16 steps, intact, thirsty, hungry and fed, %",
                                 lambda r: rng(pd.concat([_home_first(r, n, 16, "fade_000").value for n in NEEDS3]),
                                               100)),
    "a2.home.slope.hungry": (A2, "drinking per unit alpha, hungry", lambda r: rng(_home(r, "hungry", "drank", "slope on alpha"), 100)),
    "a2.home.slope.fed": (A2, "drinking per unit alpha, fed", lambda r: rng(_home(r, "fed", "drank", "slope on alpha"), 100)),
    "a2.home.heading.seeds": (A2, "seeds on which the heading falls (interval below 0)",
                              lambda r: [len(_home_heading_falls(r))]),
    "a2.home.heading.slope": (A2, "heading per unit alpha on those seeds, points (magnitudes)",
                              lambda r: rng(_home_heading_falls(r), 100, True)),
    "a2.home.heading.rotated": (A2, "heading drop with the memory rotated, thirsty, points",
                                lambda r: rng(_home(r, "thirsty", "toward_own", "scramble - fade_000"), 100, True)),
    "a2.nearest.slope": (A2, "nearest-water fade, drinking per unit alpha (magnitudes)", lambda r: rng(
        _csv(r, "figdata/act2/c_water.csv").query("step == 8 and arm == 'slope on alpha' and metric == 'drank'").value,
        100, True)),
    # Act 3, perceived need steers consumption (Fig. 4b, within the 8 patched steps; and over 16)
    "a3.obs.satiety.drank8": (A3, "satiety to thirsty, drinking within 8, points (magnitudes)",
                              lambda r: rng(_obs(r, "obs_thirsty_shown95", "thirsty", "drank_8", "treated"), 100, True)),
    "a3.obs.satiety.ate8": (A3, "satiety to thirsty, eating within 8", lambda r: rng(_obs(r, "obs_thirsty_shown95", "thirsty", "ate_8", "treated"), 100)),
    "a3.obs.thirst.drank8": (A3, "thirst to fed, drinking within 8", lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "drank_8", "treated"), 100)),
    "a3.obs.thirst.ate8": (A3, "thirst to fed, eating within 8", lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "ate_8", "treated"), 100)),
    "a3.obs.satiety.drank16": (A3, "satiety to thirsty, drinking within 16", lambda r: rng(_obs(r, "obs_thirsty_shown95", "thirsty", "drank_16", "treated"), 100)),
    "a3.obs.thirst.drank16": (A3, "thirst to fed, drinking within 16", lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "drank_16", "treated"), 100)),
    "a3.obs.hunger.drank8": (A3, "hunger to fed, drinking within 8", lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "drank_8", "food"), 100)),
    "a3.obs.hunger.drank8.mag": (A3, "hunger to fed, drinking within 8, points (magnitudes)",
                                 lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "drank_8", "food"), 100, True)),
    "a3.obs.hunger.ate8": (A3, "hunger to fed, eating within 8", lambda r: rng(_obs(r, "obs_fed_shown10", "fed", "ate_8", "food"), 100)),
    "a3.obs.control.drank8": (A3, "control, drinking within 8", lambda r: rng(_obs(r, "obs_thirsty_shown95", "thirsty", "drank_8", "food"), 100)),
    "a3.obs.control.ate8": (A3, "control, eating within 8", lambda r: rng(_obs(r, "obs_thirsty_shown95", "thirsty", "ate_8", "food"), 100)),
    # Act 3, pre-return
    "a3.pre.thirst12.closer8": (A3, "thirst 12 before, closer at 8, tiles", lambda r: rng(_pre(r, "water_thirst_lead12", "closer_8"))),
    "a3.pre.thirst12.drank": (A3, "thirst 12 before, drinking, points", lambda r: rng(_pre(r, "water_thirst_lead12", "drank"), 100)),
    "a3.pre.thirst12.ate": (A3, "thirst 12 before, eating, points", lambda r: rng(_pre(r, "water_thirst_lead12", "ate"), 100)),
    "a3.pre.satiety4.closer8": (A3, "satiety 4 before, closer at 8", lambda r: rng(_pre(r, "water_satiety_lead4", "closer_8"))),
    "a3.pre.satiety4.drank": (A3, "satiety 4 before, drinking", lambda r: rng(_pre(r, "water_satiety_lead4", "drank"), 100)),
    "a3.pre.train.200": (A3, "thirst 12 before at update 200, closer at 8", lambda r: rng(_train(r, 200))),
    "a3.pre.train.400": (A3, "at update 400", lambda r: rng(_train(r, 400))),
    "a3.pre.train.1000": (A3, "at update 1,000", lambda r: rng(_train(r, 1000))),
    "a3.arrive.reached16.treated": (A3, "thirst 12 before, at the main water by 4 steps after the turn, patched, %",
                                    lambda r: rng(_arrival(r, "reached", "treated", 16), 100)),
    "a3.arrive.reached16.noop": (A3, "the same, unpatched", lambda r: rng(_arrival(r, "reached", "noop", 16), 100)),
    "a3.arrive.drank16.treated": (A3, "thirst 12 before, drunk by 4 steps after the turn, patched, %",
                                  lambda r: rng(_arrival(r, "drank", "treated", 16), 100)),
    "a3.arrive.drank16.noop": (A3, "the same, unpatched", lambda r: rng(_arrival(r, "drank", "noop", 16), 100)),
    "a3.arrive.drank24.treated": (A3, "thirst 12 before, drunk by 12 steps after the turn, patched, %",
                                  lambda r: rng(_arrival(r, "drank", "treated", 24), 100)),
    "a3.arrive.drank24.noop": (A3, "the same, unpatched", lambda r: rng(_arrival(r, "drank", "noop", 24), 100)),
    "a3.arrival.maps.s45": (A3, "s45, thirst 12 before, at the main water 4 after the turn, patched minus unpatched, points",
                            lambda r: rng(_arrival_maps(r, ["s45"], "minus_noop"), 100)),
    "a3.arrival.maps.s64": (A3, "the same on structured 64", lambda r: rng(_arrival_maps(r, ["B"], "minus_noop"), 100)),
    "a3.arrival.maps.u64": (A3, "the same on unstructured 64", lambda r: rng(_arrival_maps(r, ["u64"], "minus_noop"), 100)),
    "a3.arrival.maps.u45": (A3, "the same on unstructured 45", lambda r: rng(_arrival_maps(r, ["u45"], "minus_noop"), 100)),
    "a3.arrival.maps.unstr.noop": (A3, "unstructured 64 and 45, unpatched share at the main water 4 after the turn, %",
                                   lambda r: rng(_arrival_maps(r, ["u64", "u45"], "noop"), 100)),
    "a3.arrival.maps.struct": (A3, "structured 64 and 45, thirst 12 before, at the main water 4 after the turn, patched "
                               "minus unpatched, points", lambda r: rng(_arrival_maps(r, ["B", "s45"], "minus_noop"), 100)),
    "a3.arrival.maps.unstr": (A3, "the same on unstructured 64 and 45",
                              lambda r: rng(_arrival_maps(r, ["u64", "u45"], "minus_noop"), 100)),
    "a3.arrival.maps.drank": (A3, "four maps, thirst 12 before, drunk from any water by 4 after the turn, patched minus "
                              "unpatched, points",
                              lambda r: rng(_arrival_maps(r, ["B", "s45", "u64", "u45"], "minus_noop", measure="drank"), 100)),
    "a3.arrival.maps.unstr.drank": (A3, "unstructured 64 and 45, thirst 12 before, drunk from any water by 4 after the "
                                    "turn, patched minus unpatched, points",
                                    lambda r: rng(_arrival_maps(r, ["u64", "u45"], "minus_noop", measure="drank"), 100)),
    "a3.body.readout_r2": (A3, "body read-outs (health, food, water) of c and h at 2,000, R^2 on test maps, four maps x five seeds",
                           lambda r: rng(_body_readout_r2(r))),
    "a3.maps.neighbours.closer16": (A3, "neighbours, closer at 16 steps, both leads", lambda r: rng(_neighbours_at_16(r, "closer_home"))),
    "a3.maps.neighbours.outward16": (A3, "neighbours, outward at 16 steps, both leads", lambda r: rng(_neighbours_at_16(r, "outward"))),
    "a3.hunger.outward16": (A3, "hunger shown to fed agents, outward at 16 steps", lambda r: rng(_move(r, "outward", 16))),
    "a3.hunger.s1.foliage8": (A3, "seed 1, hunger before a turn to the main foliage: farther from it at 8 (magnitude)",
                              lambda r: [abs(_variant(r, "structured 64", "foliage_hunger", "closer_own", 8)[0])]),
    "a3.hunger.s1.outward16": (A3, "seed 1, hunger: outward at 16", lambda r: _variant(r, "structured 64", "foliage_hunger", "outward", 16)),
    "a3.retention.cells": (A3, "seed x body x memory cells where the needy body keeps more", _retention_cells),
    "a3.retention.reversed": (A3, "the two cells where the needy body keeps less (thirst, main water, seeds 2 and 4): "
                              "high minus low", _retention_reversed),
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
    "m.replay.agreed": (M, "pre-return events whose replay agreed with the unpatched run up to the patch, % per run",
                        lambda r: rng(_replay_agreement(r).agreed_share, 100)),
    # supplement
    "s.samples.continued": (S, "shards completed by a continuation", lambda r: [int(_csv(r, "sample_sizes_runs.csv").continued.sum())]),
    "s.phase.means": (S, "phase table: means over seeds, thirsty and hungry", lambda r: rng(
        _phase(r).groupby(["ckp", "phase", "need"]).share.mean())),
    "s.phase.seeds": (S, "phase table: single seeds", lambda r: rng(_phase(r).share)),
    "s.phase.threshold": (S, "the phase table's threshold for a cell where the trace accounts for most progress",
                          lambda r: [PHASE_THRESHOLD]),
    "s.phase.at_least": (S, "seed cells at 0.80 or above, of all", lambda r: [int((_phase(r).share.round(2) >= PHASE_THRESHOLD).sum()),
                                                                              int(_phase(r).share.notna().sum())]),
    "s.phase.below": (S, "seed cells below 0.80", lambda r: [int((_phase(r).share.round(2) < PHASE_THRESHOLD).sum())]),
    "s.phase.below.inbound.events": (S, "events in the inbound cells below 0.80", lambda r: rng(
        _phase(r).query("share < 0.795 and phase == 'inbound'").events)),
    "s.phase.below.outbound": (S, "the outbound cells below 0.80", lambda r: rng(_phase(r).query("share < 0.795 and phase == 'outbound'").share)),
    "s.sweep.p32.age32": (S, "sweep at 5,000, 32 steps back beyond 32 views at age 32", lambda r: rng(_sweep5000(r, "past_offset_32", 32))),
    "s.sweep.p32.age64": (S, "the same at age 64", lambda r: rng(_sweep5000(r, "past_offset_32", 64))),
    "s.sweep.p8.age64": (S, "8 steps back beyond 32 views at age 64", lambda r: rng(_sweep5000(r, "past_offset_8", 64))),
    "s.sweep.p8.age64.structured": (S, "the same on the structured maps with a reported cell (45 and 64; 16 withheld), "
                                       "equal at two decimals", lambda r: sorted(set(
        round(v, 2) for v in _sweep5000_runs(r, "past_offset_8", 64).query("run.str.contains('structds')").gain.dropna()))),
    "s.spec.water": (S, "water specificity beyond 8 views on B, every seed x age cell", lambda r: rng(
        _text(r, "specificity").query("baseline == 'buffer8' and target == 'nearest_water'").difference)),
    "s.spec.s32.foliage": (S, "structured 32 at 5,000, foliage specificity at 32 and 64 (equal at two decimals)",
                           lambda r: sorted(set(round(v, 2) for v in _sweep5000_spec(r, "nearest_foliage", [32, 64])))),
    "s.spec.s32.water": (S, "structured 32 at 5,000, water specificity at 32 and 64",
                         lambda r: _sweep5000_spec(r, "nearest_water", [32, 64])),
    "s.return.auc.c": (S, "return state, outbound against inbound in matched cells, AUC in c", lambda r: rng(
        _return_state(r, "separation", "c", "matched_cells"))),
    "s.return.auc.h": (S, "the same in h", lambda r: rng(_return_state(r, "separation", "h", "matched_cells"))),
    "s.return.share.max": (S, "the return direction's largest share along the water, main-water, nearest-water and 8-step "
                              "path read-outs in c, any seed", lambda r: [float(max(
        _return_state(r, "identity", "c", f"share_along_{t}").max()
        for t in ("water", "home_water", "nearest_water", "past_offset_8")))]),
    "s.turn.auc": (S, "turn anticipation 4 steps ahead beyond the covariates, pooled AUC difference", lambda r: rng(
        _turn_gain(r, "cov", 4))),
    "s.refit.p16.peak": (S, "B seed 1, 16 steps back at 32, per-bin refit: peak over updates 100-250",
                         lambda r: [float(_between(_refit(r, 1, "past_offset_16_age32"), 100, 250).max())]),
    "s.refit.p16.late": (S, "the same at updates 1,000-3,000", lambda r: rng(_between(_refit(r, 1, "past_offset_16_age32"), 1000, 3000))),
    "s.refit.spawn": (S, "spawn offset at 32, per-bin refit: peak over 100-250 and update 2,000", lambda r: [
        float(_between(_refit(r, 1, "spawn_offset_age32"), 100, 250).max()), float(_refit(r, 1, "spawn_offset_age32")[2000])]),
    "s.refit.seeds23.peak": (S, "seeds 2 and 3, 16 steps back at 32, per-bin refit: each seed's peak", lambda r: rng(
        [_refit(r, sd, "past_offset_16_age32").max() for sd in (2, 3)])),
    "s.refit.within45": (S, "directions within 45 degrees at 8-12 tiles, straight paths: update 100 and 3,000",
                         lambda r: [float(_within45(r)[100]), float(_within45(r)[3000])]),
    "s.trainlen.heading": (S, "16 steps back at 32 beyond the last two moves: update 100 and 3,000", lambda r: [
        float(_trainlen_gain(r, "path_heading_main", "ridge", "past_offset_16", 32, "path2")[c]) for c in (100, 3000)]),
    "s.trainlen.mlp": (S, "perceptron, 16 steps back at 32 beyond 8 views: update 100 and 1,000", lambda r: [
        float(_trainlen_gain(r, "mlp_check", "mlp", "past_offset_16", 32, "obs_hist8")[c]) for c in (100, 1000)]),
    "s.trainlen.home.early": (S, "main water at 32 beyond 8 views at update 100", lambda r: [
        float(_trainlen_gain(r, "path_heading_main", "ridge", "home_water", 32, "obs_hist8")[100])]),
    "s.trainlen.home.late": (S, "the same at updates 1,000-5,000", lambda r: rng(_between(
        _trainlen_gain(r, "path_heading_main", "ridge", "home_water", 32, "obs_hist8"), 1000, 5000))),
    "s.bins.p16.8_12": (S, "16 steps back at 32, 8-12 tiles, balanced refit, seeds 1-3: peak and 2,000",
                        lambda r: _bin_course(r, "past_offset_16_age32", "8-12")),
    "s.bins.p16.12_20": (S, "the same, 12-20 tiles", lambda r: _bin_course(r, "past_offset_16_age32", "12-20")),
    "s.bins.p8.5_8": (S, "8 steps back at 16, 5-8 tiles: peak and 2,000", lambda r: _bin_course(r, "past_offset_8_age16", "5-8")),
    "s.sbig.plateau": (S, "Structured Big, 16 steps back at 32, per-bin refit from update 750 on", lambda r: rng(
        _sbig_pooled(r)[lambda g: g.index >= 750])),
    "s.u64.p16.peak": (S, "unstructured 64, 16 steps back at 32, per-bin refit: each seed's peak over updates 150-400",
                       lambda r: rng([_between(_u64_refit(r, sd, "past_offset_16_age32"), 150, 400).max() for sd in (1, 2, 3)])),
    "s.u64.p16.2000": (S, "the same at 2,000, seeds 1, 2, 3", lambda r: [
        float(_u64_refit(r, sd, "past_offset_16_age32")[2000]) for sd in (1, 2, 3)]),
    "s.u64.spawn.peak": (S, "unstructured 64, spawn offset at 32: each seed's peak", lambda r: rng(
        [_u64_refit(r, sd, "spawn_offset_age32").max() for sd in (1, 2, 3)])),
    "s.u64.spawn.2000": (S, "the same at 2,000", lambda r: rng([_u64_refit(r, sd, "spawn_offset_age32")[2000] for sd in (1, 2, 3)])),
    "s.onset.untrained": (S, "untrained network (update 0), position beyond the view at age 8, two onset replicates",
                          lambda r: rng(_text(r, "onset").query("`update` == 0 and age == 8 and target == 'position'").gain)),
    "s.behaviour.retrace.early": (S, "share of return steps retracing the way out, updates 100-400, per seed (B seeds 1-3)",
                                  lambda r: rng(_behaviour_at(r, "retrace_share", [100, 150, 200, 250, 300, 400]).value)),
    "s.behaviour.retrace.late": (S, "the same at updates 750-1,000", lambda r: rng(
        _behaviour_at(r, "retrace_share", [750, 1000]).value)),
    "s.env.path64.unstr": (S, "8 steps back at 64 within 2-8 tiles, refit across the 20 networks, unstructured maps: "
                              "bin means over seeds", lambda r: rng(_map_bins(
        r, f"{ENV2000}/past_offset_8_age64.csv", "obs_hist8", ["2-4", "4-6", "6-8"], ["u45", "u64"]))),
    "s.env.path64.str": (S, "the same, structured maps", lambda r: rng(_map_bins(
        r, f"{ENV2000}/past_offset_8_age64.csv", "obs_hist8", ["2-4", "4-6", "6-8"], ["B", "s45"]))),
    "s.env.spawn64.unstr": (S, "spawn offset at 64, every bin, unstructured maps", lambda r: rng(_map_bins(
        r, f"{ENV2000}/spawn_offset_age64.csv", "obs", None, ["u45", "u64"]))),
    "s.env.spawn64.str": (S, "the same, structured maps", lambda r: rng(_map_bins(
        r, f"{ENV2000}/spawn_offset_age64.csv", "obs", None, ["B", "s45"]))),
    "s.env.sweep.unstr": (S, "seed 1 at 5,000, density sweep pairs 32-64: 8 steps back at 64 within 2-6 tiles, unstructured",
                          lambda r: rng(_map_bins(r, f"{SWEEP5000}/past_offset_8_age64.csv", "obs_hist8", ["2-4", "4-6"],
                                                  ["u32", "u45", "u64"]))),
    "s.env.sweep.str": (S, "the same, structured", lambda r: rng(_map_bins(
        r, f"{SWEEP5000}/past_offset_8_age64.csv", "obs_hist8", ["2-4", "4-6"], ["s32", "s45", "s64"]))),
    "s.original.trips": (S, "trips per life, Original Easy (mean of two seeds) and Hard (seed 1)", lambda r: [
        float((_original(r, m, "share_returned").n / _original(r, m, "share_returned").n_lives).mean())
        for m in ("orig_easy_h64", "orig_hard_h64")]),
    "s.original.returned": (S, "trips returning to one water, Original Easy, per seed, %", lambda r: rng(
        _original(r, "orig_easy_h64", "share_returned").value, 100)),
    "s.original.p8.32": (S, "8 steps back at 32 beyond 8 views, Original Easy and Hard, seed means", lambda r: [
        float(_csv(r, "probe_cells_2000.csv").query(
            f"map == '{m}' and target == 'past_offset_8' and age == 32 and baseline == 'buffer8'")["mean"].iloc[0])
        for m in ("orig_easy_h64", "orig_hard_h64")]),
    "s.width.512": (S, "spawn offset at 64 beyond the view: the 512-unit BPTT-32 pilot and the 64-unit BPTT-16 pilot "
                       "(same map, width-matched round)", lambda r: [float(_width_matched_spawn64(r, run)) for run in (
        "pilot_m96_struct_h512bptt32_s1", "pilot_m96_struct_bptt16_s1")]),
    "s.width.bptt": (S, "BPTT 8 against 16 on the pilot map: largest gain difference over every code and age",
                     _bptt_max_difference),
    "s.edit5000.released": (S, "seed 1 at 5,000: walk back toward the true position 16 steps after one write, tiles",
                            lambda r: _edit_walk16(r, "confirm_fcf0120/*_s1_position_hold0.csv")),
    "s.edit5000.held": (S, "the same, held for 16 steps", lambda r: _edit_walk16(r, "confirm_fcf0120/*_s1_position_hold16_shard*.csv")),
    "s.edit5000.against": (S, "the immediate move's coefficient on 'against the shift', released and held", lambda r: [
        float(_edit_check(r, p)[1]["against the shift"]) for p in ("confirm_fcf0120/*_s1_position_hold0.csv",
                                                                     "confirm_fcf0120/*_s1_position_hold16_shard*.csv")]),
    "s.edit.hard": (S, "Original Hard, seed 1 at 2,000: walk back 16 steps after one write with its interval", lambda r:
                    _edit_walk16(r, "trained2000_fa99519/mt2_t1_orig_hard*_position_hold0.csv", ("walk", "walk_lo", "walk_hi"))),
    "s.water5000.align": (S, "seed 1 at 5,000: drinking per unit alpha where water and path point apart and where "
                             "collinear, points", lambda r: [100 * _water5000_alignment(r)[k] for k in ("apart", "collinear")]),
    "s.readout.same": (S, "intervention-style c-only read-out against the c-block of the Act 1 probe on the same records: "
                          "largest whitened principal cosine, every seed, age and target", lambda r: rng(
        _readout_consistency(r).query("cmp == 'conly_cX' and k == 0").cos)),
    "s.readout.pooled": (S, "single-age c-only read-outs against the pooled intervention read-out: largest principal cosine",
                         lambda r: rng(_readout_consistency(r).query("cmp == 'saved_conly' and k == 0").cos)),
    "s.path.sated.forward": (S, "sated agents at 2,000, forward progress per move with the trace intact, per seed",
                             lambda r: rng(_act2(r, "b_path").query("need == 'fed' and arm == 'fade_000'").value)),
    "s.turnmodel.auc": (S, "per-step turn model, test AUC per seed", lambda r: rng(_turn_model(r, "test_auc", "all"))),
    "s.turnmodel.free": (S, "turn model, free neighbours per sd", lambda r: rng(_turn_model(r, "coefficient_per_sd", "free_neighbours"))),
    "s.turnmodel.farthest": (S, "turn model, a new farthest point per sd", lambda r: rng(_turn_model(r, "coefficient_per_sd", "new_farthest"))),
    "s.turnmodel.water": (S, "turn model, water level per sd", lambda r: rng(_turn_model(r, "coefficient_per_sd", "water"))),
    "s.pretrain.drank1000": (S, "thirst 12 before the turn at update 1,000: drinking, points per seed", lambda r: rng(
        _csv(r, "figdata/act3/d_training.csv").query("measure == 'drank' and arm == 'treated' and ckp == 1000").minus_noop, 100)),
    "s.gates.water": (S, "gate pre-activation change per spread, water raised from its 10th to 90th percentile, every "
                         "gate and seed", lambda r: rng(_gates(r, "water", "each").vs_sd)),
    "s.gates.food": (S, "the same, food", lambda r: rng(_gates(r, "food", "each").vs_sd)),
    "s.gates.health": (S, "the same, health", lambda r: rng(_gates(r, "hp", "each").vs_sd)),
    "s.gates.move": (S, "share of each gate's effect on h in the move head's directions", lambda r: rng(_gates(r, route="each").in_move)),
    "s.gates.chance": (S, "the same for directions unrelated to the head: mean [band], averaged over seeds", lambda r: [
        float(_gates(r).chance_mean.mean()), float(_gates(r).chance_lo.mean()), float(_gates(r).chance_hi.mean())]),
    "s.gates.all": (S, "all four gates together", lambda r: rng(_gates(r, route="all").in_move)),
    "s.ladder.drank": (S, "thirst written into c of sated agents (2.4 sd, held 16 steps): drinking, seeds 1-5, points",
                       lambda r: list(100 * _body_c_seeds(r, "drank", "sigma_2p4 - sigma_0", "window"))),
    "s.ladder.ate": (S, "the same, eating", lambda r: list(100 * _body_c_seeds(r, "ate", "sigma_2p4 - sigma_0", "window"))),
    "s.ladder.blind": (S, "a blind write of the same size, drinking, points", lambda r: rng(
        _body_c_seeds(r, "drank", "blind - sigma_0", "window"), 100)),
    "s.ladder.heading": (S, "the heading toward water at 8 steps, seeds 1-5", lambda r: list(
        _body_c_seeds(r, "toward_own", "sigma_2p4 - sigma_0", "8"))),
    "s.ladder.h": (S, "thirst written into h, seed 1 at 2,000 and 5,000: largest change in drinking or eating, points",
                   lambda r: [100 * max(abs(_ladder(r, f"mt2_s64_structds_tiles0064_s1_{c}_body_h_thirst.csv", m)[0])
                                        for c in ("002000", "005000") for m in ("drank", "ate"))]),
    "s.ladder5000.heading": (S, "seed 1 at 5,000, thirst in c: heading toward water at 8 with its interval", lambda r: _ladder(
        r, "mt2_s64_structds_tiles0064_s1_005000_body_c_thirst.csv", "toward_own", columns=("value", "ci_low", "ci_high"))),
    "s.ladder5000.drank": (S, "the same, drinking, points", lambda r: [100 * _ladder(
        r, "mt2_s64_structds_tiles0064_s1_005000_body_c_thirst.csv", "drank")[0]]),
    "s.ladder5000.ate": (S, "the same, eating, points", lambda r: [100 * _ladder(
        r, "mt2_s64_structds_tiles0064_s1_005000_body_c_thirst.csv", "ate")[0]]),
    "s.var.thirst12.out16": (S, "seed 1 of both neighbours, thirst 12 before the turn: outward at 16 (equal at one decimal)",
                             lambda r: sorted(set(round(v, 1) for v in _variants(r, NEIGHBOURS_S1, ["water_thirst_lead12"], "outward", 16)))),
    "s.var.satiety.drank": (S, "seed 1 of both neighbours, satiety 4 steps before and 4 after the turn: drinking, points",
                            lambda r: rng(_variants(r, NEIGHBOURS_S1, ["water_satiety_lead4", "water_abort_after4"], "drank", None), 100)),
    "s.mapsB.t12.out16": (S, "B, thirst 12 before the turn: outward at 16, five seeds", lambda r: rng(
        _maps_seeds(r, ["B"], 12, "outward", 16, (1, 2, 3, 4, 5)).minus_noop)),
    "s.mapsN.t12.out16": (S, "seeds 2-5 of both neighbours, thirst 12 before: outward at 16", lambda r: rng(
        _maps_seeds(r, ["s45", "u64"], 12, "outward", 16).minus_noop)),
    "s.mapsN.t12.closer8.s45": (S, "the same on structured 45: closer to home at 8", lambda r: rng(
        _maps_seeds(r, ["s45"], 12, "closer_home", 8).minus_noop)),
    "s.mapsN.t12.closer8.u64": (S, "the same on unstructured 64: farther from home at 8 (magnitudes)", lambda r: rng(
        _maps_seeds(r, ["u64"], 12, "closer_home", 8).minus_noop, absolute=True)),
    "s.mapsN.t4.out16": (S, "seeds 2-5 of both neighbours, thirst 4 before: outward at 16", lambda r: rng(
        _maps_seeds(r, ["s45", "u64"], 4, "outward", 16).minus_noop)),
    "s.mapsN.t4.drank": (S, "the same: drinking, points", lambda r: rng(_maps_seeds(r, ["s45", "u64"], 4, "drank", None).minus_noop, 100)),
    "s.mapsN.satiety.drank": (S, "seeds 2-5 of both neighbours, satiety 4 before: drinking, points", lambda r: rng(
        _satiety_seeds(r, ["s45", "u64"], "drank", None), 100)),
    "s.mapsN.satiety.closer8": (S, "the same: closer to home at 8", lambda r: rng(_satiety_seeds(r, ["s45", "u64"], "closer_home", 8))),
    "s.mapsN.satiety.out16": (S, "the same: outward at 16", lambda r: rng(_satiety_seeds(r, ["s45", "u64"], "outward", 16))),
    "s.mapsB.satiety.out16": (S, "B, satiety 4 before: outward at 16, five seeds", lambda r: rng(
        _satiety_seeds(r, ["B"], "outward", 16, (1, 2, 3, 4, 5)))),
    "s.mapsB.t4.home.count": (S, "B, thirst 4 before: seeds closer to home at 8 with the interval above zero, of five",
                              lambda r: [int((_maps_seeds(r, ["B"], 4, "closer_home", 8, (1, 2, 3, 4, 5)).lo > 0).sum()), 5]),
    "s.mapsB.t4.home": (S, "those seeds' values", lambda r: list(
        _maps_seeds(r, ["B"], 4, "closer_home", 8, (1, 2, 3, 4, 5)).query("lo > 0").minus_noop)),
    "s.mapsB.t4.out16": (S, "B, thirst 4 before: outward at 16, five seeds", lambda r: rng(
        _maps_seeds(r, ["B"], 4, "outward", 16, (1, 2, 3, 4, 5)).minus_noop)),
    "s.mapsB.t4.drank": (S, "B, thirst 4 before: drinking, points", lambda r: rng(
        _maps_seeds(r, ["B"], 4, "drank", None, (1, 2, 3, 4, 5)).minus_noop, 100)),
    "s.param.broken_control": (S, "a probe cell is withheld where the shuffled control errs more than this times the "
                                  "constant predictor (probe_summary.BROKEN_CONTROL_RATIO)",
                               lambda r: [_module("probe_summary").BROKEN_CONTROL_RATIO]),
    "s.param.ladder_dose": (S, "the largest step of the held body ladder, in standard deviations", lambda r: [
        float(_text(r, "body_c").dose.max())]),
    "s.wtrain.slope.1000.s1": (S, "seed 1 at 1,000: drinking per unit alpha with its interval, points", lambda r: [
        100 * float(_wtrain(r, "drank", "slope on alpha", 1000, c).iloc[0]) for c in ("value", "ci_low", "ci_high")]),
    "s.wtrain.scramble.1000.s14": (S, "the scrambled memory at 1,000 on seeds 1 and 4, points (magnitudes)", lambda r: [
        abs(100 * float(_wtrain(r, "drank", "scramble - fade_000", 1000).iloc[i])) for i in (0, 3)]),
    "s.wtrain.blind.max": (S, "the largest blind-write change in drinking over every checkpoint and seed, points (magnitude)",
                           lambda r: [float(_wtrain_blind(r).points.abs().max())]),
    "s.wtrain.blind.rest": (S, "the largest elsewhere", lambda r: [float(_wtrain_blind(r).points.abs().nlargest(2).iloc[1])]),
    "s.wtrain.unedited.200": (S, "unedited drinking at 200, %", lambda r: rng(_wtrain(r, "drank", "fade_000", 200), 100)),
    "s.wtrain.unedited.2000": (S, "unedited drinking at 2,000, %", lambda r: rng(_wtrain(r, "drank", "fade_000", 2000), 100)),
    "s.wtrain.heading.early": (S, "the heading toward the water, unedited, at 200 and 400", lambda r: rng(pd.concat(
        [_wtrain(r, "toward_own", "fade_000", c) for c in (200, 400)]))),
    "s.wtrain.heading.late": (S, "the same at 1,000 and 2,000", lambda r: rng(pd.concat(
        [_wtrain(r, "toward_own", "fade_000", c) for c in (1000, 2000)]))),
    "s.wtrain.heading.slope1000": (S, "the heading per unit alpha at 1,000, points", lambda r: rng(
        _wtrain(r, "toward_own", "slope on alpha", 1000), 100)),
    "s.path.sated.trail0": (S, "sated agents at 2,000: trail re-entry with the trace intact, per seed", lambda r: rng(
        _act2(r, "b_trail").query("need == 'fed' and arm == 'fade_000'").value)),
    "s.path.sated.trail1": (S, "the same with the trace removed", lambda r: rng(
        _act2(r, "b_trail").query("need == 'fed' and arm == 'fade_100'").value)),
    "s.pfade.cosine": (S, "turn home: mean cosine of the decoded and the true offset to the main water, per seed",
                       lambda r: rng(_csv(r, "figdata/prereturn_fade/checks.csv").decoded_cosine)),
    "s.pfade.apart": (S, "turn home: events where water and the 8-step path point apart, %, per seed",
                      lambda r: rng(_csv(r, "figdata/prereturn_fade/checks.csv").water_path_apart, 100)),
    "s.pfade.hungry": (S, "turn home: reached the main water by step 32, fall from intact to removed, hungry, points",
                       lambda r: _pfade_drop(r, "hungry", "slope on alpha")),
    "s.pfade.fed": (S, "the same, sated", lambda r: _pfade_drop(r, "fed", "slope on alpha")),
    "s.pfade.blind.hungry": (S, "the blind write's fall against intact, hungry, points",
                             lambda r: _pfade_drop(r, "hungry", "blind - fade_000")),
    "s.pfade.blind.fed": (S, "the same, sated", lambda r: _pfade_drop(r, "fed", "blind - fade_000")),
    "s.pfade.thirsty": (S, "the fall from intact to removed, thirsty, points", lambda r: _pfade_drop(r, "thirsty", "slope on alpha")),
    "s.pfade.thirsty.seeds": (S, "thirsty seeds whose slope interval lies below zero", lambda r: [
        int((_pfade(r, "thirsty", "slope on alpha", "ci_high") < 0).sum())]),
    "s.pfade.dist.thirsty": (S, "intact thirsty events: Manhattan distance to the main water at the event, tiles, per seed",
                             lambda r: rng(_pfade_trips(r, "distance_event", ["thirsty"]))),
    "s.pfade.dist.others": (S, "the same, hungry and sated", lambda r: rng(_pfade_trips(r, "distance_event", ["hungry", "fed"]))),
    "s.pfade.elsewhere": (S, "intact thirsty events: first drink within 32 steps at other water, %, per seed",
                          lambda r: rng(_pfade_trips(r, "first_drink_elsewhere_32", ["thirsty"]), 100)),
    "s.spawn.far32": (S, "spawn code at 32 where home lies 10+ tiles from spawn, per seed", lambda r: rng(
        _spawn(r, 32, "home_10+").gain)),
    "s.spawn.first32": (S, "spawn code at 32 before the first drink, per seed", lambda r: rng(_spawn(r, 32, "no_home").gain)),
    "s.spawn.far64.positive": (S, "seeds at 64 (home 10+) whose interval lies above 0, of five", lambda r: [
        int((_spawn(r, 64, "home_10+").ci_low > 0).sum()), 5]),
}

# the pre-return over training per seed (d_training): s.pretrain.s<seed>, closer at 8 at 200 / 400 / 1,000 / 2,000
for _s in range(1, 6):
    CLAIMS[f"s.pretrain.s{_s}"] = (S, f"thirst 12 before the turn, closer at 8, seed {_s} at updates 200, 400, 1,000, 2,000",
                                   lambda r, sd=_s: [float(_csv(r, "figdata/act3/d_training.csv").query(
                                       f"measure == 'closer_8' and arm == 'treated' and seed == {sd} and ckp == {c}"
                                   ).minus_noop.iloc[0]) for c in (200, 400, 1000, 2000)])

# the nearest-water fade over training per checkpoint: drinking per unit alpha per seed (seed 1 at 1,000 separately,
# with its interval), the scrambled memory's range and the unedited arm's events, rounded to hundreds as typed
for _c in (200, 400, 1000, 2000):
    CLAIMS[f"s.wtrain.slope.{_c}"] = (S, f"drinking per unit alpha at {_c}, seeds 1-5 (seed 1 left out at 1,000), points",
                                      lambda r, c=_c: list(100 * _wtrain(r, "drank", "slope on alpha", c).iloc[1 if c == 1000 else 0:]))
    CLAIMS[f"s.wtrain.scramble.{_c}"] = (S, f"the scrambled memory against alpha 0 at {_c}, drinking, points (magnitudes)",
                                         lambda r, c=_c: rng(_wtrain(r, "drank", "scramble - fade_000", c), 100, True))
    CLAIMS[f"s.wtrain.events.{_c}"] = (S, f"eligible approaches in the unedited arm at {_c}, rounded to hundreds",
                                       lambda r, c=_c: [round(float(v), -2) for v in rng(_wtrain(r, "drank", "fade_000", c, "events"))])

# the bound beyond 32 views on B (c_bound), quoted per target and age: s.bound.<target>.<age>
for _t, _a in (("past_offset_8", 16), ("past_offset_8", 32), ("past_offset_8", 64), ("past_offset_32", 32),
               ("past_offset_32", 64), ("nearest_water", 16), ("nearest_water", 64)):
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
    "a1.returns": "I.4.c", "a1.efficiency": "I.4.c", "a1.retrace": "I.4.c", "a1.death": "I.4.c",
    "a1.life": "I.4.g", "a1.floor": "I.4.c", "a1.trained.young": "I.1.c",
    "a1.position": "I.1.c", "a1.spawnoff": "I.1.c", "a1.path8.16": "I.1.c", "a1.path32": "I.1.c",
    "a1.path8.buffer": "I.2.a", "a1.path32.fall.buffer32": "I.2.a",
    "a1.path8.view.late": "I.2.d", "a1.position.late": "I.2.d", "a1.spawnoff.late": "I.2.d",
    "a1.home": "I.2.e", "a1.foliage": "I.2.d", "a1.onset": "I.5.d",
    "a1.train.loss": "I.5", "a1.train.peak": "I.5",   # four maps, 17 Oct
    "a1.train.B": "I.5.h", "a1.train16.B": "I.5.h", "a1.train.s45": "I.5.i", "a1.train16.s45": "I.5.i",
    "a1.train.u64": "I.5.g", "a1.train16.u64": "I.5.g", "a1.train.u45": "I.5.j", "a1.train.life": "I.4.g",
    "a1.train.death": "I.5.e", "a1.train.roam": "I.5.e", "a1.train.routine": "I.5.e", "a1.train.unstr": "I.5.g",
    "a1.env": "I.1.h", "a1.spec": "I.2.d", "a1.width": "L2.3.a", "a1.original": "L2.6", "a1.rw": "I.4.c",
    "a2.edit.placebo16": "II.3.e", "a3.pre.fold": "III.1.g", "a3.maps.satiety": "III.1.h", "a3.gates": "III.5.d",
    "a3.cwrite": "III.5.c",
    "a2.path": "II.1.d", "a2.rot": "II.1.e", "a2.path.share.training": "L2.5.b", "a2.path.momentum": "L2.5.b",
    "a2.maps": "II.6", "a2.edit": "II.3.e",
    "a2.home": "II.2.f", "a2.home.unedited.hungry_fed": "II.2.g", "a2.home.slope.hungry": "II.2.g",
    "a2.home.slope.fed": "II.2.g", "a2.nearest": "II.2.e",
    "a3.obs": "III.2.d", "a3.pre": "III.1.g", "a3.arrive": "III.1.g", "a3.arrival": "III.1.h", "a3.body": "III.5", "a3.pre.train": "L2.5.b", "a3.maps": "III.1.h",
    "a3.hunger.outward16": "III.2.d", "a3.hunger.s1": "III.1.e", "a3.retention": "R.11",
    "s.samples": "INF.11", "s.phase": "II.1.d", "s.sweep": "I.2.b", "s.mlp": "R.1", "s.bound": "I.2.a",
    "s.spec": "I.2.d", "s.spawn": "I.3", "s.return": "I.4.e", "s.turn": "I.4.e",
    "s.refit": "I.5.a", "s.trainlen": "R.2", "s.bins": "I.5.a", "s.sbig": "I.5.a", "s.u64": "I.5.g", "s.onset": "I.5.d", "s.env": "I.1.g", "s.env.sweep": "L2.1", "s.original": "L2.6",
    "s.width": "L2.4", "s.width.512": "L2.3",
    "s.edit5000": "II.3.b", "s.edit.hard": "II.3.c", "s.water5000": "II.2.b", "s.readout": "R.13", "s.path": "II.1.d",
    "s.turnmodel": "III.4.b", "s.pretrain": "L2.5.b", "s.gates": "III.5.d", "s.ladder": "III.5.c", "s.ladder5000": "III.5.b",
    "s.var": "III.1.c", "s.param.broken_control": "I.1.d", "s.param.ladder_dose": "III.5.c", "s.wtrain": "L2.5.b", "s.mapsB": "III.1.h", "s.mapsN": "III.1.h",
    "s.behaviour": "I.5.e", "s.pfade": "II.2.h",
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
