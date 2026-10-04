"""Summaries of batch 3: tile-type probe with loss selection (tile_loss/), nearest-resource specificity and increments
(nearest_spec/), path memory (path_memory/). Usage: batch3_summary.py <root with the three directories>"""
import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 500)
root = sys.argv[1]
ORDER = ["273", "271", "310", "313", "5600"]


def load(sub):
    paths = [p for p in glob.glob(f"{root}/{sub}/*/results.csv") if os.path.getsize(p) > 200]
    if not paths:
        return None
    df = pd.concat([pd.read_csv(p) for p in paths])
    df["run"] = df.run.str.replace("chain_job_", "")
    print(f"{sub}: splits per run {df.groupby('run').split_seed.unique().to_dict()}")
    return df


def ordered(t, strata=None):
    t = t.reset_index()
    t["run"] = pd.Categorical(t.run, ORDER, ordered=True)
    keys = ["run"]
    if strata is not None:
        t["stratum"] = pd.Categorical(t.stratum, strata, ordered=True)
        keys.append("stratum")
    return t.sort_values(keys).set_index(keys)


def increments(v, pairs):
    """Mean and SD over splits of real minus shuffled state for (label, real, shuffled) input pairs."""
    out = {}
    for label, real, shuffled in pairs:
        if real in v and shuffled in v:
            diff = (v[real] - v[shuffled]).groupby(level=[0, 1])
            out[f"{label}_mean"], out[f"{label}_sd"] = diff.mean(), diff.std()
    return pd.DataFrame(out)


tile = load("tile_loss")
if tile is not None:
    strata = ["in_view", "recency_1", "recency_2-3", "recency_4-8", "recency_9-32", "recency_33-"]
    d = tile[(tile.metric == "balanced_accuracy") & tile.stratum.isin(strata)]
    v = d.pivot_table(index=["run", "stratum", "split_seed"], columns="input", values="value")
    show = ["c", "obs", "obs_hist8", "obs_hist8_path8", "obs_hist8_path32", "c+obs_hist8_path32",
            "c_shuffled+obs_hist8_path32", "path32", "view_position", "none"]
    mean = v[[c for c in show if c in v]].groupby(level=[0, 1]).mean()
    inc = increments(v, [("c_adds_to_buffer_path", "c+obs_hist8_path32", "c_shuffled+obs_hist8_path32")])
    print("\n== tile type (egocentric, balanced queries, loss selection): balanced accuracy; increment = c+X minus shuffled c+X")
    print(ordered(mean.join(inc), strata).round(3).to_string())
    steps = tile[(tile.metric == "balanced_accuracy") & (tile.stratum == "in_view")].copy()
    steps["step"] = steps.selected.str.extract(r"step=(\d+)").astype(int)
    print("\nselected MLP steps (median over splits)")
    print(ordered(steps.pivot_table(index="run", columns="input", values="step", aggfunc="median")).to_string())

near = load("nearest_spec")
if near is not None:
    strata = ["all", "target_seen_1-8", "target_seen_9-32", "walked_away", "not_walked_away",
              "target_seen_9+_walked_away", "target_seen_9+_not_walked_away"]
    pairs = [("c_adds_to_path", "c+path32", "c_shuffled+path32"),
             ("c_adds_to_path_vitals", "c+path32_vitals", "c_shuffled+path32_vitals")]
    show = ["c", "obs_hist8", "obs_hist8_path8", "path32", "c+path32", "c_shuffled+path32", "path32_vitals",
            "c+path32_vitals", "c_shuffled+path32_vitals", "none"]
    for target in ("nearest_water", "nearest_foliage"):
        d = near[(near.target == target) & (near.metric == "distance_error_tiles") & near.stratum.isin(strata)]
        v = d.pivot_table(index=["run", "stratum", "split_seed"], columns="input", values="value")
        mean = v[[c for c in show if c in v]].groupby(level=[0, 1]).mean()
        print(f"\n== {target}: distance error (tiles); increment = c+X minus shuffled c+X (negative = c adds information)")
        print(ordered(mean.join(increments(v, pairs)), strata).round(2).to_string())
        s = near[(near.target == target) & (near.metric == "closer_to_target_than_other_resource")]
        sv = s.pivot_table(index=["run", "stratum", "split_seed"], columns="input", values="value")
        ch = s[s.input == "c"].groupby(["run", "stratum"]).chance.mean().rename("chance")
        n = s[s.input == "c"].groupby(["run", "stratum"]).n.mean().rename("n")
        sm = sv[[c for c in show if c in sv]].groupby(level=[0, 1]).mean().join(ch).join(n)
        print(f"\n== {target}: share of predictions nearer to the own resource than to the other (opposite directions)")
        print(ordered(sm, ["opposite_directions", "opposite_directions_target_seen_9+"]).round(3).to_string())

past = load("path_memory")
if past is not None:
    inputs = ["c", "h", "obs_hist8", "obs", "enc_obs", "clock", "none"]
    err = past[(past.metric == "distance_error_tiles") & (past.stratum == "all")]
    const = past[(past.metric == "constant_predictor_distance_error") & (past.input == "c")]
    dist = past[(past.metric == "target_distance_tiles") & (past.input == "c")]
    e = err.pivot_table(index=["run", "target"], columns="input", values="value")
    e = e[[c for c in inputs if c in e]]
    e["constant"] = const.groupby(["run", "target"]).value.mean()
    e["mean_distance"] = dist.groupby(["run", "target"]).value.mean()
    e["skill_c"] = 1 - e["c"] / e["constant"]
    e["skill_obs_hist8"] = 1 - e["obs_hist8"] / e["constant"]
    e = e.reset_index()
    e["k"] = e.target.str.extract(r"(\d+)$").astype(int)
    e["run"] = pd.Categorical(e.run, ORDER, ordered=True)
    print("\n== path memory: error (tiles) of the displacement to the position k steps earlier; skill = 1 - error / constant")
    print(e.sort_values(["run", "k"]).drop(columns="target").set_index(["run", "k"]).round(2).to_string())
    direction = past[(past.metric == "direction_within_45deg") & (past.stratum == "displaced")]
    dv = direction.pivot_table(index=["run", "target"], columns="input", values="value").reset_index()
    dv["k"] = dv.target.str.extract(r"(\d+)$").astype(int)
    dv["run"] = pd.Categorical(dv.run, ORDER, ordered=True)
    print("\n== path memory: direction within 45 degrees (displaced records; chance 0.25)")
    print(dv.sort_values(["run", "k"]).drop(columns="target").set_index(["run", "k"])[[c for c in inputs if c in dv]].round(3).to_string())
