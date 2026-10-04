"""Summarise memory-probe targets and the behavioural check for one probe root.

    summarise_memory_targets.py <root>

<root>/memory/<run>_<group>_split<k>/results.csv   memory_probes outputs (nearest, own history, next view, food age)
<root>/behaviour/<run>_h8*.csv                     behaviour outputs (single design; crossed designs are handled by
                                                   summarise_crossed_behaviour.py)
Prints one table per target: every input side by side, with the constant predictor and the strata that matter.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
root = sys.argv[1]
INPUTS = ["c", "h", "obs_hist8", "obs_hist4", "obs_hist2", "obs", "enc_obs", "tile_obs", "clock", "agent_position", "none"]
ORDER = ["chain_job_273", "chain_job_271", "chain_job_310", "chain_job_313", "chain_job_5600"]

paths = [p for p in glob.glob(f"{root}/memory/*/results.csv") if os.path.getsize(p) > 200]
df = pd.concat([pd.read_csv(p) for p in paths]) if paths else None


def pivot(target, metric, strata):
    d = df[(df.target == target) & (df.metric == metric) & (df.stratum.isin(strata))]
    t = d.groupby(["run", "stratum", "input"]).value.mean().unstack("input")
    t = t[[c for c in INPUTS if c in t.columns]]
    return t.reindex([(r, s) for r in ORDER for s in strata if (r, s) in t.index])


def show(title, t, digits):
    print(f"\n== {title}\n{t.round(digits).to_string()}")


if df is not None:
    for target in ("nearest_water", "nearest_foliage"):
        strata = ["all", "level_low", "level_mid", "level_high"]
        t = pivot(target, "distance_error_tiles", strata)
        t["const"] = pivot(target, "constant_predictor_distance_error", strata)["c"]
        t["c-hist8"] = t["c"] - t["obs_hist8"]
        show(f"{target}: mean distance error (tiles), by the agent's level of that resource", t, 2)
        show(f"{target}: direction within 45 deg", pivot(target, "direction_within_45deg", ["all"]), 3)
    for target in ("since_food", "since_water"):
        strata = ["all", "ate_or_drank_before", "since_spawn"]
        t = pivot(target, "mae_steps", strata)
        t["const"] = pivot(target, "constant_predictor_mae_steps", strata)["c"]
        show(f"{target}: MAE (steps)", t, 2)
    for target in ("eat_within_8", "drink_within_8", "die_within_8"):
        t = pivot(target, "balanced_accuracy", ["all"])
        t["pos_rate"] = pivot(target, "positive_rate", ["all"])["c"]
        show(f"{target}: balanced accuracy", t, 3)
    show("next_view: balanced accuracy (4 classes, chance 0.25)",
         pivot("next_view", "balanced_accuracy", ["all", "stays_in_view", "enters_seen_before", "enters_never_seen"]), 3)
    show("food_age_patch: balanced accuracy (4 bins, chance 0.25)",
         pivot("food_age_patch", "balanced_accuracy", ["all", "in_view", "recency_1", "recency_4-8", "never_seen"]), 3)
    show("layout_patch: balanced accuracy (3 classes, chance 1/3)",
         pivot("layout_patch", "balanced_accuracy",
               ["in_view", "recency_1", "recency_2-3", "recency_4-8", "recency_9-32", "recency_33-", "never_seen"]), 3)
    print("\n== n_test (input c)\n", df[df.input == "c"].groupby(["run", "target"]).n_test.max().unstack().to_string())

beh = [p for p in glob.glob(f"{root}/behaviour/*.csv") if "crossed" not in os.path.basename(p)]
if beh:
    b = pd.concat([pd.read_csv(p) for p in beh])
    b = b[b.metric.isin(["got_closer", "distance_change"]) & b.target.isin(["remembered", "never_seen"])]
    index = ["resource", "run", "need", "target_recency"] + (["target_distance"] if "target_distance" in b else [])
    t = b.pivot_table(index=index, columns=["metric", "target"], values="value").round(3)
    t["n_states"] = b[(b.metric == "got_closer") & (b.target == "remembered")].set_index(index).n_states
    print("\n== behaviour (single design): approach to the nearest remembered vs never-seen cell\n", t.to_string())
