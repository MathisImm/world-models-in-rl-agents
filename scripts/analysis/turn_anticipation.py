"""Does the state announce the turn home before it happens, beyond what the path, the body and the view announce?

    turn_anticipation.py --episodes-dir <pool> --trips <..._excursions_trips.csv> --config-path <cfg>
                         --inputs cov,c+cov,c_shuffled+cov,c+path32_vitals,c_shuffled+path32_vitals,...
                         --horizons 1,2,4,8 --split-seed 0 --draws 200 --seed 0 --out-dir <dir>

Follows return_direction.py (Stage 0 of design-main-water.html), which found a state that tells the way out of a trip
from the way back, but switches on at the apex: a record of having turned, or a decision to turn? Two analyses, on
returned trips only (the apex is the farthest point, after which the agent goes back to its main water):

  1. Anticipation probe. On outbound sampled states (start < age < apex): does the agent reach its apex within k
     steps? Ridge on 0/1 (the primary probe), L2 chosen on validation AUC, scored once on test maps: AUC pooled and
     within cells of distance to the main water, water level, age and heading (return_direction's cells), with
     episode-bootstrap intervals. Every "beyond X" is the concatenated contrast c+X against c_shuffled+X, paired on
     the same bootstrap draws. X: the behavioural covariates of analysis 2 (cov), the 32-step path with the food and
     water history (path32_vitals), the 8-frame buffer (obs_hist8), the frame (obs).
  2. A turn model from behaviour alone. Every outbound step of every returned trip in the pool (trajectories, vitals
     and the map; no states): a discrete-time hazard of turning now (age == apex) by logistic regression on
     standardised covariates - water, food, Manhattan distance to the main water, whether this is a new farthest
     point, time out, age, water and foliage cells in view, passable neighbours, cells moved in the last 4 steps.
     Fitted on train maps; test AUC with an interval; coefficients per standard deviation. The same covariates,
     taken at the sampled states, are the input `cov` of analysis 1.

Writes results.csv. An effect only at k = 1 is the action being formed; one at k = 4-8 beyond cov and path32_vitals
is a state that precedes the turn.
"""
import argparse
import importlib.util
import os
import pathlib

import numpy as np
import pandas as pd
import yaml

from rlmt_repro.probing import analytic_probes as analytic
from rlmt_repro.probing.episode_data import load_records, shuffled_state
from rlmt_repro.probing.episode_probes import code_version, probe_input
from rlmt_repro.grid_paths import passable

_spec = importlib.util.spec_from_file_location("rd", pathlib.Path(__file__).resolve().parent / "return_direction.py")
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)

WATER, FOLIAGE, VIEW = 1, 4, 1
COVARIATES = ("water", "food", "distance", "new_farthest", "time_out", "age", "water_in_view", "foliage_in_view",
              "free_neighbours", "moved_last4")
QUERY_DIM = 16   # only for inputs that encode a position; none of the inputs here do


def step_covariates(traj, vitals, start, age, main, water_cells, foliage_cells, free):
    """The behavioural covariates of one outbound step, all observable by the agent or its own history."""
    pos = traj[age]
    dist = int(np.abs(pos - main).sum())
    so_far = np.abs(traj[start:age] - main).sum(1).max() if age > start else 0
    near = lambda cells: int(((np.abs(cells - pos) <= VIEW).all(1)).sum()) if len(cells) else 0
    r, c = int(pos[0]), int(pos[1])
    free_n = sum(1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                 if 0 <= r + dr < free.shape[0] and 0 <= c + dc < free.shape[1] and free[r + dr, c + dc])
    window = traj[max(age - 4, 0):age + 1]
    return {"water": float(vitals[age, 2]), "food": float(vitals[age, 1]), "distance": dist,
            "new_farthest": float(dist > so_far), "time_out": age - start, "age": age,
            "water_in_view": near(water_cells), "foliage_in_view": near(foliage_cells), "free_neighbours": free_n,
            "moved_last4": int(np.any(window[1:] != window[:-1], axis=1).sum())}


def turn_steps(records, trips):
    """Every outbound step (start < age <= apex) of every returned trip: covariates, event (age == apex), split."""
    rows = []
    cache = {}
    for t in trips[trips.outcome == "returned"].itertuples():
        e, a = int(t.episode), int(t.agent)
        if (e, a) not in records.trajectories:
            continue
        if e not in cache:
            tiles = records.tiles[e]
            cache[e] = (np.argwhere(tiles == WATER), np.argwhere(tiles == FOLIAGE), passable(tiles))
        water, foliage, free = cache[e]
        traj = records.trajectories[(e, a)].astype(np.int64)
        vitals = records.vitals[(e, a)]
        main = np.array([int(t.home_row), int(t.home_col)])
        for age in range(int(t.start) + 1, int(t.apex) + 1):
            row = step_covariates(traj, vitals, int(t.start), age, main, water, foliage, free)
            row.update(episode=e, event=int(age == int(t.apex)))
            rows.append(row)
    return pd.DataFrame(rows)


def standardise(x, train):
    mean, std = x[train].mean(0), x[train].std(0)
    std[std == 0] = 1.0
    return (x - mean) / std


def logistic(x, y, l2=1e-4, iterations=50):
    """Newton's method for an L2-penalised logistic regression with an intercept (first column of the design)."""
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    penalty = l2 * len(x) * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-design @ beta))
        grad = design.T @ (p - y) + penalty @ beta
        hess = (design * (p * (1 - p))[:, None]).T @ design + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--trips", required=True)
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--inputs", required=True, help="comma-separated: cov, recorded inputs, or state+X combinations")
    ap.add_argument("--horizons", required=True, help="comma-separated k: does the apex come within k steps")
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--draws", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if os.path.exists(os.path.join(args.out_dir, "results.csv")):
        raise SystemExit(f"{args.out_dir} already holds results; choose a new --out-dir")
    rng = np.random.default_rng(args.seed)
    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    records = load_records(args.episodes_dir, "sampled", args.split_seed)
    if records.vitals is None:
        raise SystemExit(f"{args.episodes_dir}: no vitals")
    trips = pd.read_csv(args.trips)
    pool = os.path.basename(os.path.dirname(os.path.normpath(args.episodes_dir)))
    rows = []

    def put(analysis, name, stratum, value, lo=np.nan, hi=np.nan, n=np.nan):
        rows.append({"pool": pool, "analysis": analysis, "name": name, "stratum": stratum, "value": value,
                     "ci_low": lo, "ci_high": hi, "n": n})

    # 2. the turn model, from behaviour alone
    steps = turn_steps(records, trips)
    split_of_episode = dict(zip(records.meta["episode"], records.meta["split"]))
    steps["split"] = steps.episode.map(split_of_episode)
    if steps.split.isna().any():
        raise SystemExit("a trip's episode has no sampled record, so it has no split")
    x = standardise(steps[list(COVARIATES)].to_numpy(float), (steps.split == "train").to_numpy())
    train, test = (steps.split == "train").to_numpy(), (steps.split == "test").to_numpy()
    beta = logistic(x[train], steps.event.to_numpy(float)[train])
    for name, b in zip(("intercept",) + COVARIATES, beta):
        put("turn_model", "coefficient_per_sd", name, float(b), n=int(train.sum()))
    score = np.column_stack([np.ones(len(x)), x]) @ beta
    weights = rd.episode_weights(steps.episode.to_numpy()[test], rng, args.draws)
    put("turn_model", "test_auc", "all", *rd.with_interval(
        lambda w: rd.weighted_auc(score[test], steps.event.to_numpy()[test], w), weights), n=int(test.sum()))
    put("turn_model", "events", "train", int(steps.event[train].sum()), n=int(train.sum()))

    # 1. the anticipation probe, on outbound sampled states
    d = rd.label_trip_states(records, trips, "distance_water_age_heading")
    d = d[d.leg == 0].reset_index(drop=True)
    idx = d.record.to_numpy()
    cov = np.zeros((len(records.meta["age"]), len(COVARIATES)))
    water_of, cache = {}, {}
    for r in d.itertuples():
        e, a = int(r.episode), int(records.meta["agent"][r.record])
        if e not in cache:
            tiles = records.tiles[e]
            cache[e] = (np.argwhere(tiles == WATER), np.argwhere(tiles == FOLIAGE), passable(tiles))
        water, foliage, free = cache[e]
        start = int(r.age) - int(r.since_start)
        cov[r.record] = [step_covariates(records.trajectories[(e, a)].astype(np.int64), records.vitals[(e, a)],
                                         start, int(r.age), np.array([r.main_r, r.main_c]), water, foliage,
                                         free)[k] for k in COVARIATES]
    sub_split = d.split.to_numpy()
    splits = {k: np.flatnonzero(sub_split == k) for k in ("train", "validation", "test")}
    if any(len(v) == 0 for v in splits.values()):
        raise SystemExit("an empty split among the outbound states")
    cells_te = [d.cell[i] for i in splits["test"]]
    episodes_te = d.episode.to_numpy()[splits["test"]]
    weights = rd.episode_weights(episodes_te, rng, args.draws)

    shuffled_c = shuffled_state(records, "c")

    def features(name):
        """Inputs joined along the feature axis: cov, c_shuffled, or any recorded/history input."""
        blocks = []
        for part in name.split("+"):
            if part == "cov":
                blocks.append(cov[idx])
            elif part == "c_shuffled":
                blocks.append(shuffled_c[idx])
            else:
                blocks.append(probe_input(records, part, env["map_size"], env["map_center"], QUERY_DIM)[idx])
        return np.concatenate(blocks, 1).astype(np.float64)

    tau = d.tau.to_numpy()
    preds = {}
    for k in (int(v) for v in args.horizons.split(",")):
        y = (-tau <= k).astype(np.float64)
        put("anticipation", f"positive_rate_k{k}", "test", float(y[splits["test"]].mean()), n=len(splits["test"]))
        for name in args.inputs.split(","):
            space = analytic.FeatureSpace(features(name), splits, "cpu")
            auc = lambda p, yv: rd.weighted_auc(p[:, 0], yv[:, 0], np.ones(len(yv)))
            pred, (val_auc, lam) = analytic.fit_dense(space, y[:, None], splits, auc)
            p_te, y_te = pred[:, 0], y[splits["test"]].astype(int)
            preds[(k, name)] = p_te
            put("anticipation", f"{name}_k{k}", "pooled", *rd.with_interval(
                lambda w: rd.weighted_auc(p_te, y_te, w), weights), n=len(y_te))
            put("anticipation", f"{name}_k{k}", "matched_cells", *rd.with_interval(
                lambda w: rd.cell_auc(p_te, y_te, cells_te, w), weights), n=len(y_te))
        for name in args.inputs.split(","):
            if name.startswith("c+") and (k, "c_shuffled+" + name[2:]) in preds:
                with_c, with_shuffled = preds[(k, name)], preds[(k, "c_shuffled+" + name[2:])]
                y_te = y[splits["test"]].astype(int)
                put("anticipation", f"gain_{name[2:]}_k{k}", "matched_cells", *rd.with_interval(
                    lambda w: rd.cell_auc(with_c, y_te, cells_te, w) - rd.cell_auc(with_shuffled, y_te, cells_te, w),
                    weights), n=len(y_te))

    os.makedirs(args.out_dir, exist_ok=True)
    out = pd.DataFrame(rows).assign(code_version=code_version())
    out.to_csv(os.path.join(args.out_dir, "results.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print(out.drop(columns=["pool", "code_version"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
