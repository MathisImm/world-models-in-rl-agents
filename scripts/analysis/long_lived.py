"""Long-lived agents at matched ages: what, measured up to a landmark age A, predicts surviving to A + H?

    long_lived.py --episodes-root <dir> --out-dir <dir> --landmarks 50,100,200,400 --horizon 200 \
        <run>:<ckp>:<label> [...] [--any-drink] [--tag sparse] [--boot 300] [--seed 0]

Collections are read from <episodes-root>/<run>_<ckp, 6 digits>/pool. Lives enter at every landmark age A they reach
with at least H steps of collection horizon left; by default only lives that have drunk by A (--any-drink keeps the
others, with drink-based predictors missing and drank_by_A as a predictor). Per predictor, a logistic regression of
survival to A + H on the standardised predictor with the water, food and health levels at A as covariates (a full
bar predicts the next steps trivially); coefficient in log-odds per SD with a 95 % interval from resampling episodes.

Predictors: drank_by_A, first_drink, drink_bouts, sources (distinct water cells drunk from), home_share (bouts at the
home water, rlmt_repro.drink_sites), foliage_cells eaten, trip_return_share (completed trips from the home water that
returned, probing/behaviour.excursions), stay, straight_pre (net displacement over 16 steps / 16 before the first
drink), and two representation measures on the sampled record of the life closest to A (age in [A/2, A]):
position_error and home_error, cross-fitted ridge decoding errors from c relative to the spread of the target.

Survival is censored by the collection horizon, which is why A + H must fit inside it. Sparse maps need landmarks
scaled to their short lives (m96 unstructured 24 / sbig_long: median life 34 / 43 steps).
"""
import argparse
import os

import numpy as np
import pandas as pd

from rlmt_repro.drink_sites import DrinkMemory
from rlmt_repro.probing.behaviour import excursions
from rlmt_repro.probing.episode_data import load_records
from rlmt_repro.probing.linear_readout import fit_ridge
from rlmt_repro.probing.memory_probes import drink_site_targets

PREDICTORS = ("drank_by_A", "first_drink", "drink_bouts", "sources", "home_share", "foliage_cells",
              "trip_return_share", "stay", "straight_pre", "position_error", "home_error")
WINDOW = 16


def crossfit_error(x, y, ok, split):
    """Per-record Euclidean error of a ridge read-out predicted out of fold (fit on train, predict validation and
    test; fit on test, predict train; validation selects the strength); NaN where not ok."""
    err = np.full(len(y), np.nan)
    idx = {k: np.flatnonzero((split == k) & ok) for k in ("train", "validation", "test")}
    if min(len(v) for v in idx.values()) == 0:
        raise ValueError("every split needs records for the cross-fitted read-out")
    for fit_on, predict in (("train", ("validation", "test")), ("test", ("train",))):
        w, b, _ = fit_ridge(x, y, {"train": idx[fit_on], "validation": idx["validation"]})
        for k in predict:
            i = idx[k]
            err[i] = np.linalg.norm(x[i] @ w + b - y[i], axis=1)
    return err


def logit_fit(X, y, iters=50):
    """Logistic regression by Newton steps (tiny ridge on the Hessian); returns the coefficients."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def straightness(traj, lo, hi):
    """Mean net Manhattan displacement over WINDOW steps divided by WINDOW, windows starting every 4 ages in
    [lo, hi - WINDOW]; NaN without a full window."""
    values = [np.abs(traj[t + WINDOW] - traj[t]).sum() / WINDOW for t in range(lo, hi - WINDOW + 1, 4)]
    return float(np.mean(values)) if values else float("nan")


def life_rows(records, label, landmarks, horizon, any_drink):
    """One row per (life, landmark) with survival, vitals at A and every predictor."""
    x = records.inputs["c"].astype(np.float64)
    split = np.asarray(records.meta["split"])
    pos = np.stack([records.meta["row"], records.meta["col"]], 1).astype(float)
    pos_err = crossfit_error(x, pos, np.ones(len(pos), bool), split)
    pos_err /= np.mean(np.linalg.norm(pos - pos.mean(0), axis=1))
    home_y, home_ok = drink_site_targets(records)["home_water"]
    home_err = crossfit_error(x, home_y.astype(float), home_ok, split)
    home_err /= np.mean(np.linalg.norm(home_y[home_ok] - home_y[home_ok].mean(0), axis=1))
    collection_end = max(len(t) for t in records.trajectories.values()) - 1
    record_of = {}
    for i, (e, a, age) in enumerate(zip(records.meta["episode"], records.meta["agent"], records.meta["age"])):
        record_of.setdefault((int(e), int(a)), []).append((int(age), i))
    rows = []
    for (e, a), traj in records.trajectories.items():
        traj = traj.astype(np.int64)
        T = len(traj) - 1
        vit = records.vitals[(e, a)].astype(int)
        tiles = records.tiles[e]
        water = {(int(r), int(c)) for r, c in np.argwhere(tiles == 1)}
        rises = np.flatnonzero(np.diff(vit[:, 2]) > 0) + 1
        eats = np.flatnonzero(np.diff(vit[:, 1]) > 0) + 1
        for A in landmarks:
            drank = len(rises) > 0 and rises[0] <= A
            if T < A or A + horizon > collection_end or (not drank and not any_drink):
                continue
            steps = np.abs(np.diff(traj[:A + 1], axis=0)).sum(1)
            recs = [(age, i) for age, i in record_of.get((e, a), []) if A // 2 <= age <= A]
            rec = max(recs)[1] if recs else None
            row = {"pilot": label, "episode": e, "agent": a, "A": A, "survives": int(T >= A + horizon),
                   "water_A": vit[A, 2], "food_A": vit[A, 1], "hp_A": vit[A, 0], "drank_by_A": int(drank),
                   "foliage_cells": len({tuple(traj[u - 1]) for u in eats if u <= A}),
                   "stay": float((steps == 0).mean()),
                   "position_error": pos_err[rec] if rec is not None else np.nan,
                   "first_drink": np.nan, "drink_bouts": 0, "sources": 0, "home_share": np.nan,
                   "trip_return_share": np.nan, "home_error": np.nan,
                   "straight_pre": straightness(traj, 0, A)}
            if drank:
                memory = DrinkMemory()
                for u in rises[rises <= A]:
                    memory.drink(int(u), traj[u - 1], water)
                bouts = sum(v[0] for v in memory.bouts.values())
                trips, _ = excursions(traj[:A + 1], vit[:A + 1], tiles, 4, 2, 10 ** 6)
                done = [t for t in trips if t["outcome"] != "ended"]
                row.update(first_drink=int(rises[0]), drink_bouts=bouts, sources=len(memory.bouts),
                           home_share=memory.home()[1] / bouts,
                           trip_return_share=np.mean([t["outcome"] == "returned" for t in done]) if done else np.nan,
                           straight_pre=straightness(traj, 0, int(rises[0])),
                           home_error=home_err[rec] if rec is not None else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def fit_predictors(df, rng, boot):
    """Log-odds per SD for every predictor at every landmark, with vitals as covariates and episode resampling."""
    out = []
    for A, g in df.groupby("A"):
        base = {"pilot": g.pilot.iloc[0], "A": A, "lives": len(g), "survive_rate": g.survives.mean()}
        for name in PREDICTORS:
            sub = g.dropna(subset=[name])
            if len(sub) < 100 or sub.survives.nunique() < 2 or sub[name].std() == 0:
                continue
            mean, sd = sub[name].mean(), sub[name].std()
            covs = {c: (sub[c].mean(), sub[c].std() or 1.0) for c in ("water_A", "food_A", "hp_A")}

            def fit(s):
                X = np.column_stack([np.ones(len(s)), (s[name] - mean) / sd]
                                    + [(s[c] - m) / v for c, (m, v) in covs.items()])
                return logit_fit(X, s.survives.to_numpy(float))[1]

            episodes = sub.episode.unique()
            by_episode = {ep: sub[sub.episode == ep] for ep in episodes}
            boots = [fit(pd.concat([by_episode[p] for p in rng.choice(episodes, len(episodes))])) for _ in range(boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out.append({**base, "predictor": name, "n": len(sub), "logodds_per_sd": fit(sub), "ci_low": lo,
                        "ci_high": hi, "mean_survivors": sub[sub.survives == 1][name].mean(),
                        "mean_others": sub[sub.survives == 0][name].mean()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pilots", nargs="+", help="<run>:<ckp>:<label>")
    ap.add_argument("--episodes-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--any-drink", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    landmarks = tuple(int(v) for v in args.landmarks.split(",") if v)
    tag = f"_{args.tag}" if args.tag else ""
    summary_path = os.path.join(args.out_dir, f"longlived_summary{tag}.csv")
    if os.path.exists(summary_path):
        raise SystemExit(f"{summary_path} exists; choose another --tag or --out-dir")
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for spec in args.pilots:
        run, ckp, label = spec.split(":")
        records = load_records(os.path.join(args.episodes_root, f"{run}_{int(ckp):06d}", "pool"), "sampled", 0)
        df = life_rows(records, label, landmarks, args.horizon, args.any_drink)
        if df.empty:
            print(f"{label}: no lives reach a landmark with {args.horizon} steps of horizon left", flush=True)
            continue
        df.to_csv(os.path.join(args.out_dir, f"longlived_{label}{tag}.csv"), index=False)
        rows += fit_predictors(df, rng, args.boot)
        print(f"{label} done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(summary_path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
