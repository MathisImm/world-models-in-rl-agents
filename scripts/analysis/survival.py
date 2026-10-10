"""How long agents live: survival from spawn to death in recorded episodes, per run and checkpoint.

    survival.py --pool <pool dir> [--pool ...] --out-csv <csv> [--ages 8,16,32,64,128] [--draws 500] [--seed 0]

Every recorded episode (episodes-v3: episode_*.pt in a pool directory) stores each agent's death tick and whether it
was still alive when the episode ended (censored, at the episode's last tick). Agents spawn at tick 0, so a life lasts
its death tick; a censored life lasts at least the episode's length (its trajectory holds ticks or ticks + 1 positions,
the last one the final state). Survival is estimated with the Kaplan-Meier
product-limit estimator, so censored lives count as long as they are seen, and is reported per pool as:

  * lives, episodes and the share of lives censored;
  * the median life (the first age at which survival falls to one half; empty when it never does);
  * the share still alive at each of --ages (the probe ages and beyond);
  * the mean life restricted to the longest episode (restricted mean survival time);

with 95 % intervals from resampling whole episodes (--draws). The run and checkpoint come from the pool's directory
name (<run>_<6-digit update>/pool). A life whose stored trajectory disagrees with its death tick, or an episode without
the fields, stops the script (2026-10-09; asked for to report how long the agents of each network live).
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import torch


def lives(path):
    """(durations, censored) of every agent in one episode file."""
    ep = torch.load(path, weights_only=True)
    if "meta" not in ep or "agents" not in ep or "ticks" not in ep["meta"]:
        raise SystemExit(f"{path}: not an episodes-v3 file (meta.ticks and agents needed)")
    ticks = int(ep["meta"]["ticks"])
    dur, cen = [], []
    for aid, a in ep["agents"].items():
        if "death_tick" not in a or "censored" not in a or "trajectory" not in a:
            raise SystemExit(f"{path}: agent {aid} lacks death_tick, censored or trajectory")
        censored = bool(a["censored"])
        n = len(a["trajectory"])
        if not censored:
            d = int(a["death_tick"])
            if n != d:
                raise SystemExit(f"{path}: agent {aid} died at tick {d} but its trajectory has {n} steps")
        else:   # alive through the episode's last tick; the trajectory may also hold the final position
            d = ticks
            if n not in (ticks, ticks + 1):
                raise SystemExit(f"{path}: censored agent {aid} has {n} positions in an episode of {ticks} ticks")
        dur.append(d)
        cen.append(censored)
    return np.array(dur, int), np.array(cen, bool)


def kaplan_meier(dur, cen):
    """Event ages and survival just after each, from durations and censoring flags."""
    order = np.lexsort((cen, dur))           # at equal ages deaths come before censorings
    dur, cen = dur[order], cen[order]
    at_risk = len(dur) - np.arange(len(dur))
    factor = np.where(cen, 1.0, 1.0 - 1.0 / at_risk)
    return dur, np.cumprod(factor)


def summary(dur, cen, ages, horizon):
    t, s = kaplan_meier(dur, cen)
    def at(age):
        k = np.searchsorted(t, age, side="right") - 1
        return 1.0 if k < 0 else float(s[k])
    below = np.flatnonzero(s <= 0.5)
    median = float(t[below[0]]) if len(below) else np.nan
    grid = np.arange(horizon)
    rmst = float(sum(at(g) for g in grid)) if horizon <= 4096 else np.nan
    return median, [at(a) for a in ages], rmst


def pool_rows(pool, ages, draws, rng):
    files = sorted(glob.glob(os.path.join(pool, "episode_*.pt")))
    if not files:
        raise SystemExit(f"{pool}: no episode_*.pt files")
    m = re.search(r"([^/]+)_(\d{6})/pool/?$", pool.rstrip("/") + "/")
    if not m:
        raise SystemExit(f"{pool}: expected <run>_<6-digit update>/pool")
    run, ckp = m.group(1), int(m.group(2))
    per_ep = [lives(f) for f in files]
    dur = np.concatenate([d for d, _ in per_ep])
    cen = np.concatenate([c for _, c in per_ep])
    horizon = int(dur.max())
    median, alive, rmst = summary(dur, cen, ages, horizon)
    boot = []
    for _ in range(draws):
        pick = rng.integers(len(per_ep), size=len(per_ep))
        bd = np.concatenate([per_ep[i][0] for i in pick])
        bc = np.concatenate([per_ep[i][1] for i in pick])
        boot.append(summary(bd, bc, ages, horizon))
    lo_hi = lambda xs: (float(np.nanpercentile(xs, 2.5)), float(np.nanpercentile(xs, 97.5))) if np.isfinite(xs).any() \
        else (np.nan, np.nan)
    row = dict(run=run, ckp=ckp, episodes=len(files), lives=len(dur), censored_share=float(cen.mean()),
               median=median)
    row["median_lo"], row["median_hi"] = lo_hi(np.array([b[0] for b in boot]))
    for k, a in enumerate(ages):
        row[f"alive_{a}"] = alive[k]
        row[f"alive_{a}_lo"], row[f"alive_{a}_hi"] = lo_hi(np.array([b[1][k] for b in boot]))
    row["rmst"] = rmst
    row["rmst_lo"], row["rmst_hi"] = lo_hi(np.array([b[2] for b in boot]))
    row["horizon"] = horizon
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--ages", default="8,16,32,64,128")
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    ages = [int(a) for a in args.ages.split(",")]
    rng = np.random.default_rng(args.seed)
    rows = []
    for pool in args.pool:
        r = pool_rows(pool, ages, args.draws, rng)
        rows.append(r)
        print(f"{r['run']} @ {r['ckp']}: {r['lives']} lives in {r['episodes']} episodes, censored "
              f"{r['censored_share']:.3f}, median {r['median']:g} [{r['median_lo']:g}, {r['median_hi']:g}], "
              + ", ".join(f"alive at {a} {r[f'alive_{a}']:.2f}" for a in ages), flush=True)
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
