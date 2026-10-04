"""How agents move before and after they first find water, and whether long lives differ in that.

    search_straightness.py --episodes-root <dir> --out-dir <dir> <run>:<ckp>:<label> [...]

Collections are read from <episodes-root>/<run>_<ckp, 6 digits>/pool. Per life: age at the first drink, straightness
(net Manhattan displacement over 16 steps divided by 16; 1 is a straight line) and the share of steps without a move,
before and after the first drink. Per pilot, the same for the top quarter of lives by length within their episode
against the rest. On sparse maps "long-lived" mostly means "found water", so this descriptive split does not isolate
skill; long_lived.py matches on age and vitals.

(An earlier scratch version also counted trips from the home water with the nearer seen water taken at the trip's
apex. That split was biased by construction - a trip ending at another water has its apex next to it - and is replaced
by probing/behaviour.py --design excursions, which scores choices prospectively.)
"""
import argparse
import os

import numpy as np
import pandas as pd

from rlmt_repro.probing.episode_data import load_records

WINDOW = 16


def straightness(traj, lo, hi):
    """Mean net Manhattan displacement over WINDOW steps / WINDOW for windows starting every 4 ages in [lo, hi - WINDOW]."""
    values = [np.abs(traj[t + WINDOW] - traj[t]).sum() / WINDOW for t in range(lo, hi - WINDOW + 1, 4)]
    return float(np.mean(values)) if values else float("nan")


def life_table(records, label):
    rows = []
    for (e, a), traj in records.trajectories.items():
        traj = traj.astype(np.int64)
        T = len(traj) - 1
        rises = np.flatnonzero(np.diff(records.vitals[(e, a)][:, 2].astype(int)) > 0) + 1
        first = int(rises[0]) if len(rises) else None
        moves = np.abs(np.diff(traj, axis=0)).sum(1)
        pre_end = first if first is not None else T
        row = {"pilot": label, "episode": e, "agent": a, "length": T, "first_drink": first,
               "straight_pre": straightness(traj, 0, pre_end),
               "stay_pre": float((moves[:pre_end] == 0).mean()) if pre_end > 0 else np.nan,
               "straight_post": np.nan, "stay_post": np.nan}
        if first is not None and T - first > WINDOW:
            row.update(straight_post=straightness(traj, first, T), stay_post=float((moves[first:] == 0).mean()))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["rel_length"] = df.groupby("episode").length.rank(pct=True)
    return df


def summary(df):
    top, rest = df[df.rel_length >= 0.75], df[df.rel_length < 0.75]
    return {"pilot": df.pilot.iloc[0], "lives": len(df), "found_water": df.first_drink.notna().mean(),
            "first_drink_median": df.first_drink.median(), "straight_pre": df.straight_pre.mean(),
            "straight_post": df.straight_post.mean(), "stay_pre": df.stay_pre.mean(), "stay_post": df.stay_post.mean(),
            "top25_found_water": top.first_drink.notna().mean(), "rest_found_water": rest.first_drink.notna().mean(),
            "top25_first_drink": top.first_drink.median(), "rest_first_drink": rest.first_drink.median(),
            "top25_straight_pre": top.straight_pre.mean(), "rest_straight_pre": rest.straight_pre.mean(),
            "top25_length_median": top.length.median(), "rest_length_median": rest.length.median()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pilots", nargs="+", help="<run>:<ckp>:<label>")
    ap.add_argument("--episodes-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    path = os.path.join(args.out_dir, "search_straightness_summary.csv")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; choose another --out-dir")
    os.makedirs(args.out_dir, exist_ok=True)
    out = []
    for spec in args.pilots:
        run, ckp, label = spec.split(":")
        df = life_table(load_records(os.path.join(args.episodes_root, f"{run}_{int(ckp):06d}", "pool"), "sampled", 0),
                        label)
        df.to_csv(os.path.join(args.out_dir, f"search_lives_{label}.csv"), index=False)
        out.append(summary(df))
    pd.DataFrame(out).to_csv(path, index=False)
    print(pd.DataFrame(out).round(3).T.to_string())


if __name__ == "__main__":
    main()
