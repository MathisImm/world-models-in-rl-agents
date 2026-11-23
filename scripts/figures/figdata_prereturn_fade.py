"""The numbers of the main-water fade at the turn home (results tree II.2.h), as tidy CSVs, from the collected results.

    figdata_prereturn_fade.py --results <Paper/paper_results> --out-dir <dir>

The fade of Fig. 3c (home_water read-out, shadow hold of 16 steps, alpha ladder, blind and scramble arms) fired 12 steps
before the agent's natural turn back toward its main water (Fig. 4's moment; --eligibility pre_return --replay), five
structured-64 seeds at 2,000, 16 shards each (prereturn_fade_2afefad, m2_prereturn_fade), the agents' own needs, read
with the settings of Fig. 3c (ended holds and shadow-drift events kept):

  ladder.csv   per seed, need and follow step 16, 24 and 32: reached the main water (necessity.reached, first passage),
               the first drink taken at the main water (prereturn.first_drink_at_home) and drunk from any water
               (prereturn.consumed): every arm, the slope on alpha and blind and scramble against alpha = 0
               (figdata_act2.fade_event_rows, as c_home_first_drink.csv)
  course.csv   per seed, need, arm (intact, removed, blind, rotated) and follow step 1-32: the share that has reached the
               main water (means only; the course of ladder.csv's first measure)
  trips.csv    per seed and need, the intact events (fade_000; 16 Nov): Manhattan distance to the main water at the
               event, at the natural turn (follow step 12) and at step 24; steps since the last drink (median); the
               follow step of the first drink (median of those who drank); the share whose first drink within 32 steps
               came at the main water or elsewhere; the share that reached the main water by 32, also after drinking
               elsewhere first. What kind of trip each need is on: thirsty agents are about twice as far out and mostly
               drink at other water before the turn
  checks.csv   per seed: events, thirsty events, replay prefix agreement, the cosine between the decoded and the true
               offset to the main water, and the share of events where water and the 8-step path point apart
Missing files stop the script.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import figdata_act2 as fa

nec, pr = fa.nec, fa.pr
STEPS = (16, 24, 32)
COURSE_ARMS = ("fade_000", "fade_100", "blind", "scramble")
FOLLOW = 32
MEASURES = (("reached", lambda d, k: nec.reached(d, k, "water")), ("drank_at_home", pr.first_drink_at_home),
            ("drank", lambda d, k: pr.consumed(d, "water", k)))


def cosine(a, b):
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)


def trip_rows(d, seed):
    """The trips.csv rows of one run: the intact events, per need."""
    rows = []
    for need, p in d[d.arm == "fade_000"].groupby("need"):
        gains = np.stack([p[f"water_gain_{j}"].fillna(0.0).to_numpy(float) > 0 for j in range(1, FOLLOW + 1)], axis=1)
        drank, first = gains.any(axis=1), gains.argmax(axis=1)
        home_first = pr.first_drink_at_home(p, FOLLOW) > 0
        reached = nec.reached(p, FOLLOW, "water") > 0
        own = p[["own_dr", "own_dc"]].to_numpy(float)
        away = lambda k: np.abs(own - p[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)).sum(axis=1)
        rows.append({"seed": seed, "need": need, "events": len(p), "distance_event": float(np.abs(own).sum(axis=1).mean()),
                     "distance_turn": float(np.nanmean(away(12))), "distance_24": float(np.nanmean(away(24))),
                     "since_drink_median": float(p.since_drink.median()),
                     "first_drink_step_median": float(np.median(first[drank] + 1)),
                     "drank_32": float(drank.mean()), "first_drink_at_home_32": float(home_first.mean()),
                     "first_drink_elsewhere_32": float((drank & ~home_first).mean()), "reached_32": float(reached.mean()),
                     "reached_after_drinking_elsewhere_32": float((reached & drank & ~home_first).mean())})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    src = os.path.join(fa.item(args.results, "main", "act2", "m2_prereturn_fade"), "prereturn_fade_2afefad")
    rng = np.random.default_rng(0)
    ladder, course, checks, trips = [], [], [], []
    for s in range(1, 6):
        paths = fa.files(os.path.join(src, f"mt2_s64_structds_tiles0064_s{s}_002000_prereturn_fade_shard*.csv"), 16)
        name, d = fa.one_run(paths)
        if not (np.allclose(d.own_dr, d.home_dr) and np.allclose(d.own_dc, d.home_dc)):
            raise SystemExit(f"{name}: the faded offset is not the main water's")
        for metric, score in MEASURES:
            ladder += fa.fade_event_rows(name, d, s, score, metric, STEPS, rng)
        for need, part in d.groupby("need"):
            arms = part.arm.to_numpy()
            for k in range(1, FOLLOW + 1):
                v = nec.reached(part, k, "water")
                for arm in COURSE_ARMS:
                    m = arms == arm
                    course.append({"seed": s, "need": need, "arm": arm, "step": k, "value": float(v[m].mean()),
                                   "events": int(m.sum())})
        trips += trip_rows(d, s)
        true = d[["own_dr", "own_dc"]].to_numpy(float)
        checks.append({"seed": s, "events": len(d), "thirsty": int((d.need == "thirsty").sum()),
                       "replay_prefix_ok": float(nec.pooled_runs(paths, agreed_only=False)[0][1].replay_prefix_ok.mean()),
                       "decoded_cosine": float(cosine(true, d[["decoded_before_dr", "decoded_before_dc"]].to_numpy(float)).mean()),
                       "water_path_apart": float((np.abs(cosine(true, d[["past8_dr", "past8_dc"]].to_numpy(float))) < 0.5).mean())})
    ladder, course = pd.DataFrame(ladder), pd.DataFrame(course)
    if (ladder.groupby("need").seed.nunique() != 5).any() or ladder.need.nunique() != 3:
        raise SystemExit("ladder: expected five seeds for each of thirsty, hungry and fed")
    ladder.to_csv(os.path.join(args.out_dir, "ladder.csv"), index=False)
    course.to_csv(os.path.join(args.out_dir, "course.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(args.out_dir, "checks.csv"), index=False)
    pd.DataFrame(trips).to_csv(os.path.join(args.out_dir, "trips.csv"), index=False)
    print(f"wrote ladder, course, trips, checks to {args.out_dir}")


if __name__ == "__main__":
    main()
