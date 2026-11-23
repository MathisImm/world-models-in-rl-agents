"""Check the events of a --eligibility trip_turn collection against the trips they were drawn from (22 Nov 2026).

    check_trip_turn_events.py --events <csv> [--events ...] --lead-steps L --out-csv <csv>

collection/intervene.py --eligibility trip_turn draws, per agent and episode, one returned trip of the unintervened run
(behaviour.excursions) and fires L steps before its turn. Every event must lie on its trip, L steps before the turn
(trip_start < tick = trip_apex - L < trip_apex < trip_end); where the replay repeated the unintervened run up to the
event (replay_prefix_ok = 1), the main water the event reads (home_dr, home_dc from the agent's cell) must be the
trip's. Any violation stops the script. Writes one row per table: events per arm, the share with replay_prefix_ok, and
the median and 10th/90th percentiles of the turn's distance (Chebyshev) and of the Manhattan distance to the main water
at the event, and prints them.
"""
import argparse
import os

import numpy as np
import pandas as pd

NEEDED = ("tick", "arm", "replay_prefix_ok", "home_dr", "home_dc", "trip_start", "trip_apex", "trip_end",
          "trip_apex_distance", "trip_home_row", "trip_home_col", "event_row", "event_col")


def check(d, lead, name):
    missing = [c for c in NEEDED if c not in d.columns]
    if missing:
        raise SystemExit(f"{name}: no {missing} (not a trip_turn table?)")
    if d[list(NEEDED)].drop(columns=["home_dr", "home_dc"]).isna().any().any():
        raise SystemExit(f"{name}: missing trip values")
    bad = d[~((d.trip_start < d.tick) & (d.tick == d.trip_apex - lead) & (d.trip_apex < d.trip_end))]
    if len(bad):
        raise SystemExit(f"{name}: {len(bad)} events off their trip, e.g.\n{bad[list(NEEDED)].head(3)}")
    ok = d[d.replay_prefix_ok == 1]
    off = ok[(ok.home_dr != ok.trip_home_row - ok.event_row) | (ok.home_dc != ok.trip_home_col - ok.event_col)]
    if len(off):
        raise SystemExit(f"{name}: {len(off)} replayed events read another main water than their trip's")
    dist = d.home_dr.abs() + d.home_dc.abs()
    q = lambda x, p: float(np.nanquantile(x, p))
    return {"table": name, "events": len(d), **{f"events_{a}": int((d.arm == a).sum()) for a in sorted(d.arm.unique())},
            "prefix_ok_share": float(d.replay_prefix_ok.mean()),
            "turn_distance_median": q(d.trip_apex_distance, .5), "turn_distance_p10": q(d.trip_apex_distance, .1),
            "turn_distance_p90": q(d.trip_apex_distance, .9), "event_distance_median": q(dist, .5),
            "event_distance_p10": q(dist, .1), "event_distance_p90": q(dist, .9)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", action="append", required=True)
    ap.add_argument("--lead-steps", type=int, required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    out = pd.DataFrame([check(pd.read_csv(f), args.lead_steps, os.path.basename(f)) for f in args.events])
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out.round(3).T.to_string())


if __name__ == "__main__":
    main()
