"""The water fade over training: per run and checkpoint, drinking and heading against the fade, the scramble and the
blind write.

    water_fade_training.py <fade_thirsty shard csv> [...] [--exclude <regex>] [--step 8] [--csv <out.csv>]

Shards are grouped by the run and checkpoint stored in them, and each group is pooled and summarised exactly as
necessity.py does for one run (pooled_runs, holds ended at the dose cap kept, shadow-drift events kept, a fresh
random generator per run), so every number equals what necessity.py prints for that run alone. --exclude drops shards
replaced by a rerun (e.g. B seed 2 at 2,000, shards 3, 6 and 7). Printed per run and checkpoint: eligible events per
arm (unedited), unedited drinking, drinking per unit alpha, scramble and blind against unedited, the share of the
scramble drop the fade accounts for, and the same for the heading toward the water (toward_own). Values in points
(x 100) except the share. The analysis behind Supplementary S2.8 "Water fade over training" (9 October).
"""
import argparse
import importlib.util
import os
import re

import numpy as np
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("necessity", os.path.join(_here, "necessity.py"))
nec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nec)

ARMS = {"slope": "slope on alpha", "scramble": "scramble - fade_000", "blind": "blind - fade_000",
        "share": "share accounted (scramble floor)"}


def groups(paths):
    """{(run, ckp): [paths]} from the run and checkpoint stored in each shard."""
    out = {}
    for p in paths:
        head = pd.read_csv(p, usecols=["run", "ckp"], nrows=1)
        if head.empty:
            raise SystemExit(f"{p}: no rows")
        out.setdefault((head.run.iloc[0], int(head.ckp.iloc[0])), []).append(p)
    return out


def summary(paths, step):
    runs = nec.pooled_runs(sorted(paths))
    if len(runs) != 1:
        raise SystemExit(f"{paths[0]}...: expected one run, got {[r for r, _ in runs]}")
    name, d = runs[0]
    d, _ = nec.ended_holds(d, "keep", name)
    d = nec.shadow_drift(d, "keep", name)
    return pd.DataFrame(nec.summarise(d, [step], np.random.default_rng(0), name))


def row(s, run, ckp, n_shards):
    out = dict(run=run, ckp=ckp, shards=n_shards)
    for metric, tag in (("drank", "drank"), ("toward_own", "heading")):
        m = s[s.metric == metric]
        base = m[m.arm == "fade_000"]
        if base.empty:
            raise SystemExit(f"{run} at {ckp}: no unedited {metric}")
        out[f"{tag}_unedited"] = 100 * float(base.value.iloc[0])
        if tag == "drank":
            out["events"] = int(base.events.iloc[0])
        for key, arm in ARMS.items():
            r = m[m.arm == arm]
            if r.empty:
                if key == "share":
                    continue
                raise SystemExit(f"{run} at {ckp}: no '{arm}' for {metric}")
            scale = 1 if key == "share" else 100
            out[f"{tag}_{key}"] = scale * float(r.value.iloc[0])
            out[f"{tag}_{key}_lo"] = scale * float(r.ci_low.iloc[0])
            out[f"{tag}_{key}_hi"] = scale * float(r.ci_high.iloc[0])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--exclude", default=None, help="regex of shard paths to leave out (replaced by a rerun)")
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--csv", help="write the table here")
    args = ap.parse_args(argv)
    paths = [p for p in args.csvs if not (args.exclude and re.search(args.exclude, p))]
    if len(paths) == len(args.csvs) and args.exclude:
        raise SystemExit(f"--exclude {args.exclude} matched no shard")
    rows = [row(summary(ps, args.step), run, ckp, len(ps)) for (run, ckp), ps in sorted(groups(paths).items())]
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    show = t[["run", "ckp", "shards", "events", "drank_unedited", "drank_slope", "drank_slope_lo", "drank_slope_hi",
              "drank_scramble", "drank_blind", "drank_share", "heading_unedited", "heading_slope", "heading_scramble",
              "heading_blind"]]
    print(f"water fade at step {args.step} (points, share as a fraction)\n")
    print(show.round(2).to_string(index=False))
    print("\nranges over runs, per checkpoint")
    for ckp, g in t.groupby("ckp"):
        print(f"  {ckp}: events {g.events.min()}-{g.events.max()}; unedited drinking {g.drank_unedited.min():.0f}-"
              f"{g.drank_unedited.max():.0f} %; slope {g.drank_slope.min():.1f} to {g.drank_slope.max():.1f}; "
              f"scramble {g.drank_scramble.min():.1f} to {g.drank_scramble.max():.1f}; blind {g.drank_blind.min():.1f}"
              f" to {g.drank_blind.max():.1f}; heading unedited {g.heading_unedited.min() / 100:.2f}-"
              f"{g.heading_unedited.max() / 100:.2f}, slope {g.heading_slope.min():+.1f} to {g.heading_slope.max():+.1f},"
              f" scramble {g.heading_scramble.min():+.1f} to {g.heading_scramble.max():+.1f}")
    if args.csv:
        t.to_csv(args.csv, index=False, lineterminator="\n")
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
