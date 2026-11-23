"""What the state integrates its displacement from, summarised over networks (results tree I.3.q, paper_todo 21).

    path_integration_summary.py <csv> [<csv> ...] [--out-csv <csv>]

Reads the per-network tables of path_integration_source.py (one CSV per network, named mt2_s64_<map>_s<seed>_<ckp>.csv)
and prints, per map type and target, the five readings paper_todo 21 lists, as ranges over seeds (lowest to highest
seed value) with the number of seeds whose interval excludes zero:

  1. view against no view: the real and the favoured move's coefficient in mismatch_obsview and mismatch_obsblind,
     as shares of the agree_obsview reference (1: as much update as a move that happened with a shifting view);
  2. confident against unsure: the same shares in the four mismatch_obs{view,blind}_{confident,unsure} subsets;
  3. the null: for the favoured coefficient, the number of seeds whose value lies outside the permutation null;
  4. persistence: the favoured share at horizons 1, 2, 4 and 8 in mismatch_obsblind and mismatch_obsview (carried:
     the state integrated a move that did not happen; back toward zero: a heading signal);
  5. all of it per map type.

--out-csv writes the long table behind the printout (map, target, analysis, subset, horizon, regressor, seeds, the
share and value ranges, seeds with the interval excluding zero, seeds outside the null, and the step counts). Nothing
is refitted; every number is one the per-network tables hold.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

MAPS = {"structds_tiles0064": "structured 64", "structds_tiles0045": "structured 45",
        "unstr_tiles0064": "unstructured 64", "unstr_tiles0045": "unstructured 45"}
NAME = re.compile(r"mt2_s64_(\w+?)_s(\d+)_(\d{6})\.csv$")
TARGETS = ("spawn_offset", "past_offset_8", "position")
KEYS = ["map", "target", "analysis", "subset", "horizon", "regressor"]


def load(paths):
    parts = []
    for p in paths:
        m = NAME.search(os.path.basename(p))
        if m is None or m[1] not in MAPS:
            raise SystemExit(f"unexpected file name {p}")
        parts.append(pd.read_csv(p).assign(map=MAPS[m[1]], seed=int(m[2]), ckp=int(m[3])))
    d = pd.concat(parts, ignore_index=True)
    if d.ckp.nunique() != 1:
        raise SystemExit(f"tables from several updates: {sorted(d.ckp.unique())}")
    if d.duplicated(KEYS + ["seed"]).any():
        raise SystemExit("a network appears twice")
    bad = d[(d.move_agreement < 1) | (d.tile_agreement < 1)]
    if len(bad):
        raise SystemExit(f"action or tile check below 1 in {bad[['map', 'seed']].drop_duplicates().values.tolist()}")
    return d


def summarise(d):
    """One row per map, target, analysis, subset, horizon and regressor, over seeds."""
    excl = (d.ci_low > 0) | (d.ci_high < 0)
    has_null = d.null_low.notna() & d.null_high.notna()
    outside = has_null & ((d.value < d.null_low) | (d.value > d.null_high))
    d = d.assign(excludes_zero=excl, outside_null=outside, has_null=has_null)
    g = d.groupby(KEYS, sort=False)
    out = g.agg(seeds=("seed", "nunique"), share_min=("share", "min"), share_max=("share", "max"),
                share_mean=("share", "mean"), value_min=("value", "min"), value_max=("value", "max"),
                excludes_zero=("excludes_zero", "sum"), outside_null=("outside_null", "sum"),
                with_null=("has_null", "sum"), steps_min=("steps", "min"), steps_max=("steps", "max")).reset_index()
    return out


def rng(row, col="share"):
    lo, hi = row[f"{col}_min"], row[f"{col}_max"]
    return f"{lo:+.2f} to {hi:+.2f}" if np.isfinite(lo) else "-"


def report(s):
    lines = []
    seeds = int(s.seeds.max())

    def pick(m, t, analysis, subset, reg, h=1):
        r = s[(s["map"] == m) & (s.target == t) & (s.analysis == analysis) & (s.subset == subset)
              & (s.regressor == reg) & (s.horizon == h)]
        return None if r.empty else r.iloc[0]

    def cell(r, null=False):
        if r is None:
            return "-"
        txt = f"{rng(r)} ({int(r.excludes_zero)}/{int(r.seeds)})"
        if null and r.with_null:
            txt += f" null {int(r.outside_null)}/{int(r.with_null)}"
        return txt

    for m in MAPS.values():
        if m not in set(s["map"]):
            continue
        lines.append(f"== {m} (shares of agree_obsview; ranges over seeds; (k/{seeds}): interval excludes zero)")
        for t in TARGETS:
            lines.append(f"-- {t}")
            ref = pick(m, t, "step", "agree_obsview", "real")
            if ref is not None:
                lines.append(f"   reference agree_obsview, real move: coefficient {rng(ref, 'value')} "
                             f"({int(ref.excludes_zero)}/{int(ref.seeds)}; {int(ref.steps_min)}-{int(ref.steps_max)} "
                             f"steps)")
                if ref.excludes_zero < ref.seeds or ref.value_min < 0 < ref.value_max:
                    lines.append("   ! the reference is not clearly signed in every seed: its shares are unreliable; "
                                 "read the coefficients below")
            for sub in ("mismatch_obsview", "mismatch_obsblind"):
                real, fav = pick(m, t, "step", sub, "real"), pick(m, t, "step", sub, "favoured")
                if real is not None and fav is not None:
                    lines.append(f"   coefficients {sub:<17} real {rng(real, 'value')}, favoured {rng(fav, 'value')}")
            lines.append("   1-3 step fits             real                       favoured")
            for sub in ("mismatch_obsview", "mismatch_obsblind", "mismatch_obsview_confident",
                        "mismatch_obsview_unsure", "mismatch_obsblind_confident", "mismatch_obsblind_unsure",
                        "agree_obsblind", "blocked"):
                real, fav = pick(m, t, "step", sub, "real"), pick(m, t, "step", sub, "favoured")
                if real is None and fav is None:
                    continue
                n = real if real is not None else fav
                lines.append(f"   {sub:<28} {cell(real):<26} {cell(fav, null=True)}  "
                             f"[{int(n.steps_min)}-{int(n.steps_max)} steps]")
            for sub in ("mismatch_obsview", "mismatch_obsblind"):
                real, exp = pick(m, t, "expected", sub, "real"), pick(m, t, "expected", sub, "expected")
                if real is not None or exp is not None:
                    lines.append(f"   expected {sub:<19} {cell(real):<26} {cell(exp, null=True)}")
            lines.append("   4 persistence, favoured share at horizon 1 / 2 / 4 / 8")
            for sub in ("mismatch_obsblind", "mismatch_obsview"):
                cells = []
                for h in (1, 2, 4, 8):
                    r = pick(m, t, "persistence", sub, "favoured", h)
                    cells.append("-" if r is None else f"{rng(r)} ({int(r.excludes_zero)})")
                lines.append(f"   {sub:<20} " + " / ".join(cells))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args(argv)
    d = load(args.csvs)
    s = summarise(d)
    if args.out_csv:
        s.to_csv(args.out_csv, index=False)
    print(f"{d[['map', 'seed']].drop_duplicates().shape[0]} networks, update {int(d.ckp.iloc[0])}; regressors: "
          f"{', '.join(sorted(d.regressor.unique()))}")
    print(report(s))


if __name__ == "__main__":
    main()
