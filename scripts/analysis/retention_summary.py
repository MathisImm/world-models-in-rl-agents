"""Tables of retention-replay results across runs: the body effect, how much survives, and the levels compared.

    retention_summary.py <retention csv> [...] [--horizon 8] [--label-strip <regex>]

Reads retention_replay.py outputs (one row per run, target, horizon and body variable). Per run:

  * high_minus_low with its episode interval: how much more of a perturbation survives at the high body level than
    at the low one (negative: the needy state keeps more), per body variable and target, at --horizon;
  * gain_real: the share of a perturbation that survives with the body as recorded, per horizon (nearest water);
  * the body levels compared (pool percentiles, or the fixed levels of --levels);
  * the three measures side by side (nudge, mean replacement, donor) for nearest water.

Run labels are the run names with --label-strip removed, so twins and partners line up (e.g. "_h256"). The analysis
behind the regrowth, matched-level, width and seed retention results of 5-6 October.
"""
import argparse
import os
import re

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--label-from-file", action="store_true",
                    help="label runs by their file name, for the same run at several checkpoints")
    ap.add_argument("--label-strip", default=r"^mt2_s64_|_s\d$", help="regex removed from run names for labels")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    d = pd.concat([pd.read_csv(f).assign(file=f) for f in args.csvs], ignore_index=True)
    if args.label_from_file:   # the same run at two checkpoints: label by file name (e.g. ..._002000_age16)
        d["label"] = [re.sub(args.label_strip, "", os.path.basename(f).replace(".csv", "")) for f in d.file]
    else:
        d["label"] = [re.sub(args.label_strip, "", r) for r in d.run]
    if d.duplicated(["label", "target", "horizon", "body"]).any():
        raise SystemExit("two files give the same run label; pass --label-strip that keeps them apart")
    h = d[d.horizon == args.horizon].copy()
    if h.empty:
        raise SystemExit(f"no rows at horizon {args.horizon}")
    h["effect"] = h.apply(lambda r: f"{r.high_minus_low:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]", axis=1)
    print(f"high minus low body level, horizon {args.horizon} (negative: the needy state keeps more)")
    print(h.pivot_table(index=["body", "target"], columns="label", values="effect", aggfunc="first").to_string())
    w = d[(d.target == "nearest_water") & (d.body == "water")]
    print("\nshare of a perturbation that survives (gain_real), nearest water, by horizon")
    print(w.pivot_table(index="horizon", columns="label", values="gain_real").round(2).to_string())
    print("\nbody levels compared (low / high)")
    lv = h.groupby(["label", "body"])[["level_low", "level_high"]].first()
    print(lv.round(0).to_string())
    m = h[(h.target == "nearest_water") & (h.body == "water")]
    print("\nthree measures, nearest water, water body: nudge / mean replacement / donor")
    if not {"natural_high_minus_low", "donor_high_minus_low"} <= set(m.columns) or \
            m[["natural_high_minus_low", "donor_high_minus_low"]].isna().any().any():
        raise SystemExit("a file predates the mean-replacement and donor measures (retention_replay.py before "
                         "2026-10-05): rerun it, or leave it out of this table")
    for _, r in m.iterrows():
        print(f"  {r.label:34s} {r.high_minus_low:+.3f} / {r.natural_high_minus_low:+.3f} / {r.donor_high_minus_low:+.3f}")


if __name__ == "__main__":
    main()
