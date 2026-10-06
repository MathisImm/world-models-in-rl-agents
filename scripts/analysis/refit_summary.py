"""Tables of the matched refit along training: the pooled gain and the errors within bins of true distance.

    refit_summary.py <matched_refit csv> [...] [--x obs_hist8|obs] [--mode balanced|per_bin]

Reads the output of matched_refit.py (one row per checkpoint, input, mode and distance bin). Per checkpoint:

  * the pooled gain 1 - e(c+X)/e(c_shuffled+X), errors weighted by the test records of each bin, and the same pooled
    difference of the share of directions within 45 degrees. The test records of later checkpoints hold more short
    offsets, where the baseline is easy, so the pooled numbers mix that shift in;
  * the errors of c+X and c_shuffled+X within each bin of true distance, with the test records per bin - the
    comparison to report (2026-10-05: within a bin the baseline is flat while c's error on long offsets doubles).

X is obs_hist8 for path offsets and obs for the spawn offset (as fitted by matched_refit.py).
"""
import argparse

import pandas as pd


def pooled(d, x):
    rows = []
    for (ckp, mode), g in d.groupby(["ckp", "mode"]):
        a = g[g.input == f"c+{x}"].set_index("bin")
        b = g[g.input == f"c_shuffled+{x}"].set_index("bin")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        w = a.loc[common, "n"]
        rows.append({"ckp": ckp, "mode": mode,
                     "gain": 1 - (a.loc[common, "error"] * w).sum() / (b.loc[common, "error"] * w).sum(),
                     "within45_diff": ((a.loc[common, "within45"] - b.loc[common, "within45"]) * w).sum() / w.sum(),
                     "n": int(w.sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--x", choices=("obs_hist8", "obs"), required=True, help="the baseline the refit used")
    ap.add_argument("--mode", choices=("balanced", "per_bin"), default="balanced")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    for path in args.csvs:
        d = pd.read_csv(path)
        if f"c+{args.x}" not in set(d.input):
            raise SystemExit(f"{path}: no c+{args.x} rows; use the baseline this refit was run with")
        print(f"== {path}")
        p = pooled(d, args.x)
        print("pooled gain | within-45 difference")
        print(p.pivot_table(index="mode", columns="ckp", values=["gain", "within45_diff"]).round(2).to_string())
        g = d[(d["mode"] == args.mode) & d.input.isin([f"c+{args.x}", f"c_shuffled+{args.x}"])]
        print(f"\nerror in tiles within bins of true distance ({args.mode})")
        print(g.pivot_table(index=["bin", "input"], columns="ckp", values="error").round(2).to_string())
        print("test records per bin")
        print(g[g.input == f"c+{args.x}"].pivot_table(index="bin", columns="ckp", values="n").to_string())
        print()


if __name__ == "__main__":
    main()
