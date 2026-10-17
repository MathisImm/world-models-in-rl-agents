"""Tables of the matched refit along training: the pooled gain and the errors within bins of true distance.

    refit_summary.py <matched_refit csv> [...] [--x obs_hist8|obs] [--mode balanced|per_bin]

Reads the output of matched_refit.py (one row per checkpoint, input, mode and distance bin). Per checkpoint:

  * the pooled gain 1 - e(c+X)/e(c_shuffled+X), errors weighted by the test records of each bin, and the same pooled
    difference of the share of directions within 45 degrees. The test records of later checkpoints hold more short
    offsets, where the baseline is easy, so the pooled numbers mix that shift in;
  * the errors of c+X and c_shuffled+X within each bin of true distance, with the test records per bin - the
    comparison to report (2026-10-05: within a bin the baseline is flat while c's error on long offsets doubles).

X is obs_hist8 for path offsets and obs for the spawn offset (as fitted by matched_refit.py).

--by-map: for the refit across networks (matched_refit.py --pool LABEL=DIR with labels <map>_s<seed>), group the
pools into maps and print, per bin of true distance, the within-bin gain 1 - e(c+X)/e(c_shuffled+X) and both errors
as mean [min, max] over seeds - the map contrast at equal distance mix (2026-10-06, refit_maps2000).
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


def well_sampled_bins(d, x, mode="balanced", min_records=100):
    """The bins of true distance with at least min_records test records for c+X at every checkpoint (the probe
    standard withholds cells below 100 test records)."""
    d = d[(d["mode"] == mode) & (d.input == f"c+{x}")]
    n = d.pivot_table(index="ckp", columns="bin", values="n", aggfunc="first")
    return sorted(n.columns[(n.fillna(0) >= min_records).all()])


def bin_mean_gain(d, x, mode="balanced", bins=None):
    """Per checkpoint, the within-bin gains 1 - e(c+X)/e(c_shuffled+X) averaged with equal weight per bin of true
    distance (9 October, Fig. 2's training panel). The pooled gain weights the bins by each checkpoint's own test records,
    which shift toward short offsets with training; equal weights keep the distance mix out of the curve. bins: the bins
    to average (default all; pass the well-sampled bins common to every network compared). A checkpoint that lacks one
    of them for either input is reported with gain NaN, never averaged over fewer bins."""
    d = d[d["mode"] == mode]
    if f"c+{x}" not in set(d.input) or f"c_shuffled+{x}" not in set(d.input):
        raise SystemExit(f"no c+{x} / c_shuffled+{x} rows in mode {mode}")
    bins = sorted(set(d.bin)) if bins is None else sorted(bins)
    if not bins:
        raise SystemExit("no bins to average")
    rows = []
    for ckp, g in d.groupby("ckp"):
        a = g[g.input == f"c+{x}"].set_index("bin").error
        b = g[g.input == f"c_shuffled+{x}"].set_index("bin").error
        have = set(a.index) & set(b.index)
        gain = float((1 - a[bins] / b[bins]).mean()) if set(bins) <= have else float("nan")
        rows.append({"ckp": ckp, "gain": gain, "bins": ",".join(bins),
                     "n": int(g[(g.input == f"c+{x}") & g.bin.isin(bins)].n.sum())})
    return pd.DataFrame(rows)


def map_bins(d, x, mode, name=""):
    """Per bin of true distance and map, the within-bin gain mean, min and max over seeds, both errors and the test
    records (pools labelled <map>_s<seed>); by_map prints it, claims.py reads it."""
    if f"c+{x}" not in set(d.input):
        raise SystemExit(f"{name}: no c+{x} rows; use the baseline this refit was run with")
    labels = d.ckp.astype(str)
    if not labels.str.match(r".+_s\d+$").all():
        raise SystemExit(f"{name}: --by-map needs pool labels <map>_s<seed>, got {sorted(set(labels))[:5]}")
    d = d[d["mode"] == mode].assign(map=labels.str.replace(r"_s\d+$", "", regex=True))
    a = d[d.input == f"c+{x}"].set_index(["ckp", "bin"])
    b = d[d.input == f"c_shuffled+{x}"].set_index(["ckp", "bin"])
    j = a[["map", "n", "error"]].join(b[["error"]], rsuffix="_shuffled").reset_index()
    j["gain"] = 1 - j.error / j.error_shuffled
    return j.groupby(["bin", "map"]).agg(gain=("gain", "mean"), lo=("gain", "min"), hi=("gain", "max"),
                                          err=("error", "mean"), err_sh=("error_shuffled", "mean"), n=("n", "sum"),
                                          seeds=("gain", "size")).reset_index()


def by_map(d, x, mode, name):
    agg = map_bins(d, x, mode, name)
    agg["cell"] = agg.apply(lambda r: f"{r.gain:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]  {r.err:.2f}/{r.err_sh:.2f}  "
                                      f"n {int(r.n)}", axis=1)
    order = sorted(set(agg.bin), key=lambda v: float(str(v).split("-")[0].rstrip("+")))
    print(f"== {name} ({mode}): within-bin gain mean [min, max] over seeds, errors c+{x} / shuffled, test records")
    print(agg.pivot_table(index="bin", columns="map", values="cell", aggfunc="first").loc[order].to_string())
    print()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--x", choices=("obs_hist8", "obs"), required=True, help="the baseline the refit used")
    ap.add_argument("--mode", choices=("balanced", "per_bin"), default="balanced")
    ap.add_argument("--by-map", action="store_true", help="pools labelled <map>_s<seed>: summarise over seeds per map")
    args = ap.parse_args(argv)
    if args.by_map:
        for path in args.csvs:
            by_map(pd.read_csv(path), args.x, args.mode, path)
        return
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
