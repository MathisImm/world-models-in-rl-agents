"""Rows of a results.csv family across seeds: one line per (check, variant/name, stratum), one column per seed.

    seed_table.py <results.csv> [...] [--keys check,variant,stratum] [--grep <regex>]

For the outputs of return_direction.py (keys check,variant,stratum) and turn_anticipation.py (keys analysis,name,
stratum): the value [interval] of every row, seeds side by side (seed from the pool name ..._s<k>_<update>). Behind
results tree I.4.e and III.4.b on the five B seeds at 2,000.
"""
import argparse
import re

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--keys", default="check,variant,stratum")
    ap.add_argument("--grep", default=None, help="keep rows whose joined keys match this regex")
    args = ap.parse_args(argv)
    keys = args.keys.split(",")
    d = pd.concat([pd.read_csv(f) for f in args.csvs], ignore_index=True)
    missing = [k for k in keys + ["pool", "value"] if k not in d.columns]
    if missing:
        raise SystemExit(f"columns {missing} not in these files; pass --keys")
    d["seed"] = d["pool"].map(lambda p: re.search(r"_s(\d+)_\d{6}$", p).group(1))
    d["row"] = d[keys].astype(str).agg(" | ".join, axis=1)
    if args.grep:
        d = d[d.row.str.contains(args.grep, regex=True)]
    fmt = lambda r: (f"{r.value:.3f}" if pd.isna(r.get("ci_low")) else f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]")
    d["cell"] = d.apply(fmt, axis=1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 60)
    print(d.pivot_table(index="row", columns="seed", values="cell", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
