"""The onset: how the memory appears over the first updates of training, per replicate.

    onset_curve.py --root <trainlen_early dir> [--root ...] [--path-baseline buffer8]

Reads <root>/probes/{position,path}/age_*/<run>_<update>/results.csv (the early-training protocol: B retrained with a
checkpoint every update or few, probed at fixed ages). Per replicate, update, target and age: the relative gain of c
beyond the frame (position family, coordinate ridge) or beyond an observation buffer (path targets, ridge), with the
tables' rules for tiny splits and broken controls (probe_summary.gains). Behind results tree I.5.d.

--errors <targets>: the errors behind the gains, per update and replicate, for the listed targets - c+X and its
shuffled control, X alone, c alone and the constant predictor - so a change in gain can be traced to the state or to
the baseline (2026-10-06: own position falls after update 25-30 while the spawn codes keep rising).
"""
import argparse
import glob
import importlib.util
import os
import pathlib
import re

import pandas as pd

_spec = importlib.util.spec_from_file_location("probe_summary",
                                               pathlib.Path(__file__).resolve().parent / "probe_summary.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)
UPDATE = re.compile(r"_(\d{6})$")


def load(root, part):
    files = glob.glob(os.path.join(root, "probes", part, "age_*", "*", "results.csv"))
    if not files:
        raise SystemExit(f"no {part} results under {root}/probes")
    return pd.concat([pd.read_csv(f).assign(update=int(UPDATE.search(os.path.basename(os.path.dirname(f))).group(1)))
                      for f in files], ignore_index=True)


def curve(root, path_baseline):
    out = []
    for part, kind, baseline in (("position", "position", "frame"), ("path", "memory", path_baseline)):
        d = load(root, part)
        for update, g in d.groupby("update"):
            r = ps.gains(g, kind, baseline)
            out.append(r.assign(update=update, replicate=os.path.basename(root.rstrip("/")), baseline=baseline))
    return pd.concat(out, ignore_index=True)


def print_errors(roots, targets, path_baseline):
    for root in roots:
        for part, model, x in (("position", "ridge_coord", "obs"), ("path", "ridge", ps.BASELINES[path_baseline])):
            d = load(root, part)
            d = d[(d.metric == "distance_error_tiles") & (d.stratum == "all") & d.target.isin(targets)
                  & ((d.model == model) | (d.input == "none"))]
            if d.empty:
                continue
            cols = [f"c+{x}", f"c_shuffled+{x}", x, "c", "none"]
            for (target, age), t in d.groupby(["target", "fixed_age"]):
                table = t.pivot_table(index="update", columns="input", values="value", aggfunc="mean")
                print(f"\n== errors (tiles), {os.path.basename(root.rstrip('/'))}, {target}, age {age}")
                print(table[[c for c in cols if c in table]].round(2).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--path-baseline", choices=sorted(ps.BASELINES), default="buffer8")
    ap.add_argument("--errors", default=None, help="comma-separated targets whose errors to print")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    d = pd.concat([curve(r, args.path_baseline) for r in args.root], ignore_index=True)
    if "missing" in d and d.missing.notna().any():
        raise SystemExit(f"inputs missing:\n{d[d.missing.notna()][['replicate', 'update', 'target', 'age']]}")
    d["cell"] = d.gain.map(lambda g: f"{g:+.2f}" if g == g else "n/r")
    for (target, age), t in d.groupby(["target", "age"]):
        print(f"\n== {target}, age {age}, gain beyond {t.baseline.iloc[0]}")
        print(t.pivot_table(index="update", columns="replicate", values="cell", aggfunc="first").to_string())
    if args.errors:
        print_errors(args.root, args.errors.split(","), args.path_baseline)
    flagged = d[d.flag.str.len() > 0]
    if len(flagged):
        print("\nnot reported or unchecked")
        print(flagged[["replicate", "update", "target", "age", "n", "flag"]].to_string(index=False))


if __name__ == "__main__":
    main()
