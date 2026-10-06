"""Width-matched contrast: is the 256-unit twins' extra memory still there when their state is cut to 64 dimensions?

    width_matched.py --projected <probe root> --twins <probe root> [--twins ...] --partners <probe root> [...]
                     [--part memory|position] [--baseline buffer8]

The twins' gain beyond X is larger than their 64-unit partners', but part of that comes from a worse shuffled
baseline: a ridge on 256 shuffled units plus X fits noise a 64-unit one cannot (2026-10-05, width_pairs.py). Here the
twin's c is projected to 64 dimensions - by PCA fitted on the training split, and by a fixed random projection - and
each projection is joined to X against the same projection shuffled (episode_data.PROJECTED_COMBINED_PATTERN), so
both sides of the contrast have the partner's width. Per twin, target and age: the gain g = 1 - e(s+X)/e(s_shuffled+X)
for the partner (c, 64 units), the twin (c, 256), and the twin's c_pca64 and c_rand64, with both errors of each.
Twins and partners are matched by run name with "_h256" removed (width_pairs.key). Behind results tree R.10.
"""
import argparse
import importlib.util
import pathlib

import pandas as pd

_here = pathlib.Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, _here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps, wp = _module("probe_summary"), _module("width_pairs")
VARIANTS = (("partner c64", "partners", "c"), ("twin c256", "twins", "c"), ("twin pca64", "projected", "c_pca64"),
            ("twin rand64", "projected", "c_rand64"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--projected", action="append", required=True, help="probe root of the projected inputs")
    ap.add_argument("--twins", action="append", required=True)
    ap.add_argument("--partners", action="append", required=True)
    ap.add_argument("--part", choices=sorted(ps.MODELS), default="memory")
    ap.add_argument("--baseline", choices=sorted(ps.BASELINES), default="buffer8")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 2000)
    roots = {"partners": args.partners, "twins": args.twins, "projected": args.projected}
    frames = []
    for label, source, state in VARIANTS:
        g = ps.gains(ps.load(roots[source], args.part), args.part, args.baseline, state)
        g = g.assign(k=g.run.map(wp.key), variant=label)
        frames.append(g[g.k.isin(set(map(wp.key, ps.load(args.projected, args.part).run)))])
    d = pd.concat(frames, ignore_index=True)
    missing = d[d["missing"].notna()] if "missing" in d else d.iloc[:0]
    if len(missing):
        raise SystemExit(f"inputs missing for {len(missing)} rows:\n{missing[['variant', 'run', 'age', 'target']]}")
    d["cell"] = d.apply(lambda r: f"{r.gain:+.2f} ({r.err_c_x:.2f}/{r.err_shuffled_x:.2f})" if r.gain == r.gain
                        else f"n/r: {r.flag}", axis=1)
    print(f"{args.part}: gain beyond {args.baseline}, g (error s+X / error s_shuffled+X, tiles)")
    for target, t in d.groupby("target"):
        print(f"\n== {target}")
        print(t.pivot_table(index=["k", "age"], columns="variant", values="cell", aggfunc="first")
              [[v[0] for v in VARIANTS]].to_string())


if __name__ == "__main__":
    main()
