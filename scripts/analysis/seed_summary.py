"""Probe gains across independently trained seeds: mean and range per map, target and age.

    seed_summary.py --root <probe-round dir> [--root ...] --part position|memory [--baseline frame|buffer8|...]
                    [--errors] [--model primary|mlp]

Runs are grouped into maps by removing the seed (and checkpoint) from the run name (..._s<k>[_<update>]). Per map, target
and age: the gain g = 1 - e(c+X)/e(c_shuffled+X) as mean [min, max] over seeds and the number of seeds, with the
tables' rules for tiny splits and broken controls applied per seed (probe_summary.gains; a withheld seed is not
counted). --errors adds the mean errors behind the gains (c+X, shuffled control, constant predictor), so a difference
between maps can be traced to the state or to the baseline. --model mlp reads the MLP probes (the robustness check)
next to the primary ones (coordinate ridge / ridge). Behind the Act 1 results at update 2,000 (results tree
I.1.c, I.1.g, I.1.d).
"""
import argparse
import importlib.util
import pathlib
import re

import pandas as pd

_spec = importlib.util.spec_from_file_location("probe_summary",
                                               pathlib.Path(__file__).resolve().parent / "probe_summary.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)
SEED = re.compile(r"_s(\d+)(_\d{6})?$")


def map_of(run):
    m = SEED.search(run)
    if not m:
        raise SystemExit(f"{run}: expected a run name ending in _s<seed> (optionally _<update>)")
    return run[:m.start()].replace("mt2_s64_", "").replace("mt2_t1_", "")


def summarise(g):
    g = g[g.gain.notna()].assign(map=g.run.map(map_of))
    agg = g.groupby(["map", "target", "age"]).agg(mean=("gain", "mean"), lo=("gain", "min"), hi=("gain", "max"),
                                                 seeds=("gain", "size"), err_c_x=("err_c_x", "mean"),
                                                 err_shuffled_x=("err_shuffled_x", "mean"),
                                                 err_constant=("err_constant", "mean"))
    return agg.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--part", choices=sorted(ps.MODELS), required=True)
    ap.add_argument("--baseline", choices=sorted(ps.BASELINES), default=None)
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--model", choices=ps.PROBE_MODELS, default="primary")
    ap.add_argument("--folder", default=None,
                    help="results folder under each root when it is not named after --part (memory_view: the memory "
                         "targets fitted beyond the current view only, 2026-10-10)")
    args = ap.parse_args(argv)
    baseline = args.baseline or ("frame" if args.part == "position" else "buffer8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 1000)
    g = ps.gains(ps.load(args.root, args.folder or args.part), args.part, baseline, model=args.model)
    s = summarise(g)
    if s.empty:
        raise SystemExit(f"no reportable {args.part} gains ({args.model} probe) beyond {baseline} in {args.root}: check that these probe rounds "
                         f"fit the {baseline} control for this part")
    s["cell"] = s.apply(lambda r: f"{r['mean']:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] {int(r.seeds)}", axis=1)
    print(f"gain of c beyond {baseline}, {args.part}, {args.model} probe: mean [min, max] over seeds, number of seeds")
    print(s.pivot_table(index=["target", "age"], columns="map", values="cell", aggfunc="first").to_string())
    if args.errors:
        s["errs"] = s.apply(lambda r: f"{r.err_c_x:.2f}/{r.err_shuffled_x:.2f}/{r.err_constant:.2f}", axis=1)
        print("\nmean errors (tiles): c+X / shuffled / constant")
        print(s.pivot_table(index=["target", "age"], columns="map", values="errs", aggfunc="first").to_string())
    flagged = g[g.flag.fillna("").str.len() > 0]
    if len(flagged):
        print("\nnot reported or unchecked")
        print(flagged[["run", "age", "target", "n", "flag"]].to_string(index=False))


if __name__ == "__main__":
    main()
