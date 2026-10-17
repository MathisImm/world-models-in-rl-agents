"""The pre-return full set on seed 1 of each map: the supplement's table of the eight variants.

    prereturn_variants.py --results <Paper/paper_results> --out-csv <rows csv> --out-tex <table .tex>

Structured 64, structured 45 and unstructured 64, seed 1 at update 2,000; eight variants of the pre-return patch
(each life first run without intervention to find its turn home, then replayed with the observation patched): thirst
and satiety 12 and 4 steps before the turn, satiety 4 and 8 steps after it (aborting a return under way), and hunger
and food satiety before a turn to the main foliage. Read by patch_destination.table (prereturn.difference, episode
bootstrap, 2,000 draws), patched arm against the unpatched replay: closer to the patched resource's main site (the main
water; the main foliage for the foliage variants) at 8 and 16 steps, outward at 16 steps, and drinking and eating in
the 24 followed steps. The water variants are read from the arm that patches the water value ("treated"), the foliage
variants from the one that patches the food value ("food"). Stopped shards are pooled with their continuations
(prereturn.pooled). The files are those of the collected items m3_prereturn, m3_prereturn_designA and a_act3_checks;
a missing one stops the script (2026-10-13).
"""
import argparse
import glob
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

_nf_spec = importlib.util.spec_from_file_location(
    "numfmt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "numfmt.py"))
nf = importlib.util.module_from_spec(_nf_spec)
_nf_spec.loader.exec_module(nf)   # the paper's one rounding rule (half-up), shared with check_claims.py

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


pr, pd_ = _module("prereturn"), _module("patch_destination")
DRAWS = 2000
VARIANTS = (("water_thirst_lead12", "thirst, 12 before", "treated"), ("water_thirst_lead4", "thirst, 4 before", "treated"),
            ("water_satiety_lead12", "satiety, 12 before", "treated"),
            ("water_satiety_lead4", "satiety, 4 before", "treated"),
            ("water_abort_after4", "satiety, 4 after", "treated"), ("water_abort_after8", "satiety, 8 after", "treated"),
            ("foliage_hunger", "hunger (foliage)", "food"), ("foliage_satiety", "food satiety (foliage)", "food"))
MAPS = (("structds_tiles0064", "structured 64"), ("structds_tiles0045", "structured 45"),
        ("unstr_tiles0064", "unstructured 64"))
COLUMNS = (("closer_own", 8, "closer, 8"), ("closer_own", 16, "closer, 16"), ("outward", 16, "outward, 16"),
           ("drank", None, "drinking"), ("ate", None, "eating"))


def folders(results):
    raw = lambda section, place, item: os.path.join(results, section, place, item, "raw", "interventions")
    out = [os.path.join(raw("main", "act3", "m3_prereturn"), "trained2000_fa99519"),
           os.path.join(raw("main", "act3", "m3_prereturn_designA"), "prereturn_core_c302344"),
           os.path.join(raw("appendix", "act3", "a_act3_checks"), "prereturn_neighbours_56669d5"),
           os.path.join(raw("appendix", "act3", "a_act3_checks"), "trained2000_fa99519")]
    for f in out:
        if not os.path.isdir(f):
            raise SystemExit(f"{f} missing: collect its item first")
    return out


def parts(dirs, run, variant):
    """The file of one run and variant and its continuations; exactly one first part across the folders."""
    first = [p for d in dirs for p in glob.glob(os.path.join(d, f"{run}_{variant}.csv"))]
    if len(first) != 1:
        raise SystemExit(f"{run} {variant}: expected one file, found {first}")
    return first + sorted(glob.glob(first[0][:-4] + "_from*.csv"))


def rows(results):
    dirs = folders(results)
    rng = np.random.default_rng(0)
    out = []
    for tag, map_name in MAPS:
        run = f"mt2_s64_{tag}_s1_002000"
        for variant, label, arm in VARIANTS:
            d = pr.pooled(parts(dirs, run, variant))
            t = pd_.table(d, arm, [8, 16], rng, DRAWS)
            for measure, step, _ in COLUMNS:
                r = t[(t.measure == measure) & ((t.step == step) if step else t.step.isna())]
                if len(r) != 1:
                    raise SystemExit(f"{run} {variant}: no single {measure} row at {step}")
                r = r.iloc[0]
                out.append({"map": map_name, "variant": variant, "label": label, "arm": arm, "measure": measure,
                            "step": step, "minus_noop": r.minus_noop, "lo": r.lo, "hi": r.hi,
                            "events": int((d.arm == arm).sum())})
        print(f"{map_name}: done", flush=True)
    return pd.DataFrame(out)


def tex(d):
    sign = lambda x: nf.fmt(x, nf.PLACES["tiles"], sign=True)   # tiles
    points = lambda x: nf.fmt(x, nf.PLACES["points"], sign=True)   # consumption
    head = r"Variant & " + " & ".join(c for *_, c in COLUMNS) + r" & Events \\"
    lines = [r"{\scriptsize\setlength{\tabcolsep}{2.5pt}", r"\begin{longtable}{l" + "c" * len(COLUMNS) + "r}",
             r"\caption{\textbf{Pre-return, the full set (seed 1 of each map, update 2{,}000).} Patched minus unpatched"
             r" replay of the same lives: closer to the patched resource's main site (the main water; the main foliage"
             r" for hunger and food satiety) at 8 and 16 steps after the patch starts and outward at 16 steps (tiles),"
             r" and drinking and eating in the 24 followed steps (points); [95\,\% interval from resampling"
             r" episodes]. Variants: the observation patched 12 or 4 steps before the turn home in the unpatched run, or"
             r" 4 or 8 steps after it; events: patched events. Generated by \texttt{prereturn\_variants.py}.}"
             r"\label{tab:supp_prereturn_variants}\\",
             r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    for _, map_name in MAPS:
        lines.append(rf"\multicolumn{{{len(COLUMNS) + 2}}}{{l}}{{\textit{{{map_name}}}}} \\")
        for variant, label, _ in VARIANTS:
            g = d[(d["map"] == map_name) & (d.variant == variant)]
            cells = []
            for measure, step, _ in COLUMNS:
                r = g[(g.measure == measure) & ((g.step == step) if step else g.step.isna())].iloc[0]
                scale = 100 if measure in ("drank", "ate") else 1
                v, lo, hi = r.minus_noop * scale, r.lo * scale, r.hi * scale
                f = sign if scale == 1 else points
                cells.append(f"{f(v)} [{f(lo)},{f(hi)}]")
            lines.append(rf"\quad {label} & " + " & ".join(cells)
                         + f" & {int(g.events.iloc[0]):,}" + r" \\")
        if map_name != MAPS[-1][1]:
            lines.append(r"\midrule")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-tex", required=True)
    args = ap.parse_args(argv)
    d = rows(args.results)
    d.to_csv(args.out_csv, index=False)
    with open(args.out_tex, "w") as fh:
        fh.write(tex(d))
    print(f"{len(d)} cells -> {args.out_csv}, {args.out_tex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
