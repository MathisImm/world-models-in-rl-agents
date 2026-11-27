"""The supplement's body read-out table: how well a linear read-out recovers the agent's health, food and water from its
recurrent state, at update 2,000 on the four maps, five seeds each.

    body_readouts.py --readouts-dir <collected raw folder> --out-csv <rows csv> --out-tex <table .tex>

The interventions steer along ridge read-outs of the state (linear_readout.py; Methods, read-outs and edits); the body
ladders and the thirst written into c (Act 3, how the body enters) use the water read-out. linear_readout.py scores every
read-out on the map-grouped test split (error, the error of a constant predictor, R^2) and writes the scores next to the
read-out (<run>_readout_c.csv, <run>_readout_h.csv). This script gathers the body rows of those files for the read-outs
the experiments at 2,000 used, one per map and seed, for the stored state c and the output h. The body levels are part of
every observation, so a good read-out is expected; the table shows how well they decode from the state, not memory
(15 Oct 2026; 26 Nov: the water read-out of c is the one the body ladders write along). Every map needs seeds 1-5 for both states and every body variable, otherwise the script stops.
"""
import argparse
import glob
import importlib.util
import os
import re

import pandas as pd

_nf_spec = importlib.util.spec_from_file_location(
    "numfmt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "numfmt.py"))
nf = importlib.util.module_from_spec(_nf_spec)
_nf_spec.loader.exec_module(nf)   # the paper's one rounding rule (half-up), shared with check_claims.py
PLACES, fmt = nf.PLACES, nf.fmt

MAPS = {"structds_tiles0064": "s64", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45"}
MAP_ORDER = list(MAPS.values())
MAP_NAME = {"s64": "structured 64", "s45": "structured 45", "u64": "unstructured 64", "u45": "unstructured 45"}
BODY = (("hp", "health"), ("food", "food"), ("water", "water"))
STATES = ("c", "h")
METRICS = ("r2", "error", "constant_predictor_error")
SEEDS = [1, 2, 3, 4, 5]
FILE = re.compile(r"mt2_s64_((?:structds|unstr)_tiles\d{4})_s(\d)_readout_([ch])\.csv$")


def rows(readouts_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(readouts_dir, "**", "*_readout_?.csv"), recursive=True)):
        m = FILE.search(os.path.basename(path))
        if m is None:
            raise SystemExit(f"unexpected read-out file {path}")
        d = pd.read_csv(path)
        d = d[d.target.isin([b for b, _ in BODY]) & d.metric.isin(METRICS)]
        if set(d.ckp.unique()) != {2000} or set(d["input"].unique()) != {m.group(3)}:
            raise SystemExit(f"{path}: checkpoints {sorted(d.ckp.unique())}, inputs {sorted(d['input'].unique())}")
        out.append(d.assign(map=MAPS[m.group(1)], seed=int(m.group(2)), file=os.path.relpath(path, readouts_dir)))
    if not out:
        raise SystemExit(f"no read-out files under {readouts_dir}")
    r = pd.concat(out, ignore_index=True)
    dup = r.duplicated(["map", "seed", "input", "target", "metric"])
    if dup.any():
        raise SystemExit(f"two read-outs for {r[dup][['map', 'seed', 'input', 'target']].drop_duplicates().values.tolist()}")
    for m in MAP_ORDER:
        for s in STATES:
            for b, _ in BODY:
                for k in METRICS:
                    seeds = sorted(r[(r["map"] == m) & (r["input"] == s) & (r.target == b) & (r.metric == k)].seed)
                    if seeds != SEEDS:
                        raise SystemExit(f"{m} {s} {b} {k}: seeds {seeds}, expected {SEEDS}")
    return r[["map", "seed", "input", "target", "metric", "value", "n_train", "n_test", "selected", "file"]]


def span(v, places):
    lo, hi = fmt(v.min(), places), fmt(v.max(), places)
    return lo if lo == hi else f"{lo}--{hi}"


def tex(r):
    lines = [r"{\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\begin{longtable}{llccccc}",
             r"\caption{\textbf{Body read-outs} (update 2{,}000, five seeds per map). A ridge read-out of the stored"
             r" state $c$ and of the output $h$ for the agent's health, food and water (levels 0--100), scored on the"
             r" held-out test maps: $R^2$, the mean absolute error and, for comparison, the error of predicting the"
             r" training mean (no state); the fewest and most over the five seeds. The body levels are part of every"
             r" observation, so the table shows how well each level can be decoded from the state, not whether the"
             r" state keeps it beyond what the agent sees. The water read-out of $c$ is the direction the body ladders"
             r" write along (Section~\ref{supp:analysis_methods}).}\label{tab:supp_body_readouts}\\",
             r"\toprule",
             r" & & \multicolumn{2}{c}{stored state $c$} & \multicolumn{2}{c}{output $h$} & no state \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Body & Map & $R^2$ & error & $R^2$ & error & error \\", r"\midrule", r"\endfirsthead",
             r"\toprule", r"Body & Map & $R^2$ & error & $R^2$ & error & error \\", r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    for b, name in BODY:
        for i, m in enumerate(MAP_ORDER):
            v = lambda s, k: r[(r["map"] == m) & (r["input"] == s) & (r.target == b) & (r.metric == k)].value
            cells = [span(v("c", "r2"), PLACES["r2"]), span(v("c", "error"), PLACES["level"]),
                     span(v("h", "r2"), PLACES["r2"]), span(v("h", "error"), PLACES["level"]),
                     span(v("c", "constant_predictor_error"), PLACES["level"])]
            lines.append(rf"{name if i == 0 else ''} & {MAP_NAME[m]} & " + " & ".join(cells) + r" \\")
        if b != BODY[-1][0]:
            lines.append(r"\addlinespace")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readouts-dir", required=True, help="folder holding the <run>_readout_{c,h}.csv files (searched recursively)")
    ap.add_argument("--out-csv")
    ap.add_argument("--out-tex")
    args = ap.parse_args(argv)
    r = rows(args.readouts_dir)
    if args.out_csv:
        r.to_csv(args.out_csv, index=False)
    if args.out_tex:
        with open(args.out_tex, "w") as fh:
            fh.write(tex(r))
    s = r.groupby(["target", "input", "map", "metric"]).value.agg(["min", "max"]).unstack("metric")
    print(s.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
