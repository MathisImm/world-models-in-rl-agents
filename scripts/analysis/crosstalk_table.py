"""The supplement's edit cross-talk table (27 Nov 2026; paper_todo 24): how far an edit of one read-out moves the others.

    crosstalk_table.py --csv <edit_crosstalk.csv> --out-tex <table .tex>

Reads the output of edit_crosstalk.py (one row per run, kind, edited, read read-out and entry) and writes two blocks,
each a range over the runs (the five structured-64 seeds at update 2,000):
  a  per one-tile edit of the main-water or path offset, how far the decoded path, main water, nearest foliage and spawn
     offsets move, on the same axis (x->x, y->y) and across axes (x->y: the edited x moves the read y; the csv's entry
     names the read axis first, so x->y is entry "yx");
  b  the cosines of the principal angles between the edit directions of every pair of the five read-outs (unitless, so
     the position, in cells, is included here only).
Every pair the table names must be in the csv for every run, and every run must have the same pairs; otherwise it stops.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from numfmt import fmt  # noqa: E402

NAMES = {"home_water": "main water", "past_offset_8": "path", "position": "position",
         "nearest_foliage": "nearest foliage", "spawn_offset": "spawn"}
CROSSTALK = [("home_water", "past_offset_8"), ("home_water", "nearest_foliage"), ("home_water", "spawn_offset"),
             ("past_offset_8", "home_water"), ("past_offset_8", "nearest_foliage"), ("past_offset_8", "spawn_offset")]
AXES = [("xx", r"$x\to x$"), ("yy", r"$y\to y$"), ("yx", r"$x\to y$"), ("xy", r"$y\to x$")]   # csv entry: read, edited
COSINE = [("home_water", "past_offset_8"), ("home_water", "position"), ("home_water", "nearest_foliage"),
          ("home_water", "spawn_offset"), ("past_offset_8", "position"), ("past_offset_8", "nearest_foliage"),
          ("past_offset_8", "spawn_offset"), ("position", "nearest_foliage"), ("position", "spawn_offset"),
          ("nearest_foliage", "spawn_offset")]


def span(v):
    lo, hi = min(v), max(v)
    sep = " to " if lo < 0 else "--"
    return f"{fmt(lo, 2)}{sep}{fmt(hi, 2)}"


def values(t, kind, a, b, entry, runs):
    v = t[(t.kind == kind) & (t.edited == a) & (t.read == b) & (t.entry == entry)].set_index("run").value
    if sorted(v.index) != runs or v.index.duplicated().any():
        raise SystemExit(f"{kind} {a}:{b} {entry}: runs {sorted(v.index)}, expected one per run {runs}")
    return v.to_numpy()


def table(t):
    runs = sorted(t.run.unique())
    if len(runs) < 2:
        raise SystemExit(f"a range needs at least two runs, got {runs}")
    rows = []
    rows.append(r"\multicolumn{5}{@{}l}{\textbf{a}\enspace Read-out moved per one-tile edit} \\")
    rows.append(r"Edited $\to$ read & " + " & ".join(lab for _, lab in AXES) + r" \\")
    rows.append(r"\midrule")
    for a, b in CROSSTALK:
        cells = [span(values(t, "crosstalk", a, b, e, runs)) for e, _ in AXES]
        rows.append(rf"{NAMES[a]} $\to$ {NAMES[b]} & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{5}{@{}l}{\textbf{b}\enspace Principal cosines between edit directions} \\")
    rows.append(r"Read-outs & first & second & & \\")
    rows.append(r"\midrule")
    for a, b in COSINE:
        cells = [span(values(t, "cosine", a, b, e, runs)) for e in ("1", "2")]
        rows.append(rf"{NAMES[a]}, {NAMES[b]} & " + " & ".join(cells) + r" & & \\")
    return runs, rows


def tex(t):
    runs, rows = table(t)
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
        r"\caption{\textbf{Edit cross-talk.} \textbf{a},~How far the decoded offsets of the path, the main water, the"
        r" nearest foliage and the spawn move, in tiles, when the main-water or path offset is edited by one tile along"
        r" its read-out (the edit of the Methods, State Edits): on the same axis ($x\to x$, $y\to y$) and across axes"
        r" ($x\to y$: an edit of the $x$ offset moves the read-out's $y$). 0: the read-out does not move; 1: it moves"
        r" tile for tile with the edit. \textbf{b},~Cosines of the principal angles between the edit directions of two"
        r" read-outs, in the state's own metric (1: the same direction; 0: independent). The position is in cells and"
        r" appears in \textbf{b} only. Read-outs on $c$ of the five seeds at update 2{,}000 behind"
        r" Fig.~\mainFigActTwo{}, structured 64; range over seeds.}",
        r"\label{tab:supp_crosstalk}",
        r"\begin{tabular}{@{}lllll@{}}", r"\toprule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-tex", required=True)
    args = ap.parse_args(argv)
    t = pd.read_csv(args.csv, dtype={"entry": str})
    with open(args.out_tex, "w") as fh:
        fh.write(tex(t))
    print(f"{len(t.run.unique())} runs -> {args.out_tex}")


if __name__ == "__main__":
    main()
