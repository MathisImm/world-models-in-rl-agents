"""Behaviour along training: the excursion summaries of every checkpoint, side by side per seed.

    behaviour_curve.py <excursions csv> [...] [--metrics share_returned,share_drank_elsewhere,...] [--tex <table .tex>]

Reads the summary files of behaviour --design excursions (one per run and checkpoint; the trip-level metrics with a
bootstrap interval over lives) and prints, per metric, checkpoint by seed: the mean [interval] and the trips per life.
Behind results tree I.5.e: when returns to the main water appear during training, against the memory curve (I.5) and
the pre-return patch (L2.5.b). --tex writes the supplement's table (13 Oct): per checkpoint, each metric as the mean
over seeds (min-max) and the trips per life, from the same rows (checkpoints that not every seed has are marked).
"""
import argparse
import importlib.util
import os
import re

import pandas as pd

_nf_spec = importlib.util.spec_from_file_location(
    "numfmt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "numfmt.py"))
nf = importlib.util.module_from_spec(_nf_spec)
_nf_spec.loader.exec_module(nf)   # the paper's one rounding rule (half-up), shared with check_claims.py

DEFAULT = "share_returned,share_drank_elsewhere,share_ended,return_steps,efficiency,retrace_share,novel_share"


def load(csvs):
    """The trip-level summary rows (unit trips, every distance, split and thirst) of excursion files, with map and seed
    columns; refuses two files for the same map, seed and checkpoint."""
    d = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
    d = d[(d.unit == "trips") & (d.distance.astype(str) == "all") & (d.split.astype(str) == "all")
          & (d.thirst.astype(str) == "all")]
    if d.empty:
        raise SystemExit("no trip-level summary rows (unit trips, distance/split/thirst all) in these files")
    d["seed"] = d.run.map(lambda r: re.search(r"_s(\d+)$", r).group(1))
    # runs of different networks with the same seed (B and its memoryless control, 2026-10-07) stay apart
    d["map"] = d.run.map(lambda r: re.sub(r"_s\d+$", "", r).replace("mt2_s64_", "").replace("mt2_t1_", ""))
    dup = d.groupby(["map", "seed", "ckp", "metric"]).size()
    if (dup > 1).any():
        raise SystemExit(f"two files give the same map, seed and checkpoint:\n{dup[dup > 1]}")
    return d


LABELS = {"share_returned": "returned", "share_drank_elsewhere": "drank elsewhere", "share_ended": "ended in death",
          "efficiency": "efficiency", "retrace_share": "retraced", "return_steps": "return steps",
          "novel_share": "novel"}


def tex(d, metrics):
    """Rows: checkpoints; columns: the metrics and trips per life, mean over seeds (min-max)."""
    seeds = sorted(d.seed.unique(), key=int)
    maps = sorted(d["map"].unique())
    if len(maps) != 1:
        raise SystemExit(f"--tex takes one network, got {maps}")
    trips = d[d.metric == metrics[0]].assign(value=lambda x: x.n / x.n_lives, metric="per_life")
    t = pd.concat([d[d.metric.isin(metrics)], trips])
    cols = metrics + ["per_life"]
    head = "Update & " + " & ".join(LABELS.get(m, "trips per life") for m in cols) + r" \\"
    lines = [r"{\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{r" + "c" * len(cols) + "}",
             r"\caption{\textbf{Behaviour along training.} Trips from the main water at each checkpoint: the share"
             r" that return to it, that end at another water, that end in death, the efficiency of the way back and"
             r" the share of return steps onto tiles of the way out (Section~\ref{supp:analysis_methods}), and trips per life; mean over seeds (min--max),"
             rf" structured 64, seeds {', '.join(seeds)}; $^\ast$: not every seed has this checkpoint."
             r"}\label{tab:supp_behaviour_training}\\",
             r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    for ckp, g in t.groupby("ckp"):
        cells = []
        for m in cols:
            v = g[g.metric == m].value
            places = nf.PLACES["per_life" if m == "per_life" else "share"]
            fmt = lambda x: nf.fmt(x, places)
            cells.append(f"{fmt(v.mean())} ({fmt(v.min())}--{fmt(v.max())})" if len(v) > 1 else fmt(v.mean()))
        mark = "" if g.seed.nunique() == len(seeds) else r"$^\ast$"
        lines.append(f"{int(ckp):,}{mark} & " + " & ".join(cells) + r" \\")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--metrics", default=DEFAULT)
    ap.add_argument("--tex", default=None)
    args = ap.parse_args(argv)
    d = load(args.csvs)
    metrics = args.metrics.split(",")
    missing = sorted(set(metrics) - set(d.metric))
    if missing:
        raise SystemExit(f"metrics not in the files: {missing}; present: {sorted(set(d.metric))}")
    pd.set_option("display.width", 220)
    for m in metrics:
        t = d[d.metric == m].copy()
        t["cell"] = t.apply(lambda r: f"{r.value:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]", axis=1)
        print(f"\n== {m}")
        print(t.pivot_table(index="ckp", columns=["map", "seed"], values="cell", aggfunc="first").to_string())
    trips = d[d.metric == metrics[0]].assign(per_life=lambda x: x.n / x.n_lives)
    print("\n== trips per life (lives with a trip)")
    print(trips.pivot_table(index="ckp", columns=["map", "seed"], values="per_life").round(1).to_string())
    if args.tex:
        with open(args.tex, "w") as fh:
            fh.write(tex(d, metrics))


if __name__ == "__main__":
    main()
