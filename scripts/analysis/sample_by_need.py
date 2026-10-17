"""The supplement's events-by-need table: for every panel at update 2,000 that splits agents by need, the events per seed
and their total, by map and need.

    sample_by_need.py --figdata <Paper/paper_results/figdata> --out-csv <rows csv> --out-tex <table .tex>

The run table of sample_tables.py counts events per arm and run; a run such as home_fade_hungry_fed holds two needs, and
fed (sated) agents are far fewer than thirsty or hungry ones (15 Oct: about a fifth in Fig. 3c), so their error bars are wider.
This table gives the counts behind each need-split panel, read from the figure data the panels are drawn from (figdata_act2.py,
figdata_act3.py), so the counts are the plotted ones. Fade designs: the intact arm (fade_000), one metric; rotation: the
events of all rotation bins (the bins partition the events); observation patch: the patched events (n). Every spec must
find rows for every need and seed it names, otherwise the script stops (2026-10-15).
"""
import argparse
import os
import re
import sys

import pandas as pd

MAPS = {"structds_tiles0064": "s64", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45"}
MAP_ORDER = list(MAPS.values())
NEED_ORDER = ["thirsty", "hungry", "fed"]
NEED_LABEL = {"thirsty": "thirsty", "hungry": "hungry", "fed": "sated"}   # data value "fed", printed "sated" (15 Oct)
SEEDS = [1, 2, 3, 4, 5]

# (panels, figure-data file, row filter (a list: any of its values; map: as in the figures), count column, what is counted). Panels point to the main figures through the
# xrefs.tex macros and to the supplement's own figures by label; the order is the table's.
SPECS = [
    (r"Fig.~\mainFigActTwo a, e", "act2/b_rotation.csv", {}, "events",
     "rotated trace, walking agents, all rotation bins"),
    (r"Fig.~\mainFigActTwo b; Fig.~\ref{fig:supp_act2}g, j (s64)", "act2/b_path.csv", {"arm": "fade_000", "metric": "forward"}, "events",
     "path fade, walking agents, intact arm"),
    (r"Fig.~\mainFigActTwo c; Fig.~\ref{fig:supp_act2}b, c", "act2/c_home.csv", {"arm": "fade_000", "metric": "drank"},
     "events", "main-water fade, agents on a trip, intact arm"),
    (r"Fig.~\ref{fig:supp_act2}g, j (other maps)", "act2/f_maps.csv",
     {"arm": "fade_000", "metric": "forward", "map": ["s45", "u64", "u45"]}, "events", "path fade, intact arm"),
    (r"Fig.~\mainFigActThree b", "act3/b_obs.csv", {"metric": "drank_8", "contrast": "treated mean"}, "n",
     "observation patch, patched events"),
]


def map_of(run):
    m = re.search(r"(structds|unstr)_tiles\d{4}", run)
    if m is None:
        raise SystemExit(f"no map in run name {run!r}")
    return MAPS[m.group(0)]


def counts(d, filt, col, path):
    """Events per map, need and seed for one spec; stops when a filter matches nothing or a seed is missing."""
    d = d.assign(map=d.run.map(map_of))
    for k, v in filt.items():
        if k not in d:
            raise SystemExit(f"{path}: no column {k!r}")
        d = d[d[k].isin(v)] if isinstance(v, list) else d[d[k] == v]
    if d.empty:
        raise SystemExit(f"{path}: no rows for {filt}")
    if "ckp" in d and set(d.ckp.unique()) != {2000}:
        raise SystemExit(f"{path}: checkpoints {sorted(d.ckp.unique())}, expected 2000 only")
    keys = ["map", "need", "seed"]
    n = d.groupby(keys)[col].sum().astype(int).reset_index(name="events")
    for (m, need), g in n.groupby(["map", "need"]):
        if sorted(g.seed) != SEEDS:
            raise SystemExit(f"{path}: {m} {need} has seeds {sorted(g.seed)}, expected {SEEDS}")
    return n


def rows(figdata):
    out = []
    for panels, f, filt, col, what in SPECS:
        path = os.path.join(figdata, f)
        if not os.path.exists(path):
            raise SystemExit(f"missing figure data {path}")
        n = counts(pd.read_csv(path), filt, col, path)
        for (m, need), g in n.groupby(["map", "need"]):
            out.append({"panels": panels, "design": what, "file": f, "map": m, "need": need, "seeds": len(g),
                        "events_min": int(g.events.min()), "events_max": int(g.events.max()),
                        "events_total": int(g.events.sum())})
    r = pd.DataFrame(out)
    r["_s"] = r.panels.map([s[0] for s in SPECS].index)
    r["_m"] = r["map"].map(MAP_ORDER.index)
    r["_n"] = r.need.map(NEED_ORDER.index)
    return r.sort_values(["_s", "_m", "_n"]).drop(columns=["_s", "_m", "_n"]).reset_index(drop=True)


def tex(r):
    lines = [r"{\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\begin{longtable}{llrr}",
             r"\caption{\textbf{Events by need in the panels that split agents by need} (update 2{,}000, five seeds per"
             r" map). Events per seed: the fewest and most over the five seeds; total: their sum. Counted from the data"
             r" each panel is drawn from: for the fades the intact arm, for the rotation all rotation bins, for the"
             r" observation patch the patched events. Every event is one moment of one agent; the error bars of the"
             r" panels are over seeds, so a need with fewer events per seed has a noisier seed mean. Generated by"
             r" \texttt{sample\_by\_need.py} from the figure data.}\label{tab:supp_need_samples}\\",
             r"\toprule", r"Map & Need & Events per seed & Total \\", r"\midrule", r"\endfirsthead",
             r"\toprule", r"Map & Need & Events per seed & Total \\", r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    for (panels, design), g in r.groupby(["panels", "design"], sort=False):
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textbf{{{panels}}}: {design}}} \\")
        last = None
        for x in g.itertuples():
            cell = x.map if x.map != last else ""
            last = x.map
            lines.append(rf"\quad {cell} & {NEED_LABEL[x.need]} & {x.events_min:,}--{x.events_max:,} & {x.events_total:,} \\")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figdata", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-tex", required=True)
    args = ap.parse_args(argv)
    r = rows(args.figdata)
    r.to_csv(args.out_csv, index=False)
    with open(args.out_tex, "w") as fh:
        fh.write(tex(r))
    print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
