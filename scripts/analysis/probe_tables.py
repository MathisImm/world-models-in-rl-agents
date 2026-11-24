"""The supplement's probe tables (A1): gain and errors per map, target and age at update 2,000, with seed ranges.

    probe_tables.py --results <Paper/paper_results> --out-tex <tables .tex> --kinds gain[,errors] [--out-csv <long csv>]

Reads the collected probe rounds at 2,000 (m1_memory_B, m1_memoryless, m1_home_water, a1_probe_tables, a1_u45_easy;
MANIFEST.csv)
through seed_summary.summarise and probe_summary.gains - the numbers of the items' own summaries - for the position
family beyond the current view and the memory targets beyond buffers of the last 8, 16 and 32 views. Per part and
baseline up to two longtables, chosen with --kinds: the gain as mean (min-max) over seeds, and the mean errors behind
it (c plus the baseline against the shuffled control, tiles). The supplement prints the gains; the errors are in the
long csv (--out-csv), the source data (Mathis, 24 Nov). Columns are maps with their number of seeds; a cell with fewer seeds than its
map (a seed withheld by the tables' rules: tiny split or a broken control) carries a dagger, a cell with no reportable
seed a dash. A part or baseline a map was not probed with is reported as absent in the script's output, never filled.
Missing items stop the script (2026-10-13; results_skeleton.md, A1).
"""
import argparse
import importlib.util
import os
import sys

import pandas as pd

_nf_spec = importlib.util.spec_from_file_location(
    "numfmt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "numfmt.py"))
nf = importlib.util.module_from_spec(_nf_spec)
_nf_spec.loader.exec_module(nf)   # the paper's one rounding rule (half-up), shared with check_claims.py

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ps, ss = _module("probe_summary"), _module("seed_summary")
# map label as seed_summary.map_of gives it -> (column header, order)
MAPS = {"structds_tiles0064": "s64", "structds_tiles0045": "s45", "unstr_tiles0064": "u64", "unstr_tiles0045": "u45",
        "structds_tiles0016": "s16", "orig_easy_h64": "Easy", "orig_hard_h64": "Hard",
        "structds_tiles0064_nomem": "memoryless"}
# two column groups per table, so each fits the text width: the confirmation maps with the memoryless control, then
# the other maps probed at 2,000
GROUPS = (("", ("structds_tiles0064", "structds_tiles0045", "unstr_tiles0064", "unstr_tiles0045",
                "structds_tiles0064_nomem")),
          ("_other", ("structds_tiles0016", "orig_easy_h64", "orig_hard_h64")))
ROUNDS = (("main", "act1", "m1_memory_B", "probe_round2000_fa99519"),
          ("main", "act1", "m1_memoryless", "probe_round_nomem2000_73fe140"),
          ("main", "act1", "m1_home_water", "probe_home_0ad4f63"),   # the main water, B and memoryless (17 Oct)
          ("appendix", "A1_probe_trust", "a1_probe_tables", "probe_round2000_fa99519"),
          ("appendix", "A1_probe_trust", "a1_probe_tables", "probe_round2000_3800d74"),
          ("appendix", "A1_probe_trust", "a1_u45_easy", "probe_round_u45_2000_6dae119"),
          ("appendix", "A1_probe_trust", "a1_u45_easy", "probe_round_easy2000_b0be0cb"))
PARTS = (("position", "frame", "the current view"), ("memory", "buffer8", "the last 8 views"),
         ("memory", "buffer16", "the last 16 views"), ("memory", "buffer32", "the last 32 views"))
TARGETS = {"position": "position", "spawn_offset": "spawn offset", "spawn_position": "spawn cell",
           "past_offset_8": "8 steps back", "past_offset_16": "16 steps back", "past_offset_32": "32 steps back",
           "nearest_water": "nearest water", "nearest_foliage": "nearest foliage", "home_water": "main water"}


def collect(results):
    roots = []
    for section, place, item, folder in ROUNDS:
        root = os.path.join(results, section, place, item, "raw", folder)
        if not os.path.isdir(root):
            raise SystemExit(f"{root} missing: collect {item} first")
        roots.append(root)
    rows = []
    for part, baseline, _ in PARTS:
        for root in roots:
            if not os.path.isdir(os.path.join(root, part)):   # this round did not probe the part: absent, reported below
                continue
            loaded = ps.load([root], part)
            if f"c+{ps.BASELINES[baseline]}" not in set(loaded.input):   # nor this baseline
                continue
            g = ps.gains(loaded, part, baseline)
            if g.empty:
                continue
            s = ss.summarise(g)
            if s.empty:
                continue
            s = s[s["map"].isin(MAPS)]
            rows.append(s.assign(part=part, baseline=baseline))
    if not rows:
        raise SystemExit("no reportable gains in the probe rounds")
    d = pd.concat(rows, ignore_index=True)
    if d.duplicated(["part", "baseline", "map", "target", "age"]).any():
        raise SystemExit("a map, target and age appears in two probe rounds")
    return d


def num(x, short=False):
    """A gain for the table (numfmt: half-up, a typeset minus); short drops the leading zero (the ranges)."""
    return nf.fmt(x, nf.PLACES["gain"], leading_zero=not short)


def tables(d, kinds):
    out = []
    for part, baseline, label in PARTS:
        sub_all = d[(d.part == part) & (d.baseline == baseline)]
        if sub_all.empty:
            continue
        targets = [t for t in TARGETS if t in set(sub_all.target)]
        for kind in kinds:
            for suffix, group in GROUPS:
                sub = sub_all[sub_all["map"].isin(group)]
                maps = [m for m in group if m in set(sub["map"])]
                if not maps:
                    continue
                seeds = sub.groupby("map").seeds.max()
                head = "Target & Age & " + " & ".join(f"{MAPS[m]} ({int(seeds[m])})" for m in maps) + r" \\"
                if suffix:
                    cap = (rf"\textbf{{Probe {'gains' if kind == 'gain' else 'errors'} beyond {label}, update"
                           rf" 2{{,}}000, other maps.}} As the preceding table, for structured 16 and the Original Easy"
                           r" and Hard maps.")
                elif kind == "gain":
                    cap = (rf"\textbf{{Probe gains beyond {label}, update 2{{,}}000.}} The share of the error of the probe"
                           rf" on {label} with a shuffled state that the state removes, mean (min--max) over seeds;"
                           r" columns are maps (number of seeds); $\dagger$: fewer seeds (a seed withheld: fewer than"
                           r" 100 test records or a broken control); --: no reportable seed. The errors behind"
                           r" each gain are in the source data. Generated by \texttt{probe\_tables.py}.")
                else:
                    cap = (rf"\textbf{{Probe errors beyond {label}, update 2{{,}}000.}} Mean distance error (tiles) of"
                           rf" the probe on the state with {label} / on a shuffled state with {label}, the two errors"
                           r" behind the gains.")
                lines = [r"{\scriptsize\setlength{\tabcolsep}{3pt}",
                         r"\begin{longtable}{ll" + "c" * len(maps) + "}",
                         rf"\caption{{{cap}}}\label{{tab:supp_probe_{kind}_{baseline}{suffix}}}\\",
                         r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule",
                         r"\endhead", r"\bottomrule", r"\endlastfoot"]
                for t in [t for t in targets if t in set(sub.target)]:   # a target no map of the group has: no rows
                    for age in sorted(sub[sub.target == t].age.unique()):
                        cells = []
                        for m in maps:
                            r = sub[(sub.target == t) & (sub.age == age) & (sub["map"] == m)]
                            if r.empty:
                                cells.append("--")
                                continue
                            r = r.iloc[0]
                            if kind == "gain":
                                mark = r"$^\dagger$" if r.seeds < seeds[m] else ""
                                cells.append(f"{num(r['mean'])} ({num(r.lo, True)}--{num(r.hi, True)}){mark}"
                                             if r.seeds > 1 else f"{num(r['mean'])}{mark}")
                            else:
                                cells.append(f"{nf.fmt(r.err_c_x, nf.PLACES['tiles'])} / {nf.fmt(r.err_shuffled_x, nf.PLACES['tiles'])}")
                        lines.append(f"{TARGETS[t]} & {int(age)} & " + " & ".join(cells) + r" \\")
                lines += [r"\end{longtable}", "}", ""]
                out.append("\n".join(lines))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-tex", required=True)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--kinds", required=True, help="which tables to typeset: gain, errors or gain,errors")
    args = ap.parse_args(argv)
    kinds = args.kinds.split(",")
    if not kinds or set(kinds) - {"gain", "errors"} or len(set(kinds)) != len(kinds):
        raise SystemExit(f"--kinds must list gain and/or errors once each, not {args.kinds!r}")
    d = collect(args.results)
    with open(args.out_tex, "w") as fh:
        fh.write(tables(d, kinds))
    if args.out_csv:
        d.to_csv(args.out_csv, index=False)
    for part, baseline, _ in PARTS:
        sub = d[(d.part == part) & (d.baseline == baseline)]
        absent = [MAPS[m] for m in MAPS if m not in set(sub["map"])]
        print(f"{part} beyond {baseline}: {sub['map'].nunique()} maps, {len(sub)} cells"
              + (f"; not probed with this baseline: {', '.join(absent)}" if absent else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
