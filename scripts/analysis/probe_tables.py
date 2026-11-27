"""The supplement's probe tables (A1): gain and errors per map, target and age at update 2,000, with seed ranges.

    probe_tables.py --results <Paper/paper_results> --out-tex <tables .tex> --kinds gain[,errors] [--out-csv <long csv>]

Reads the collected probe rounds at 2,000 (m1_memory_B, m1_memoryless, m1_home_water, m1_memory_ages, a1_probe_tables,
a1_u45_easy;
MANIFEST.csv), with the memoryless control at age 256 from its own larger collection (m1_memoryless_256), as in the main
figure (figdata_act1.control_256; 26 Nov),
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
        "structds_tiles0064_nomem": "memoryless", "orig_easy_h64": "Easy", "orig_hard_h64": "Hard"}
# one table per part and baseline (26 Nov): the four map types with the memoryless control, and the Original maps only
# where a reported result reads them (position and path memory beyond the view and the last 8 views); structured 16
# backs no reported result and is left out
STUDY = ("structds_tiles0064", "structds_tiles0045", "unstr_tiles0064", "unstr_tiles0045", "structds_tiles0064_nomem")
ORIGINAL = ("orig_easy_h64", "orig_hard_h64")
COLUMNS = {("position", "frame"): STUDY + ORIGINAL, ("memory", "buffer8"): STUDY + ORIGINAL}


def columns(part, baseline):
    return COLUMNS.get((part, baseline), STUDY)
ROUNDS = (("main", "act1", "m1_memory_B", "probe_round2000_fa99519"),
          ("main", "act1", "m1_memoryless", "probe_round_nomem2000_73fe140"),
          ("main", "act1", "m1_home_water", "probe_home_0ad4f63"),   # the main water, B and memoryless (17 Oct)
          ("main", "act1", "m1_memory_ages", "probe_ages_66607ef"),  # B and memoryless at 128 and 256, as Fig. 1 (26 Nov)
          ("appendix", "A1_probe_trust", "a1_probe_tables", "probe_round2000_fa99519"),
          ("appendix", "A1_probe_trust", "a1_probe_tables", "probe_round2000_3800d74"),
          ("appendix", "A1_probe_trust", "a1_u45_easy", "probe_round_u45_2000_6dae119"),
          ("appendix", "A1_probe_trust", "a1_u45_easy", "probe_round_easy2000_b0be0cb"))
# (part, baseline, what the baseline holds, table key): the memory targets beyond the current view exist for structured
# 64 and the memoryless control only (Fig. 1b; 26 Nov)
PARTS = (("position", "frame", "the current view", "frame"), ("memory", "frame", "the current view", "memory_frame"),
         ("memory", "buffer8", "the last 8 views", "buffer8"), ("memory", "buffer16", "the last 16 views", "buffer16"),
         ("memory", "buffer32", "the last 32 views", "buffer32"))
# a part's probe folders: the memory targets beyond the current view at ages 16-64 sit in probe_ages' memory_view
FOLDERS = {"position": ("position",), "memory": ("memory", "memory_view")}
# the rows of the first column group that Fig. 1 draws, structured 64 and the memoryless control (fig_act1.py)
FIG1 = {("position", "frame"): (("position", "spawn_offset"), "a"),
        ("memory", "frame"): (("home_water", "nearest_foliage"), "b"),
        ("memory", "buffer8"): (("past_offset_8",), "c"), ("memory", "buffer32"): (("past_offset_32",), "c")}
# longer training (26 Nov): seed 1 at 2,000 against 5,000 beyond the last 32 views (the bound), on the maps probed at
# both updates; the density sweep round at 5,000 holds every sweep map, the table shows these
COMPARE_MAPS = ("structds_tiles0064", "structds_tiles0045", "unstr_tiles0064", "unstr_tiles0045")
COMPARE = ("memory", "buffer32")
SWEEP_ROUND = ("appendix", "A2_bound", "a2_sweep5000", "probe_round_d4dabde")
SWEEP_MAPS = {f"structds_tiles{n:04d}": f"s{n}" for n in (16, 23, 32, 45, 64)}
SWEEP_MAPS.update({f"unstr_tiles{n:04d}": f"u{n}" for n in (23, 32, 45, 64, 128, 256)})
TARGETS = {"position": "position", "spawn_offset": "spawn offset", "spawn_position": "spawn cell",
           "past_offset_8": "8 steps back", "past_offset_16": "16 steps back", "past_offset_32": "32 steps back",
           "nearest_water": "nearest water", "nearest_foliage": "nearest foliage", "home_water": "main water"}


# the memoryless control at age 256 comes from its own collection (every seed reaches 100 test records there), as in
# Fig. 1 (figdata_act1.control_256); the fits of the 2,000 pools at 256 are dropped
CONTROL_256 = ("main", "act1", "m1_memoryless_256", "probe_nomem256_f3af173")
NOMEM = "structds_tiles0064_nomem"


def _root(results, section, place, item, folder):
    root = os.path.join(results, section, place, item, "raw", folder)
    if not os.path.isdir(root):
        raise SystemExit(f"{root} missing: collect {item} first")
    return root


def _gains(root, part, baseline):
    """The seed values of one root, part and baseline (probe_summary.gains) over the part's folders, or None where the
    root lacks them; a cell whose input pair this round did not fit ("missing") is absent, not withheld."""
    out = []
    for folder in FOLDERS[part]:
        if not os.path.isdir(os.path.join(root, folder)):   # this round did not probe the part: absent
            continue
        loaded = ps.load([root], folder)
        if f"c+{ps.BASELINES[baseline]}" not in set(loaded.input):   # nor this baseline
            continue
        g = ps.gains(loaded, part, baseline)
        out.append(g[~g.flag.astype(str).str.startswith("missing")])
    g = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return None if g.empty else g.assign(part=part, baseline=baseline)


def seed_values(results):
    """Every seed value behind the tables, withheld ones as gain NaN with their flag (probe_summary's rules), with the
    memoryless control at 256 swapped for its own collection. claims.py counts the withheld values from this."""
    roots = [_root(results, *r) for r in ROUNDS]
    c256 = _root(results, *CONTROL_256)
    rows, new = [], []
    for part, baseline, _, _ in PARTS:
        for root in roots:
            g = _gains(root, part, baseline)
            if g is not None:
                rows.append(g)
        g = _gains(c256, part, baseline)
        if g is None:
            raise SystemExit(f"{c256}: no {part} fits beyond {baseline} for the control at 256")
        new.append(g)
    if not rows:
        raise SystemExit("no reportable gains in the probe rounds")
    d = pd.concat(rows, ignore_index=True)
    new = pd.concat(new, ignore_index=True)
    labels = new.run.apply(ss.map_of)
    if set(labels) != {NOMEM} or set(new.age) != {256}:
        raise SystemExit(f"{c256} holds fits other than the memoryless control at 256: {sorted(set(labels))}")
    shown = [m in columns(p, b) for m, p, b in zip(d.run.apply(ss.map_of), d.part, d.baseline)]
    d = d[shown]   # only the columns the tables show (claims.py counts withheld values from this)
    old = (d.run.apply(ss.map_of) == NOMEM) & (d.age == 256)
    d = pd.concat([d[~old], new], ignore_index=True)
    if d.duplicated(["part", "baseline", "run", "target", "age"]).any():
        raise SystemExit("a run, target and age appears in two probe rounds")
    return d


def sweep_values(results):
    """The seed values of the density sweep at 5,000 (seed 1), withheld ones as gain NaN."""
    root = _root(results, *SWEEP_ROUND)
    rows = [g for part, baseline, _, _ in PARTS if (g := _gains(root, part, baseline)) is not None]
    if not rows:
        raise SystemExit(f"{root}: no probe fits")
    d = pd.concat(rows, ignore_index=True)
    labels = set(d.run.apply(ss.map_of))
    updates = set(pd.concat([ps.load([root], part).ckp for part in ("position", "memory")]))
    if labels != set(SWEEP_MAPS) or updates != {5000}:
        raise SystemExit(f"{root}: expected the sweep maps at 5,000, got {sorted(labels)}, updates {sorted(updates)}")
    if d.duplicated(["part", "baseline", "run", "target", "age"]).any():
        raise SystemExit("a run, target and age appears twice in the sweep round")
    return d


def compare_values(results):
    """Seed 1 beyond the last 32 views on COMPARE_MAPS at 2,000 (seed_values) and 5,000 (sweep_values), at the ages
    probed at both, with an "update" column; withheld ones as gain NaN."""
    part, baseline = COMPARE
    out = []
    for update, v in ((2000, seed_values(results)), (5000, sweep_values(results))):
        v = v[(v.part == part) & (v.baseline == baseline)].assign(map=lambda x: x.run.apply(ss.map_of))
        v = v[v["map"].isin(COMPARE_MAPS) & v.run.str.match(r".*_s1(_\d+)?$")]
        if set(v["map"]) != set(COMPARE_MAPS):
            raise SystemExit(f"update {update}: seed 1 beyond 32 views missing on {set(COMPARE_MAPS) - set(v['map'])}")
        out.append(v.assign(update=update))
    d = pd.concat(out, ignore_index=True)
    both = set.intersection(*(set(zip(g.target, g.age)) for _, g in d.groupby("update")))   # probed at both updates
    d = d[[(t, a) in both for t, a in zip(d.target, d.age)]]
    if d.duplicated(["update", "map", "target", "age"]).any():
        raise SystemExit("seed 1 appears twice for a map, target and age")
    why = d[d.gain.isna()].flag.astype(str)
    if not why.str.contains("test records").all():
        raise SystemExit(f"a value withheld for another reason than too few test records: {sorted(set(why))[:3]}")
    return d


def compare_table(d):
    """One table: rows target x age, per map seed 1 at 2,000 and 5,000."""
    maps = [m for m in COMPARE_MAPS if m in set(d["map"])]
    head = ("Target & Age & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{MAPS[m]}}}" for m in maps) + r" \\" + "\n"
            + " & & " + " & ".join("2{,}000 & 5{,}000" for _ in maps) + r" \\")
    rows, withheld = [], False
    for t in [t for t in TARGETS if t in set(d.target)]:
        for age in sorted(d[d.target == t].age.unique()):
            cells = []
            for m in maps:
                for update in (2000, 5000):
                    r = d[(d.target == t) & (d.age == age) & (d["map"] == m) & (d["update"] == update)]
                    if r.empty:
                        raise SystemExit(f"no seed-1 fit for {m} {t} {age} at {update}")
                    g = r.gain.iloc[0]
                    withheld |= g != g
                    cells.append(WITHHELD if g != g else num(g))
            rows.append(f"{TARGETS[t]} & {int(age)} & " + " & ".join(cells) + r" \\")
    _, baseline = COMPARE
    cap = (r"\textbf{Longer training: probe gains beyond the last 32 views, seed 1 at updates 2{,}000 and 5{,}000.}"
           r" The share of the error of the probe on the last 32 views with a shuffled state that the state removes, on"
           r" the maps probed at both updates. These gains are not matched for trip length, which changes with training:"
           r" they show what the state still holds at 5{,}000, not how it changed. How it changed is read from a"
           r" different measure, the gain beyond the last 8 views at equal true distance, drawn in"
           r" Fig.~\mainFigActOne{}d and Fig.~\ref{fig:supp_training}a"
           + (rf"; {WITHHELD}: withheld, fewer than {ps.MIN_TEST_RECORDS} test records (Section~\ref{{supp:probe_trust}})"
              if withheld else "")
           + r". The errors behind each gain are in the source data.")
    return "\n".join([r"{\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{ll" + "c" * (2 * len(maps)) + "}",
                      rf"\caption{{{cap}}}\label{{tab:supp_probe_longer}}\\", r"\toprule", head, r"\midrule",
                      r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endlastfoot"]
                     + rows + [r"\end{longtable}", "}", ""])


def collect(results, values=None, maps=MAPS):
    v = seed_values(results) if values is None else values
    rows = []
    for (part, baseline), g in v.groupby(["part", "baseline"], sort=False):
        s = ss.summarise(g.drop(columns=["part", "baseline"]))
        if s.empty:
            continue
        rows.append(s[s["map"].isin(maps)].assign(part=part, baseline=baseline))
        # cells whose every seed is withheld: kept with no seed, so the table can say why the cell is empty
        lost = g.assign(map=g.run.apply(ss.map_of)).groupby(["map", "target", "age"]).gain.apply(
            lambda x: x.isna().all())
        lost = lost[lost].reset_index()[["map", "target", "age"]]
        lost = lost[lost["map"].isin(maps)]
        why = g[g.gain.isna() & g.run.apply(ss.map_of).isin(maps)].flag.astype(str)
        if not why.str.contains("test records").all():   # the tables' mark for an empty cell names this one reason
            raise SystemExit(f"a value withheld for another reason than too few test records: {sorted(set(why))[:3]}")
        if not lost.empty:
            rows.append(lost.assign(seeds=0, part=part, baseline=baseline))
    d = pd.concat(rows, ignore_index=True)
    if d.duplicated(["part", "baseline", "map", "target", "age"]).any():
        raise SystemExit("a map, target and age appears in two probe rounds")
    return d


def num(x, short=False):
    """A gain for the table (numfmt: half-up, a typeset minus); short drops the leading zero (the ranges)."""
    return nf.fmt(x, nf.PLACES["gain"], leading_zero=not short)


WITHHELD = r"$<$100"   # a cell whose every seed has too few test records (probe_summary.MIN_TEST_RECORDS)
if WITHHELD != rf"$<${ps.MIN_TEST_RECORDS}":
    raise SystemExit("WITHHELD must name probe_summary.MIN_TEST_RECORDS")


SUBJECT = {("position", "frame"): ": where the agent is", ("memory", "frame"): ": the offsets out of view"}


def caption(kind, label, rows, empty=(), part=None, baseline=None, shown=()):
    """The caption of one table; its key explains only the marks the table's rows use (26 Nov). empty: why cells are
    dashes, "withheld" (every seed withheld) and/or "absent" (the map was not probed at this age). It points to the rows
    Fig. 1 draws and, where the table has several map types, says the raw gains are not compared between them."""
    what = "gains" if kind == "gain" else "errors"
    title = rf"\textbf{{Probe {what} beyond {label}{SUBJECT.get((part, baseline), '')}, update 2{{,}}000.}}"
    if kind == "gain":
        body = (rf" The share of the error of the probe on {label} with a shuffled state that the state removes, mean"
                r" (min--max) over seeds; columns are maps (number of seeds).")
    else:
        body = (rf" Mean distance error (tiles) of the probe on the state with {label} / on a shuffled state with"
                rf" {label}, the two errors behind the gains.")
    fig = ""
    if kind == "gain" and len([m for m in shown if m != NOMEM]) > 1:   # several map types in this table
        fig += (r" The gains are not matched for trip length, which differs between maps: they show what the state holds"
                r" on each map, while the map types are compared at equal true distance (Fig.~\mainFigActOne{}e).")
    if kind == "gain" and (part, baseline) in FIG1:
        targets, panel = FIG1[(part, baseline)]
        names = " and ".join(TARGETS[t] for t in targets)
        fig += (rf" The {names} rows of s64 and the memoryless control are Fig.~\mainFigActOne{{}}{panel}.")
    key = []
    if any(r"$^\dagger$" in r for r in rows):
        key.append(r"$\dagger$: fewer seeds than the map has (a seed withheld)")
    if "withheld" in empty:
        key.append(rf"{WITHHELD}: every seed withheld, fewer than {ps.MIN_TEST_RECORDS} test records")
    if "absent" in empty:
        key.append("--: not probed at this age")
    withheld = "withheld" in empty or any(r"$^\dagger$" in r for r in rows)
    tail = (" " + "; ".join(key) + (r"; withheld values: Section~\ref{supp:probe_trust}" if withheld else "")
            + ".") if key else ""
    if kind == "gain":
        tail += r" The errors behind each gain are in the source data."
    return title + body + fig + tail


def tables(d, kinds):
    out = []
    for part, baseline, label, tkey in PARTS:
        sub_all = d[(d.part == part) & (d.baseline == baseline)]
        if sub_all.empty:
            continue
        targets = [t for t in TARGETS if t in set(sub_all.target)]
        for kind in kinds:
            for group in (columns(part, baseline),):
                sub = sub_all[sub_all["map"].isin(group)]
                maps = [m for m in group if m in set(sub["map"])]
                if not maps:
                    continue
                seeds = sub.groupby("map").seeds.max()
                head = "Target & Age & " + " & ".join(f"{MAPS[m]} ({int(seeds[m])})" for m in maps) + r" \\"
                rows, empty = [], set()
                for t in [t for t in targets if t in set(sub.target)]:   # a target no map of the group has: no rows
                    for age in sorted(sub[sub.target == t].age.unique()):
                        cells = []
                        for m in maps:
                            r = sub[(sub.target == t) & (sub.age == age) & (sub["map"] == m)]
                            if r.empty:
                                cells.append("--")
                                empty.add("absent")
                                continue
                            r = r.iloc[0]
                            if r.seeds == 0:
                                cells.append(WITHHELD)
                                empty.add("withheld")
                                continue
                            if kind == "gain":
                                mark = r"$^\dagger$" if r.seeds < seeds[m] else ""
                                cells.append(f"{num(r['mean'])} ({num(r.lo, True)}--{num(r.hi, True)}){mark}"
                                             if r.seeds > 1 else f"{num(r['mean'])}{mark}")
                            else:
                                cells.append(f"{nf.fmt(r.err_c_x, nf.PLACES['tiles'])} / {nf.fmt(r.err_shuffled_x, nf.PLACES['tiles'])}")
                        rows.append(f"{TARGETS[t]} & {int(age)} & " + " & ".join(cells) + r" \\")
                sep = "1.5pt" if len(maps) > 5 else "3pt"   # seven columns fit the text width only this tight
                lines = [rf"{{\scriptsize\setlength{{\tabcolsep}}{{{sep}}}",
                         r"\begin{longtable}{ll" + "c" * len(maps) + "}",
                         rf"\caption{{{caption(kind, label, rows, empty, part, baseline, maps)}}}"
                         rf"\label{{tab:supp_probe_{kind}_{tkey}}}\\",
                         r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule",
                         r"\endhead", r"\bottomrule", r"\endlastfoot"] + rows + [r"\end{longtable}", "}", ""]
                out.append("\n".join(lines))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-tex", required=True)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--longer-tex", default=None, help="also typeset seed 1 at 2,000 against 5,000 into this file")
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
    if args.longer_tex:
        c = compare_values(args.results)
        with open(args.longer_tex, "w") as fh:
            fh.write(compare_table(c))
        print(f"seed 1 at 2,000 and 5,000: {len(c)} values, {int(c.gain.isna().sum())} withheld")
    for part, baseline, _, _ in PARTS:
        sub = d[(d.part == part) & (d.baseline == baseline)]
        absent = [MAPS[m] for m in columns(part, baseline) if m not in set(sub["map"])]
        print(f"{part} beyond {baseline}: {sub['map'].nunique()} maps, {len(sub)} cells"
              + (f"; not probed with this baseline: {', '.join(absent)}" if absent else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
