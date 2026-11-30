"""The intervention files behind the reported results, and which of them a main-text result reads.

    used_interventions.py --results <Paper/paper_results> --paper <manuscript folder> --workers N --scope S --out <csv>

Builds, without writing anything into the results, every figure-data output (figdata_act1/2/3.py, one output at a time),
every text-data table (textdata.py) and the claims of each document (main.tex, then supplement_body.tex), and records
with an audit hook which result files each of them opens. A figure-data output counts as used when a figure script reads
it (static: its name in the script's code, outside comments) or a claim does; it counts as main when a main figure
(fig1, fig_act1-3, fig5_methods) or a main.tex claim reads it. An intervention file (under raw/interventions/) is used
when a used output, a used text-data table or a claim reads it, and main when a main output, table or claim does.
Writes <out>: path (relative to the results), main (True/False). The sample-size table (sample_tables.py --used) lists
runs from it and marks the main ones (26 Nov 2026). About 20 minutes; reads only.

--scope interventions: the intervention files under raw/interventions/ (the sample-size table). --scope all (27 Nov
2026): every result file under raw/ that a used reader opens, of any type (probe outputs, read-outs, job logs), so that
the result folders - and through them the collections - behind the reported results can be listed. With --scope all
the supplementary tables (the result-reading generators of build_supplement.sh, and the derived files claims read:
probe_cells_2000, edit_limit_shares, replay_agreement) are traced as well, each as a supplementary reader (28 Nov 2026).
"""
import argparse
import glob
import importlib
import importlib.util
import os
import re
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "..", "figures")
sys.path.insert(0, FIGURES)
sys.path.insert(0, HERE)
LABEL = ["none"]   # the reader being traced; forked workers inherit it
MAIN_FIGURES = {"act1": ["fig_act1.py", "fig1.py", "fig5_methods.py"], "act2": ["fig_act2.py", "fig5_methods.py"],
                "act3": ["fig_act3.py", "fig1.py", "fig5_methods.py"]}
SUPP_FIGURES = {"act1": ["figS_bound.py", "figS_behaviour.py", "figS_training.py", "figS_maps.py"],
                "act2": ["figS_act2.py"], "act3": ["figS_act3.py"]}


def code(path):
    with open(path) as fh:
        return "\n".join(line for line in fh.read().split("\n") if not line.strip().startswith("#"))


def read_by(script, name):
    path = os.path.join(FIGURES, script)
    return os.path.exists(path) and re.search(r"[\"'/]" + re.escape(name) + r"(\.csv)?[\"']", code(path)) is not None


def install(root, trace, any_type):
    root = os.path.realpath(root)

    def hook(event, payload):
        if event != "open" or not isinstance(payload[0], (str, bytes, os.PathLike)):
            return
        mode = str(payload[1] or "r")
        if any(c in mode for c in "wax+"):
            return
        p = os.path.realpath(os.fsdecode(payload[0]))
        if (any_type or p.endswith(".csv")) and p.startswith(root + os.sep):
            with open(trace, "a") as fh:   # mode "a": not recorded
                fh.write(f"{LABEL[0]}\t{os.path.relpath(p, root)}\n")

    sys.addaudithook(hook)


def trace_figdata(results, workers):
    import figdata_units as fu
    for act in ("act1", "act2", "act3"):
        mod = importlib.import_module(f"figdata_{act}")
        outputs = mod.outputs(results)
        for name, (units, combine) in outputs.items():
            LABEL[0] = f"figdata/{act}/{name}.csv"
            combine(fu.compute(units, workers) if units else {})


def trace_textdata(results):
    td = importlib.import_module("textdata")
    for name, fn in td.TABLES.items():
        LABEL[0] = f"textdata/{name}.csv"
        fn(results)


def trace_claims(results, paper):
    pattern = re.compile(r"\\claim\{([^}]+)\}")
    for doc, tex in (("main", "main.tex"), ("supp", "supplement_body.tex")):
        spec = importlib.util.spec_from_file_location("claims", os.path.join(HERE, "claims.py"))
        claims = importlib.util.module_from_spec(spec)   # a fresh module: its caches do not carry over
        spec.loader.exec_module(claims)
        with open(os.path.join(paper, tex)) as fh:
            keys = sorted(set(pattern.findall(fh.read())))
        LABEL[0] = f"claims:{doc}"
        for k in keys:
            claims.CLAIMS[k][2](results)


def table_runs(results, out):
    """(name, module, argv) of each supplementary table generator, as build_supplement.sh runs it, writing into <out>."""
    r = results
    fade = []
    for item in ("m2_path_fade", "m2_path_fade_maps", "m2_home_fade", "m2_home_fade_consumption", "m2_home_fade_needs",
                 "m2_use_training", "m2_use_1000", "m2_use_training_maps"):
        fade += ["--group", f"{item}={r}/main/act2/{item}/raw/**/*fade*.csv"]
    return [
        ("supp_body_readouts", "body_readouts", ["--readouts-dir", f"{r}/appendix/act3/a_body_readouts/raw",
                                                 "--out-csv", f"{out}/b.csv", "--out-tex", f"{out}/b.tex"]),
        ("supp_probes", "probe_tables", ["--results", r, "--out-tex", f"{out}/p.tex", "--kinds", "gain",
                                         "--out-csv", f"{out}/probe_cells_2000.csv", "--longer-tex", f"{out}/pl.tex"]),
        ("supp_behaviour_training", "behaviour_curve",
         sorted(glob.glob(f"{r}/main/act1/m1_training/raw/behaviour_curve_222d629/*_excursions.csv"))
         + ["--metrics", "share_returned,share_drank_elsewhere,share_ended,efficiency,retrace_share",
            "--tex", f"{out}/bt.tex"]),
        ("supp_map_choice", "feasibility_table",
         ["--data-dir", f"{r}/appendix/A7_environment/a7_map_choice/raw/feasibility_c2ad7c9", "--runs",
          "mt2_s64_structds_tiles0064_s1,mt2_s64_structds_tiles0045_s1,mt2_s64_structds_tiles0032_s1,"
          "mt2_s64_unstr_tiles0256_s1,mt2_s64_unstr_tiles0128_s1,mt2_s64_unstr_tiles0064_s1,"
          "mt2_s64_unstr_tiles0045_s1,mt2_s64_unstr_tiles0023_s1", "--chosen",
          "mt2_s64_structds_tiles0064_s1,mt2_s64_structds_tiles0045_s1,mt2_s64_unstr_tiles0064_s1,"
          "mt2_s64_unstr_tiles0045_s1", "--out-tex", f"{out}/m.tex"]),
        ("edit_limit_shares", "edit_limit_shares", ["--without-skip-file", "exclude", "--out-csv", f"{out}/e.csv"] + fade),
        ("replay_agreement", "replay_agreement", ["--out-csv", f"{out}/r.csv", "--group",
                                                  f"m3_prereturn_trip={r}/main/act3/m3_prereturn_trip/raw/**/"
                                                  "*_water_thirst_lead12*.csv"]),
        ("supp_crosstalk", "crosstalk_table",
         ["--csv", f"{r}/appendix/act2/a2_edit_crosstalk/raw/edit_crosstalk_893548e/edit_crosstalk.csv",
          "--out-tex", f"{out}/x.tex"]),
    ]


def trace_tables(results):
    """The supplementary tables and the derived files claims read; the commands must match build_supplement.sh."""
    with tempfile.TemporaryDirectory() as out:
        for name, module, argv in table_runs(results, out):
            LABEL[0] = f"tables/{name}"
            mod = importlib.import_module(module)
            mod.main(argv)


def resolve(trace, scope):
    t = pd.read_csv(trace, sep="\t", names=["reader", "path"]).drop_duplicates()
    raw = t[t.path.str.contains("/raw/interventions/" if scope == "interventions" else "/raw/")]
    used, main = set(), set()
    for reader, g in raw.groupby("reader"):
        if reader.startswith("figdata/"):
            act, name = reader.split("/")[1], reader.split("/")[2][:-4]
            claims_read = t[(t.path == reader) & t.reader.str.startswith("claims:")].reader
            is_main = any(read_by(s, name) for s in MAIN_FIGURES[act]) or (claims_read == "claims:main").any()
            is_used = is_main or any(read_by(s, name) for s in SUPP_FIGURES[act]) or len(claims_read) > 0
        elif reader.startswith("textdata/"):
            name = reader.split("/")[1][:-4]
            claims_read = t[(t.path == reader) & t.reader.str.startswith("claims:")].reader
            fig = [s for a in SUPP_FIGURES.values() for s in a] + [s for a in MAIN_FIGURES.values() for s in a]
            in_main_fig = any(read_by(s, name) for a in MAIN_FIGURES.values() for s in a)
            is_main = in_main_fig or (claims_read == "claims:main").any()
            is_used = is_main or len(claims_read) > 0 or any(read_by(s, name) for s in fig)
        elif reader.startswith("claims:"):
            is_main, is_used = reader == "claims:main", True
        elif reader.startswith("tables/"):   # supplementary tables, and derived files read by claims
            name = reader.split("/")[1]
            claims_read = t[t.path.str.endswith(f"{name}.csv") & t.reader.str.startswith("claims:")].reader
            is_main, is_used = (claims_read == "claims:main").any(), True
        else:
            raise SystemExit(f"a read outside any traced reader: {reader} {g.path.iloc[0]}")
        if is_used:
            used |= set(g.path)
        if is_main:
            main |= set(g.path)
    return pd.DataFrame({"path": sorted(used), "main": [p in main for p in sorted(used)]})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--scope", required=True, choices=["interventions", "all"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    fd, trace = tempfile.mkstemp(suffix=".tsv")
    os.close(fd)
    install(args.results, trace, args.scope == "all")
    trace_figdata(args.results, args.workers)
    trace_textdata(args.results)
    if args.scope == "all":
        trace_tables(args.results)
    trace_claims(args.results, args.paper)
    out = resolve(trace, args.scope)
    os.remove(trace)
    if out.empty:
        raise SystemExit(f"no result file read ({args.scope})")
    out.to_csv(args.out, index=False)
    print(f"{len(out)} files used ({args.scope}), {int(out.main.sum())} by a main-text result -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
