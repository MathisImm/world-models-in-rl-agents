"""The intervention files behind the reported results, and which of them a main-text result reads.

    used_interventions.py --results <Paper/paper_results> --paper <manuscript folder> --workers N --out <csv>

Builds, without writing anything into the results, every figure-data output (figdata_act1/2/3.py, one output at a time),
every text-data table (textdata.py) and the claims of each document (main.tex, then supplement_body.tex), and records
with an audit hook which result files each of them opens. A figure-data output counts as used when a figure script reads
it (static: its name in the script's code, outside comments) or a claim does; it counts as main when a main figure
(fig1, fig_act1-3, fig5_methods) or a main.tex claim reads it. An intervention file (under raw/interventions/) is used
when a used output, a used text-data table or a claim reads it, and main when a main output, table or claim does.
Writes <out>: path (relative to the results), main (True/False). The sample-size table (sample_tables.py --used) lists
runs from it and marks the main ones (26 Nov 2026). About 20 minutes; reads only.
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


def install(root, trace):
    root = os.path.realpath(root)

    def hook(event, payload):
        if event != "open" or not isinstance(payload[0], (str, bytes, os.PathLike)):
            return
        mode = str(payload[1] or "r")
        if any(c in mode for c in "wax+"):
            return
        p = os.path.realpath(os.fsdecode(payload[0]))
        if p.endswith(".csv") and p.startswith(root + os.sep):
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


def resolve(trace):
    t = pd.read_csv(trace, sep="\t", names=["reader", "path"]).drop_duplicates()
    raw = t[t.path.str.contains("/raw/interventions/")]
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    fd, trace = tempfile.mkstemp(suffix=".tsv")
    os.close(fd)
    install(args.results, trace)
    trace_figdata(args.results, args.workers)
    trace_textdata(args.results)
    trace_claims(args.results, args.paper)
    out = resolve(trace)
    os.remove(trace)
    if out.empty:
        raise SystemExit("no intervention file read")
    out.to_csv(args.out, index=False)
    print(f"{len(out)} intervention files used, {int(out.main.sum())} by a main-text result -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
