"""The path fade by trip phase, need and checkpoint: the supplement's table behind "in every phase of a trip".

    path_fade_phase.py --results <Paper/paper_results> --out-csv <rows csv> --out-tex <table .tex>
    path_fade_phase.py --rows <rows csv from a previous run> --out-tex <table .tex>

The runs of Fig. 3d (structured 64, five seeds, updates 200, 400, 1,000 and 2,000; the shards figdata_act2.py reads),
each pooled over its shards (necessity.pooled_runs; holds ended at the dose cap and shadow-drift events kept, as in every
reported read), split by trip phase at the event (path_fade.trip_phase: outbound, inbound, no main water yet) and read
by path_fade.summarise at follow step 8: the share of forward progress the trace accounts for (scramble floor) and the
events per arm, per need (fed agents too, in the rows). The table gives, per checkpoint and phase, the share as mean
(min-max) over seeds for thirsty and hungry agents - fed agents are mostly walking back already, so there is no forward
progress to account for and Fig. 3 leaves them out of the share as well; a cell is left out (--) where the share is
undefined on a seed, and the number of seeds behind each cell is given when fewer than five. --rows rebuilds the table
from the saved rows. Missing files stop the script (2026-10-13; results tree II.1, the phase table of results_skeleton.md).
"""
import argparse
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
FIGS = os.path.join(os.path.dirname(HERE), "figures")


def _module(name, folder):
    spec = importlib.util.spec_from_file_location(name, os.path.join(folder, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


pf, nec = _module("path_fade", HERE), _module("necessity", HERE)
STEP = 8
SHARE = "share accounted (scramble floor)"
NEEDS = ("thirsty", "hungry")   # the table's columns; the rows keep fed agents
CKPS = (200, 400, 1000, 2000)


def sources(results):
    """(ckp, seed) -> the run's shards, as figdata_act2.py reads them for Fig. 3b and 3d."""
    item = lambda section, place, name: os.path.join(results, section, place, name, "raw", "interventions")
    for args in (("main", "act2", "m2_path_fade"), ("main", "act2", "m2_use_1000"), ("main", "act2", "m2_use_training")):
        if not os.path.isdir(item(*args)):
            raise SystemExit(f"{item(*args)} missing: collect {args[2]} first")
    pfd = os.path.join(item("main", "act2", "m2_path_fade"), "trained2000_fa99519")
    u1000 = os.path.join(item("main", "act2", "m2_use_1000"), "update1000_fades_9fd6905")
    use = item("main", "act2", "m2_use_training")
    out = {}
    for ckp in CKPS:
        for s in range(1, 6):
            run, c6 = f"mt2_s64_structds_tiles0064_s{s}", f"{ckp:06d}"
            if ckp == 2000:
                src = pfd
            elif ckp == 1000:
                src = u1000
            elif s == 1:
                src = os.path.join(use, "peak_B200_3bb7060" if ckp == 200 else "peak_body_509ef6e")
            else:
                src = os.path.join(use, "trainlen_use_f833075")
            shards = sorted(f for f in os.listdir(src) if f.startswith(f"{run}_{c6}_path_fade_shard") and f.endswith(".csv"))
            if len(shards) < 4:
                raise SystemExit(f"{src}: expected at least 4 path-fade shards of {run} at {ckp}, found {len(shards)}")
            out[(ckp, s)] = [os.path.join(src, f) for f in shards]
    return out


def rows(results):
    rng = np.random.default_rng(0)
    out = []
    for (ckp, seed), shards in sources(results).items():
        runs = nec.pooled_runs(shards)
        if len(runs) != 1:
            raise SystemExit(f"expected one run in {shards[0]}, got {[r for r, _ in runs]}")
        name, d = runs[0]
        d, _ = nec.ended_holds(d, "keep", name)
        d = nec.shadow_drift(d, "keep", name)
        phase = pf.trip_phase(d)
        for p_ in pf.PHASES:
            part = d[phase == p_]
            if part.empty:
                continue
            t = pd.DataFrame(pf.summarise(part, [STEP], rng, f"{name} [{p_}]"))
            t = t[(t.metric == "forward") & (t.step == STEP) & (t.arm == SHARE)]
            for r in t.itertuples():
                out.append({"ckp": ckp, "seed": seed, "phase": p_, "need": r.need, "share": r.value,
                            "ci_low": r.ci_low, "ci_high": r.ci_high, "events": r.events})
        print(f"{name} at {ckp}: done", flush=True)
    return pd.DataFrame(out)


def tex(d):
    head = r"Update & Phase & " + " & ".join(NEEDS) + r" \\"
    lines = [r"{\scriptsize\setlength{\tabcolsep}{4pt}", r"\begin{longtable}{rl" + "c" * len(NEEDS) + "}",
             r"\caption{\textbf{The path fade by trip phase.} The share of forward progress over 8 steps that the 8-step"
             r" trace accounts for (against the rotated trace as the floor), by the phase of the trip at the event"
             r" (outbound: farther from the main water than 8 steps earlier; inbound: nearer; no main water yet) and"
             r" need: mean (min--max) over seeds, structured 64; in brackets the seeds behind a cell when fewer than"
             r" five; --: no events (hungry agents always have a main water). Fed agents, mostly walking back already,"
             r" have no forward progress to account for."
             r" Generated by \texttt{path\_fade\_phase.py}.}\label{tab:supp_path_phase}\\",
             r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    fmt = lambda x: nf.fmt(x, nf.PLACES["gain"])
    for ckp in CKPS:
        for p_ in pf.PHASES:
            cells = []
            for need in NEEDS:
                v = d[(d.ckp == ckp) & (d.phase == p_) & (d.need == need)].share.dropna()
                if v.empty:
                    cells.append("--")
                    continue
                c = f"{fmt(v.mean())} ({fmt(v.min())}--{fmt(v.max())})" if len(v) > 1 else fmt(v.mean())
                cells.append(c + (f" [{len(v)}]" if len(v) < 5 else ""))
            lines.append(f"{ckp:,} & {p_} & " + " & ".join(cells) + r" \\")
        if ckp != CKPS[-1]:
            lines.append(r"\midrule")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=None)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--rows", default=None, help="rebuild the table from the rows of a previous run")
    ap.add_argument("--out-tex", required=True)
    args = ap.parse_args(argv)
    if (args.rows is None) == (args.results is None) or (args.results is not None and args.out_csv is None):
        raise SystemExit("pass --results with --out-csv, or --rows")
    if args.rows:
        d = pd.read_csv(args.rows)
    else:
        d = rows(args.results)
        d.to_csv(args.out_csv, index=False)
    with open(args.out_tex, "w") as fh:
        fh.write(tex(d))
    hq = d[d.need.isin(["thirsty", "hungry"])].share.dropna()
    print(f"thirsty and hungry, every phase, checkpoint and seed: share {hq.min():.2f} to {hq.max():.2f} ({len(hq)} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
