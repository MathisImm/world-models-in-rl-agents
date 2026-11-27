"""Spawn against home across seeds: the outputs of spawn_vs_home.py side by side.

    spawn_home_summary.py <spawn_vs_home csv> [...] [--tex <table .tex>]

Per age and stratum (how far the home water lies from the spawn cell), the gain of c+obs over c_shuffled+obs in
accuracy per coordinate of the spawn position, with its episode interval and the records, one column per pool. A spawn
code keeps its gain where home is far from spawn; a home code loses it there. Behind results tree I.3 at 2,000.
--tex writes the same cells as the supplement's strata table (13 Oct; strata without records left empty).
"""
import argparse
import importlib.util
import os

import pandas as pd

_nf_spec = importlib.util.spec_from_file_location(
    "numfmt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "numfmt.py"))
nf = importlib.util.module_from_spec(_nf_spec)
_nf_spec.loader.exec_module(nf)   # the paper's one rounding rule (half-up), shared with check_claims.py

ORDER = ("no_home", "home_0-4", "home_5-9", "home_10+")
SHORT = {"no_home": "before the first drink", "home_0-4": "home 0--4", "home_5-9": "home 5--9",
         "home_10+": "home 10+"}


def signed(x):
    """+.037 / $-$.023: a typeset sign, no leading zero (the table is five seeds wide)."""
    return nf.fmt(x, nf.PLACES["accuracy"], sign=True, leading_zero=False)


def tex(d):
    """One longtable: rows age x seed, columns strata; gain [interval] and the test records."""
    seeds = sorted(d.seed.unique(), key=int)
    strata = [st for st in ORDER if (d[d.stratum == st].n > 0).any()]
    head = ("Age & Seed & " + " & ".join(SHORT[st] for st in strata) + r" \\")
    lines = [r"{\scriptsize\setlength{\tabcolsep}{2.5pt}", r"\begin{longtable}{ll" + "c" * len(strata) + "}",
             r"\caption{\textbf{Spawn against home.} Gain of the state over a shuffled state in decoding the spawn"
             r" cell (accuracy per coordinate, with the current observation as the baseline), before the first drink"
             r" and by how far the home water lies from the spawn cell (tiles), per seed: gain [95\,\% interval from"
             r" resampling episodes] (test records); --: no records. Structured 64, update 2{,}000.}\label{tab:supp_spawn}\\",
             r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    for age, t in d.groupby("age"):
        for s_ in seeds:
            r = t[t.seed == s_].set_index("stratum")
            cells = [f"{signed(r.gain[st])} [{signed(r.ci_low[st])},{signed(r.ci_high[st])}] ({int(r.n[st]):,})"
                     if st in r.index and r.n[st] > 0 else "--" for st in strata]
            lines.append(f"{int(age)} & {s_} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\end{longtable}"
    lines.append("}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--tex", default=None)
    args = ap.parse_args(argv)
    d = pd.concat([pd.read_csv(f) for f in args.csvs], ignore_index=True)
    missing = sorted(set(d.stratum) - set(ORDER))
    if missing:
        raise SystemExit(f"unknown strata {missing}")
    d["seed"] = d["pool"].str.extract(r"_s(\d+)_\d{6}$")[0]
    d["cell"] = d.apply(lambda r: f"{r.gain:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}] n {int(r.n)}", axis=1)
    pd.set_option("display.width", 250)
    for age, t in d.groupby("age"):
        print(f"\n== age {age}: spawn-position gain (accuracy per coordinate, c+obs - c_shuffled+obs)")
        print(t.pivot_table(index="stratum", columns="seed", values="cell", aggfunc="first").reindex(ORDER).to_string())
    if args.tex:
        with open(args.tex, "w") as fh:
            fh.write(tex(d))


if __name__ == "__main__":
    main()
