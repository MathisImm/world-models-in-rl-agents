"""The supplement's sample-size table: every reported intervention run, events per arm and episodes run against requested.

    sample_tables.py --results <Paper/paper_results> --status <shard_status csv> --work-prefix <cluster work directory>
                     --out-csv <runs csv> --out-tex <longtable .tex>

Reads the collected results (MANIFEST.csv: the ready items, main and appendix) and, for every intervention shard under an
item's raw/interventions/ (the files the collector counts as shards), the job record of shard_status.py, through
sample_sizes.shard_row - the same rows as the collector's summary/sample_sizes_shards.csv, from one status table for all
items. A shard stopped by the time limit and its continuation (<shard>_from<K>.csv, intervene.py --first-episode) are one
shard here: its episodes run are the furthest episode any part reached (episode indices are absolute), its events the sum
of the parts. A run is a file name without _shard<k> and _from<K>. Per run: shards, shards completed by a continuation,
shards still short of their requested episodes, episodes run and requested, the fewest and most events in any arm, the
events skipped at the write cap (fade and body designs; "not recorded" where a stopped job never wrote it), and the
largest share of shadow-drift flags. Files under interventions/ without a job record are listed and left out, never
counted silently. Missing items, files or status rows stop the script (2026-10-13; results_skeleton.md "Sample sizes").
"""
import argparse
import csv
import glob
import importlib.util
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SHARD = re.compile(r"_shard\d+")
FROM = re.compile(r"_from(\d+)$")
ACTS = {"act1": "Act 1", "act2": "Act 2", "act3": "Act 3"}
MAP_SHORT = {"structds_tiles0064": "s64", "structds_tiles0045": "s45", "unstr_tiles0064": "u64",
             "unstr_tiles0045": "u45"}


def short_name(run):
    """The run as the table prints it: the shared prefix dropped and the map named as in the figures."""
    name = run.removeprefix("mt2_s64_")
    for long, short in MAP_SHORT.items():
        name = name.replace(long, short)
    return name


def _sample_sizes():
    spec = importlib.util.spec_from_file_location("sample_sizes", os.path.join(HERE, "sample_sizes.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def items(results):
    """Ready items of the collected results with an interventions folder: (section, place, item, raw folder)."""
    with open(os.path.join(results, "MANIFEST.csv"), newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "ready"]
    out = []
    for r in rows:
        raw = os.path.join(results, r["section"], r["place"], r["item"], "raw")
        if os.path.isdir(os.path.join(raw, "interventions")):
            out.append((r["section"], r["place"], r["item"], raw))
    return out


def run_table(shard_rows):
    """Shard rows (sample_sizes.shard_row plus section, place, item) -> one row per run, continuations pooled."""
    d = pd.DataFrame(shard_rows)
    d["name"] = d.shard.map(lambda s: os.path.basename(s)[:-4])
    d["shard_key"] = d.name.map(lambda n: FROM.sub("", n))
    d["run"] = d.shard_key.map(lambda n: SHARD.sub("", n))
    d["continuation"] = d.name.str.contains(r"_from\d+$")
    for c in ("requested_episodes", "completed_episodes"):
        if (d[c].astype(str) == "").any():
            raise SystemExit(f"{c} missing for {d[d[c].astype(str) == ''].shard.tolist()[:3]} (job log missing)")
        d[c] = pd.to_numeric(d[c])
    arms = sorted(c for c in d.columns if c.startswith("events_"))
    shards = []
    for (section, place, item, key), g in d.groupby(["section", "place", "item", "shard_key"], sort=True):
        if g.requested_episodes.nunique() != 1:
            raise SystemExit(f"{key}: parts disagree on the requested episodes")
        if (~g.continuation).sum() != 1:
            raise SystemExit(f"{key}: expected one first part, got {(~g.continuation).sum()}")
        skips = g.skipped_at_cap.astype(str)
        row = {"section": section, "place": place, "item": item, "run": g.run.iloc[0], "shard": key,
               "continued": bool(g.continuation.any()), "requested": int(g.requested_episodes.iloc[0]),
               "completed": int(g.completed_episodes.max()),
               "skipped": "not recorded" if (skips == "not recorded").any() else int(pd.to_numeric(skips).sum()),
               "shadow_flagged": float(pd.to_numeric(g.get("shadow_flagged_share"), errors="coerce").max())
               if "shadow_flagged_share" in g else float("nan")}
        for a in arms:
            row[a] = pd.to_numeric(g[a], errors="coerce").fillna(0).sum() if a in g else 0
        shards.append(row)
    s = pd.DataFrame(shards)
    out = []
    for (section, place, item, run), g in s.groupby(["section", "place", "item", "run"], sort=True):
        per_arm = g[arms].sum()
        per_arm = per_arm[per_arm > 0]
        skips = g.skipped.astype(str)
        out.append({"section": section, "act": place, "item": item, "run": run, "shards": len(g),
                    "continued": int(g.continued.sum()), "short": int((g.completed < g.requested).sum()),
                    "episodes_run": int(g.completed.sum()), "episodes_requested": int(g.requested.sum()),
                    "arms": len(per_arm), "events_min": int(per_arm.min()), "events_max": int(per_arm.max()),
                    "skipped": "not recorded" if (skips == "not recorded").any() else int(pd.to_numeric(skips).sum()),
                    "shadow_flagged_max": g.shadow_flagged.max()})
    return pd.DataFrame(out)


def tex(runs):
    """A longtable grouped by act, then section (main, appendix), then item; the "still short" column only when a shard
    is short (otherwise the caption says every shard reached its requested episodes)."""
    esc = lambda t: str(t).replace("_", r"\_")
    short = bool((runs.short > 0).any())
    head = "Run & Shards & " + ("Still short & " if short else "") + r"Episodes & Events per arm & Skipped \\"
    ncol = 6 if short else 5
    lines = [r"{\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{l" + "r" * (ncol - 1) + "}",
             r"\caption{\textbf{Sample sizes of every reported intervention run.} Run: the result file without its shard"
             r" number, with the maps as in the figures (s64, s45, u64, u45 for structds\_tiles0064,"
             r" structds\_tiles0045, unstr\_tiles0064, unstr\_tiles0045) and without the prefix mt2\_s64\_ that the"
             r" 64-unit runs share. Shards: jobs of the run; in brackets, shards that a job stopped by the time limit left short and"
             r" a second job completed over the remaining episodes, with the same seeds. "
             + (r"Still short: shards that end before their requested episodes. " if short else
                r"Every shard reached its requested episodes. ")
             + r"Episodes: run against requested. Events per arm: the fewest and most in any arm. Skipped: events"
             r" skipped in every arm because one arm's write would exceed the dose cap (fade and body designs; n.r.:"
             r" not recorded by a stopped job). Generated by \texttt{sample\_tables.py} from the collected results.}"
             r"\label{tab:supp_samples}\\",
             r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead",
             r"\bottomrule", r"\endlastfoot"]
    for act in ("act1", "act2", "act3"):
        a = runs[runs.act == act]
        if a.empty:
            continue
        lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{ACTS[act]}}}}} \\")
        for section in ("main", "appendix"):
            for item, g in a[a.section == section].groupby("item", sort=True):
                lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{esc(item)}}} ({section})}} \\")
                for r in g.itertuples():
                    cells = [rf"\quad {esc(short_name(r.run))}", f"{r.shards}" + (f" ({r.continued})" if r.continued else "")]
                    if short:
                        cells.append(str(r.short))
                    cells += [f"{r.episodes_run:,} / {r.episodes_requested:,}", f"{r.events_min:,}--{r.events_max:,}",
                              "n.r." if r.skipped == "not recorded" else f"{int(r.skipped):,}"]
                    lines.append(" & ".join(cells) + r" \\")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--work-prefix", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-tex", required=True)
    args = ap.parse_args(argv)
    sz = _sample_sizes()
    status = sz.load_status(args.status, args.work_prefix)
    rows, unrecorded = [], []
    for section, place, item, raw in items(args.results):
        shards = sorted(glob.glob(os.path.join(raw, "interventions", "**", "*.csv"), recursive=True))
        for p in shards:
            rel = sz.relative(p, raw)
            if rel not in status:
                unrecorded.append(f"{item}: {rel}")
                continue
            rows.append({**sz.shard_row(p, raw, status), "section": section, "place": place, "item": item})
    if not rows:
        raise SystemExit("no intervention shards found")
    runs = run_table(rows)
    runs.to_csv(args.out_csv, index=False)
    with open(args.out_tex, "w") as fh:
        fh.write(tex(runs))
    print(f"{len(rows)} shards, {len(runs)} runs in {runs.item.nunique()} items -> {args.out_csv}, {args.out_tex}")
    print(f"runs with a shard still short: {int((runs.short > 0).sum())}; shards completed by a continuation: "
          f"{int(runs.continued.sum())}")
    if unrecorded:
        print(f"{len(unrecorded)} files without an intervention job record, left out:")
        print("\n".join(f"  {u}" for u in unrecorded))
    return 0


if __name__ == "__main__":
    sys.exit(main())
