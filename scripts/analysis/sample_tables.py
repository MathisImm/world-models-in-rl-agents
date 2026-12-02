"""The supplement's sample-size table: every reported intervention run, its episodes and the events in each arm the
reported results use.

    sample_tables.py --results <Paper/paper_results> --status <shard_status csv> --work-prefix <cluster work directory>
                     --used <used_interventions.py csv> --out-csv <runs csv> --out-tex <longtable .tex>

Reads the collected results (MANIFEST.csv: the ready items, main and appendix) and, for every intervention shard under an
item's raw/interventions/ (the files the collector counts as shards), the job record of shard_status.py, through
sample_sizes.shard_row. A shard stopped by the time limit and its continuation (<shard>_from<K>.csv, intervene.py
--first-episode) are one shard here: its episodes run are the furthest episode any part reached (episode indices are
absolute), its events the sum of the parts. A run is a file name without _shard<k> and _from<K>.
The table and the csv list only runs with a file on the --used list (the files the figure data, text data and claims
open, used_interventions.py), grouped by design, with the exact events of each arm that design's results use (DESIGNS),
a dagger on runs a main-text result reads and, for the fades and body writes, the events skipped at the write limit:
"n.r." where no part of a run recorded them, "at least" the recorded sum where a continuation did not.
A used run with a shard short of its requested episodes stops the script (the caption no longer reports requests), as
do a used run whose arms match no design, missing items, files or status rows. The csv keeps every arm and the shard bookkeeping.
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
# designs, in table order: (name, a run's arm that identifies it, the arms the reported results use with their
# column heads, whether the write limit applies)
DESIGNS = (
    ("Fades of a memory", "fade_000",
     (("fade_000", "0"), ("fade_025", "0.25"), ("fade_050", "0.5"), ("fade_075", "0.75"), ("fade_100", "1"),
      ("blind", "blind"), ("scramble", "rot.")), True),
    ("Position edit", "placebo", (("treated", "edit"), ("placebo", "blind"), ("sham", "sham")), False),
    ("Body written into the state", "sigma_0", (("sigma_0", "none"), ("sigma_2p4", "2.4 SD"), ("blind", "blind")), True),
    ("Patches of a need", "noop", (("treated", "water"), ("food", "food"), ("noop", "none")), False),
)
# arms only some runs of a design have: the sham only with the held position edit; printed as "--" where absent
OPTIONAL_ARMS = {("Position edit", "sham")}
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
    # the folder too: a rerun can write files of the same name into another folder of the same item (the
    # pre-return over training, re-collected on trips beside the October runs in a_act3_checks)
    d["folder"] = d.shard.map(lambda s: os.path.basename(os.path.dirname(s)))
    d["shard_key"] = d.name.map(lambda n: FROM.sub("", n))
    d["run"] = d.shard_key.map(lambda n: SHARD.sub("", n))
    d["continuation"] = d.name.str.contains(r"_from\d+$")
    for c in ("requested_episodes", "completed_episodes"):
        if (d[c].astype(str) == "").any():
            raise SystemExit(f"{c} missing for {d[d[c].astype(str) == ''].shard.tolist()[:3]} (job log missing)")
        d[c] = pd.to_numeric(d[c])
    arms = sorted(c for c in d.columns if c.startswith("events_"))
    shards = []
    for (section, place, item, folder, key), g in d.groupby(["section", "place", "item", "folder", "shard_key"], sort=True):
        if g.requested_episodes.nunique() != 1:
            raise SystemExit(f"{key}: parts disagree on the requested episodes")
        if (~g.continuation).sum() != 1:
            raise SystemExit(f"{key}: expected one first part, got {(~g.continuation).sum()}")
        skips = g.skipped_at_cap.astype(str)
        row = {"section": section, "place": place, "item": item, "folder": folder, "run": g.run.iloc[0], "shard": key,
               "used": bool(g.used.any()) if "used" in g else True,
               "continued": bool(g.continuation.any()), "requested": int(g.requested_episodes.iloc[0]),
               "completed": int(g.completed_episodes.max()),
               "skipped": int(pd.to_numeric(skips, errors="coerce").fillna(0).sum()),
               "skip_missing": int((skips == "not recorded").sum()), "skip_parts": len(skips),
               "main": bool(g.main.any()) if "main" in g else False,
               "shadow_flagged": float(pd.to_numeric(g.get("shadow_flagged_share"), errors="coerce").max())
               if "shadow_flagged_share" in g else float("nan")}
        for a in arms:
            row[a] = pd.to_numeric(g[a], errors="coerce").fillna(0).sum() if a in g else 0
        shards.append(row)
    s = pd.DataFrame(shards)
    out = []
    for (section, place, item, folder, run), g in s.groupby(["section", "place", "item", "folder", "run"], sort=True):
        per_arm = g[arms].sum()
        per_arm = per_arm[per_arm > 0]
        missing, parts = int(g.skip_missing.sum()), int(g.skip_parts.sum())
        skipped = ("not recorded" if missing == parts else
                   f">={int(g.skipped.sum())}" if missing else int(g.skipped.sum()))   # >=: a part did not record
        out.append({"section": section, "act": place, "item": item, "folder": folder, "run": run, "used": bool(g.used.any()),
                    "main": bool(g.main.any()),
                    "shards": len(g),
                    "continued": int(g.continued.sum()), "short": int((g.completed < g.requested).sum()),
                    "episodes_run": int(g.completed.sum()), "episodes_requested": int(g.requested.sum()),
                    "arms": len(per_arm), "events_min": int(per_arm.min()), "events_max": int(per_arm.max()),
                    "skipped": skipped,
                    "shadow_flagged_max": g.shadow_flagged.max(), **{a: int(n) for a, n in per_arm.items()}})
    return pd.DataFrame(out)


def design(run_row):
    """The design of a run, from its arms; a run that fits none stops the script."""
    for d in DESIGNS:
        if run_row.get(f"events_{d[1]}", 0) > 0:
            return d
    raise SystemExit(f"{run_row['run']}: arms fit no design")


def tex(runs):
    """A longtable of the used runs: one block per design with its own arm heads, then act, section (main, appendix)
    and item; exact events per used arm."""
    esc = lambda t: str(t).replace("_", r"\_")
    runs = runs[runs.used]
    twice = runs[runs.duplicated(["item", "run"], keep=False)]
    if len(twice):
        raise SystemExit(f"used runs of the same name in two folders of one item: {sorted(set(twice.run))[:3]}")
    if (runs.short > 0).any():
        raise SystemExit(f"used runs with a shard short of its requested episodes: {runs[runs.short > 0].run.tolist()}")
    ncol = 2 + max(len(d[2]) for d in DESIGNS) + 1   # run, episodes, the arms, the skipped events
    num = lambda v: f"{int(v):,}"
    lines = [r"{\scriptsize\setlength{\tabcolsep}{2pt}", r"\begin{longtable}{@{}l" + "r" * (ncol - 1) + "@{}}",
             r"\caption{\textbf{Sample sizes of every reported intervention.} Run: the result file without its shard"
             r" number, with the maps as in the figures (s64, s45, u64, u45 for structds\_tiles0064,"
             r" structds\_tiles0045, unstr\_tiles0064, unstr\_tiles0045) and without the prefix mt2\_s64\_ that the"
             r" 64-unit runs share; $^\dagger$: a main-text result uses the run. Episodes: episodes run. Then the events in each arm the results use, by design:"
             r" the share of the memory removed (0 to 1), the blind write and the rotation (fades); the edit, the blind"
             r" write and, with the held edit, the sham (position edit); no write, the largest step of the ladder and the blind write (body"
             r" written into the state); the water or food value patched, and no patch (patches)."
             r" Skipped events: left out of every arm because one arm's write would exceed the write limit; $\geq$: a"
             r" job that completed a shard stopped by the time limit did not record its share; n.r.: not recorded.}\label{tab:supp_samples}\\",
             r"\toprule", r"\endfirsthead", r"\toprule", r"\endhead", r"\bottomrule", r"\endlastfoot"]
    runs = runs.assign(design=[design(r)[0] for r in runs.to_dict("records")])
    for name, _, arms, limit in DESIGNS:
        b = runs[runs.design == name]
        if b.empty:
            continue
        k, pad = len(arms), ncol - 3 - len(arms)   # arms in columns 3.., the skipped events in the last column
        top = ["", "", rf"\multicolumn{{{k}}}{{c}}{{Events per arm}}"] + [""] * pad + (["Skipped"] if limit else [""])
        head = ["Run", "Episodes"] + [h for _, h in arms] + [""] * pad + (["events"] if limit else [""])
        lines += [rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{name}}}}} \\", " & ".join(top) + r" \\",
                  rf"\cmidrule(lr){{3-{2 + k}}}", " & ".join(head) + r" \\", r"\midrule"]
        for act in ("act1", "act2", "act3"):
            for section in ("main", "appendix"):
                for item, g in b[(b.act == act) & (b.section == section)].groupby("item", sort=True):
                    lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{esc(item)}}}}} \\")
                    for r in g.to_dict("records"):
                        dagger = r"$^\dagger$" if r["main"] else ""
                        cells = [rf"\hspace{{0.5em}}{esc(short_name(r['run']))}{dagger}", num(r["episodes_run"])]
                        for a, _ in arms:
                            v = r.get(f"events_{a}")
                            if v is None or pd.isna(v) or v == 0:
                                if (name, a) in OPTIONAL_ARMS:
                                    cells.append("--")
                                    continue
                                raise SystemExit(f"{r['run']}: no events in arm {a}")
                            cells.append(num(v))
                        cells += [""] * pad
                        if limit:
                            sk = str(r["skipped"])
                            cells.append("n.r." if sk == "not recorded" else
                                         rf"$\geq${num(sk[2:])}" if sk.startswith(">=") else num(sk))
                        cells += [""] * (ncol - len(cells))
                        lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--work-prefix", required=True)
    ap.add_argument("--used", required=True, help="used_interventions.py csv: the files the reported results read")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-tex", required=True)
    args = ap.parse_args(argv)
    sz = _sample_sizes()
    status = sz.load_status(args.status, args.work_prefix)
    u = pd.read_csv(args.used)
    used, main_files = set(u.path), set(u.path[u.main.astype(bool)])
    if not used:
        raise SystemExit(f"{args.used}: empty")
    rows, unrecorded, missing = [], [], []
    for section, place, item, raw in items(args.results):
        shards = sorted(glob.glob(os.path.join(raw, "interventions", "**", "*.csv"), recursive=True))
        for p in shards:
            rel = sz.relative(p, raw)
            if rel not in status:
                if os.path.relpath(p, args.results) in used:   # a reported result reads it: the table needs its record
                    missing.append(f"{item}: {rel}")
                else:
                    unrecorded.append(f"{item}: {rel}")
                continue
            rows.append({**sz.shard_row(p, raw, status), "section": section, "place": place, "item": item,
                         "used": os.path.relpath(p, args.results) in used,
                         "main": os.path.relpath(p, args.results) in main_files})
    if missing:
        raise SystemExit(f"{len(missing)} used files have no job record in {args.status} (a newer shard_status.py table is "
                         "needed):\n" + "\n".join(f"  {m}" for m in missing))
    if not rows:
        raise SystemExit("no intervention shards found")
    runs = run_table(rows)
    stray = used - {os.path.relpath(p, args.results) for p in glob.glob(os.path.join(args.results, "**", "interventions", "**",
                                                                                      "*.csv"), recursive=True)}
    if stray:
        raise SystemExit(f"{len(stray)} used files not under the results: {sorted(stray)[:3]}")
    runs[runs.used].to_csv(args.out_csv, index=False)   # the runs behind a reported result
    table = tex(runs)   # built first: a run that stops the script leaves the old file in place
    with open(args.out_tex, "w") as fh:
        fh.write(table)
    print(f"{len(rows)} shards, {len(runs)} runs in {runs.item.nunique()} items -> {args.out_csv}, {args.out_tex}")
    print(f"runs with a shard still short: {int((runs.short > 0).sum())}; shards completed by a continuation: "
          f"{int(runs.continued.sum())}")
    if unrecorded:
        print(f"{len(unrecorded)} unused files without an intervention job record, left out:")
        print("\n".join(f"  {u}" for u in unrecorded))
    return 0


if __name__ == "__main__":
    sys.exit(main())
