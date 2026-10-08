"""Sample sizes of the intervention results the paper reports: events per arm, episodes achieved against requested.

    sample_sizes.py <shard csv> [<shard csv> ...] --status <shard_status csv> --root <local root>
                    --work-prefix <cluster work directory> [--out-csv <per-shard table>] [--by-item <item table>]

The shards are local copies (plain or gzipped) laid out under --root as they are under the cluster work directory
(e.g. <root>/interventions/trained2000_fa99519/<run>_fade_thirsty_shard3.csv.gz). Each is matched to its job in the
status table of shard_status.py by that relative path (--work-prefix is stripped from the status table's out_csv);
a shard without a status row, or whose status row is superseded only, is an error, never a guess.

Per shard: events per arm, episodes with at least one event, the requested and completed episodes and whether the job
finished (from the status table), the share of events flagged for shadow drift (shadow_gap_max above 1e-3, where the
column exists) and the events skipped at the write cap (from <csv>.skipped.json; fade and body jobs write it only when
they finish, so a stopped shard shows "not recorded"). A last line cut off by the time limit is an error: the analyses
would read it as a short row.

--by-item sums the shards of one item (the file name without _shard<k>): events per arm, episodes completed and
requested, shards stopped early - the appendix sample-size tables (results_skeleton.md, 2026-10-08).
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys

import pandas as pd

SHADOW_TOLERANCE = 1e-3
SHARD = re.compile(r"_shard\d+$")


def relative(path, root):
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    if rel.startswith(".."):
        raise ValueError(f"{path} is not under --root {root}")
    return rel[:-3] if rel.endswith(".gz") else rel


def check_complete(path):
    """Raise if the last line has fewer fields than the header (a row cut off when the job was killed)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        last = None
        for last in reader:
            pass
    if last is not None and len(last) != len(header):
        raise ValueError(f"{path}: last row has {len(last)} of {len(header)} fields (cut off)")


def skipped(path):
    side = (path[:-3] if path.endswith(".gz") else path) + ".skipped.json"
    for candidate in (side, side + ".gz"):
        if os.path.exists(candidate):
            opener = gzip.open if candidate.endswith(".gz") else open
            with opener(candidate, "rt") as fh:
                d = json.load(fh)
            return d.get("skipped_events", d.get("skipped_marginal"))
    return "not recorded"


def shard_row(path, root, status):
    rel = relative(path, root)
    if rel not in status:
        raise ValueError(f"{rel}: no current job in the status table")
    st = status[rel]
    check_complete(path)
    cols = lambda c: c in ("arm", "episode", "shadow_gap_max")
    d = pd.read_csv(path, usecols=cols)
    if "arm" not in d or "episode" not in d:
        raise ValueError(f"{path}: no arm or episode column")
    row = {"item": SHARD.sub("", os.path.basename(rel)[:-4]), "shard": rel, "events": len(d),
           "episodes_with_events": d.episode.nunique(),
           "requested_episodes": st["requested_episodes"], "completed_episodes": st["completed_episodes"],
           "finished": st["finished"], "state": st["state"], "skipped_at_cap": skipped(path)}
    for arm, n in d.arm.value_counts().sort_index().items():
        row[f"events_{arm}"] = int(n)
    if "shadow_gap_max" in d:
        row["shadow_flagged_share"] = float((d.shadow_gap_max.fillna(0) > SHADOW_TOLERANCE).mean())
    return row


def load_status(path, prefix):
    s = pd.read_csv(path, keep_default_na=False)
    current = s[s.superseded.astype(str) == "False"]
    out = {}
    prefix = os.path.normpath(prefix) + os.sep
    for r in current.to_dict("records"):
        if not r["out_csv"].startswith(prefix):
            continue
        out[r["out_csv"][len(prefix):]] = r
    return out


def by_item(rows):
    d = pd.DataFrame(rows)
    arms = [c for c in d.columns if c.startswith("events_")]
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    d["completed_episodes"] = num("completed_episodes")
    d["requested_episodes"] = num("requested_episodes")
    d["stopped"] = d.finished.astype(str) != "True"
    agg = {"shards": ("shard", "size"), "stopped_shards": ("stopped", "sum"), "events": ("events", "sum"),
           "completed_episodes": ("completed_episodes", "sum"), "requested_episodes": ("requested_episodes", "sum")}
    agg.update({a: (a, "sum") for a in arms})
    return d.groupby("item").agg(**agg).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--status", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--work-prefix", required=True)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--by-item", default=None)
    args = ap.parse_args(argv)
    status = load_status(args.status, args.work_prefix)
    rows = [shard_row(p, args.root, status) for p in sorted(args.csvs)]
    table = pd.DataFrame(rows)
    items = by_item(rows)
    pd.set_option("display.width", 250)
    print(items.to_string(index=False))
    if args.out_csv:
        table.to_csv(args.out_csv, index=False)
    if args.by_item:
        items.to_csv(args.by_item, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
