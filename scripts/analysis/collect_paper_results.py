"""Collect every result the paper reports into one local folder, with main and appendix parts.

    collect_paper_results.py --manifest paper/results_manifest.csv --dest <folder> --host <ssh host>
                             --remote-work <cluster work directory> [--shard-status <shard_status csv>]
                             [--items id,id,...] [--refresh] [--no-summaries] [--list-only]

The manifest has one row per item: where it goes (section main|appendix, place act1..act3 or an appendix section),
the results-tree node and claim it supports, the files (glob patterns relative to the cluster work directory, ';'
between patterns, ** allowed), files to exclude from them, the summary commands that produce the reported numbers
(' ;; ' between commands) and a status (ready|pending). Only CSV, TXT, JSON and episode (.pt) files are collected, and
an episode file only where a pattern names it (Fig. 1 draws single recorded lives); probe predictions (.npz), whole
pools and checkpoints stay on the cluster.

Layout: <dest>/<section>/<place>/<item>/raw/<path as on the cluster> and .../summary/<k>.txt, plus
<dest>/MANIFEST.csv (the manifest with file counts, bytes, commit and time of the pull), <dest>/CHECKSUMS.csv
(sha256 per file) and, with --shard-status, summary/sample_sizes.csv for every item holding intervention shards.

Every data file belongs to exactly one item: a file matched by two items, a pattern that matches nothing, or a summary
command that fails stops the collection with the reason (no silent gaps). In summary commands {A} is the analysis
directory run with this Python, {raw} the item's raw folder and {raw:<item>} another item's.
A file already present with the cluster's size is not pulled again (unless --refresh); a missing or partly copied
file is, and a broken connection is retried. Pending items are listed in MANIFEST.csv and skipped. --list-only checks the patterns and ownership and prints the files
and bytes per item without pulling anything. (2026-10-08, results_skeleton.md "Paper results folder".)
"""
import argparse
import csv
import datetime
import fnmatch
import hashlib
import importlib.util
import os
import shlex
import subprocess
import sys
import time

KEEP = (".csv", ".txt", ".json", ".pt")
SECTIONS = ("main", "appendix")
STATUSES = ("ready", "pending")
COLUMNS = ["item", "section", "place", "tree", "claim", "files", "exclude", "summaries", "status"]


def read_manifest(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or list(rows[0].keys()) != COLUMNS:
        raise ValueError(f"{path}: columns must be {COLUMNS}")
    seen = set()
    for r in rows:
        if r["item"] in seen:
            raise ValueError(f"item {r['item']} appears twice")
        seen.add(r["item"])
        if r["section"] not in SECTIONS or r["status"] not in STATUSES:
            raise ValueError(f"{r['item']}: section {r['section']!r} or status {r['status']!r} not allowed")
        r["patterns"] = [p.strip() for p in r["files"].split(";") if p.strip()]
        r["excludes"] = [p.strip() for p in r["exclude"].split(";") if p.strip()]
        r["commands"] = [c.strip() for c in r["summaries"].split(" ;; ") if c.strip()]
        if not r["patterns"]:
            raise ValueError(f"{r['item']}: no files")
    return rows


def listing_script(rows):
    """A bash script printing '<item>\\t<pattern index>\\t<bytes>\\t<file>' for every regular file a pattern matches."""
    lines = ["set -euo pipefail", "shopt -s globstar nullglob"]
    for r in rows:
        for k, p in enumerate(r["patterns"]):
            lines.append(f"for f in {p}; do [[ -f $f ]] && printf '%s\\t%s\\t%s\\t%s\\n' {shlex.quote(r['item'])} {k} \"$(stat -c %s \"$f\")\" \"$f\"; done")
    return "\n".join(lines) + "\n"


def assign(rows, listing):
    """({item: sorted files}, {file: bytes on the cluster}) from the listing; raises on an empty pattern or a file
    claimed by two items."""
    found = {(r["item"], k): [] for r in rows for k in range(len(r["patterns"]))}
    sizes = {}
    for line in listing:
        line = line.rstrip("\n")
        if not line:
            continue
        item, k, size, path = line.split("\t")
        found[(item, int(k))].append(path)
        sizes[path] = int(size)
    files, owner = {}, {}
    for r in rows:
        keep = set()
        for k, p in enumerate(r["patterns"]):
            hits = [f for f in found[(r["item"], k)] if f.endswith(KEEP)]
            hits = [f for f in hits if not any(fnmatch.fnmatch(f, x) for x in r["excludes"])]
            if not hits:
                raise ValueError(f"{r['item']}: pattern {p!r} matches no CSV, TXT, JSON or episode file")
            keep.update(hits)
        for f in keep:
            if f in owner:
                raise ValueError(f"{f} is claimed by {owner[f]} and {r['item']}")
            owner[f] = r["item"]
        files[r["item"]] = sorted(keep)
    return files, sizes


def item_dir(dest, r):
    return os.path.join(dest, r["section"], r["place"], r["item"])


def incomplete(raw, files, sizes):
    """Files missing under raw or differing in size from the cluster copy."""
    return [f for f in files if not os.path.isfile(os.path.join(raw, f)) or os.path.getsize(os.path.join(raw, f)) != sizes[f]]


def pull(host, remote_work, files, raw, sizes, attempts=3):
    """Copy files into raw (overwriting), retrying a broken connection; raises unless every size matches."""
    for attempt in range(1, attempts + 1):
        try:
            _pull_once(host, remote_work, files, raw)
        except RuntimeError as e:
            if attempt == attempts:
                raise
            print(f"  {e}; retry {attempt} of {attempts - 1} in 30 s", flush=True)
            time.sleep(30)
            continue
        bad = incomplete(raw, files, sizes)
        if not bad:
            return
        if attempt == attempts:
            raise RuntimeError(f"{len(bad)} files in {raw} differ from the cluster copy, e.g. {bad[0]}")


def _pull_once(host, remote_work, files, raw):
    os.makedirs(raw, exist_ok=True)
    remote = subprocess.Popen(["ssh", host, f"cd {shlex.quote(remote_work)} && tar cf - -T -"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    local = subprocess.Popen(["tar", "xf", "-", "-C", raw], stdin=remote.stdout)
    remote.stdin.write("".join(f + "\n" for f in files).encode())
    remote.stdin.close()
    remote.stdout.close()
    if local.wait() != 0 or remote.wait() != 0:
        raise RuntimeError(f"pull into {raw} failed")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expand(command, raw, raws, analysis):
    out = command.replace("{A}", f"{shlex.quote(sys.executable)} {shlex.quote(analysis)}")
    for item, path in raws.items():
        out = out.replace("{raw:" + item + "}", shlex.quote(path))
    if "{raw:" in out:
        raise ValueError(f"unknown item in {command!r}")
    return out.replace("{raw}", shlex.quote(raw))


def run_summaries(r, raw, raws, analysis, repo):
    out_dir = os.path.join(os.path.dirname(raw), "summary")
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for k, command in enumerate(r["commands"], 1):
        cmd = expand(command, raw, raws, analysis)
        target = os.path.join(out_dir, f"{k:02d}.txt")
        p = subprocess.run(["bash", "-c", "set -euo pipefail; shopt -s globstar; " + cmd], cwd=repo,
                           capture_output=True, text=True)
        with open(target, "w") as fh:
            fh.write(f"$ {command}\n\n{p.stdout}")
            if p.stderr:
                fh.write(f"\n--- stderr ---\n{p.stderr}")
        if p.returncode != 0:
            raise RuntimeError(f"{r['item']}: summary {k} failed (exit {p.returncode}); see {target}")
        written.append(os.path.basename(target))
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-work", required=True)
    ap.add_argument("--shard-status", default=None)
    ap.add_argument("--items", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-summaries", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args(argv)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    analysis = os.path.join(repo, "scripts", "analysis")
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    rows = read_manifest(args.manifest)
    ready = [r for r in rows if r["status"] == "ready"]
    chosen = set(args.items.split(",")) if args.items else {r["item"] for r in ready}
    unknown = chosen - {r["item"] for r in ready}
    if unknown:
        raise SystemExit(f"not ready or not in the manifest: {sorted(unknown)}")
    script = listing_script(ready)
    p = subprocess.run(["ssh", args.host, f"cd {shlex.quote(args.remote_work)} && bash -s"], input=script,
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"listing on {args.host} failed: {p.stderr[:500]}")
    files, sizes = assign(ready, p.stdout.splitlines())       # ownership checked across all ready items
    if args.list_only:
        for r in ready:
            print(f"{r['section']:8s} {r['place']:16s} {r['item']:24s} {len(files[r['item']]):6d} files")
        print(f"{sum(len(v) for v in files.values())} files in {len(ready)} ready items; "
              f"pending: {[r['item'] for r in rows if r['status'] == 'pending']}")
        return 0
    raws = {r["item"]: os.path.join(item_dir(args.dest, r), "raw") for r in ready}
    now = datetime.datetime.now().isoformat(timespec="seconds")
    recorded = set()
    if args.shard_status:
        spec = importlib.util.spec_from_file_location("sample_sizes", os.path.join(analysis, "sample_sizes.py"))
        sz = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sz)
        recorded = set(sz.load_status(args.shard_status, args.remote_work))
    record = {}
    for r in ready:
        if r["item"] not in chosen:
            continue
        raw = raws[r["item"]]
        todo = files[r["item"]] if args.refresh else incomplete(raw, files[r["item"]], sizes)
        if todo:
            print(f"{r['item']}: pulling {len(todo)} of {len(files[r['item']])} files", flush=True)
            pull(args.host, args.remote_work, todo, raw, sizes)
        record[r["item"]] = {"files_count": len(files[r["item"]]),
                             "bytes": sum(os.path.getsize(os.path.join(raw, f)) for f in files[r["item"]]),
                             "pulled_at": now, "repo_commit": commit}
    for r in ready:
        if r["item"] not in chosen:
            continue
        raw = raws[r["item"]]
        summaries = [] if args.no_summaries else run_summaries(r, raw, raws, analysis, repo)
        shards = [f for f in files[r["item"]] if f.startswith("interventions/") and f.endswith(".csv")]
        if args.shard_status and shards:
            out = os.path.join(os.path.dirname(raw), "summary", "sample_sizes.csv")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # Files under interventions/ that no intervention job wrote (e.g. steer_logits.py outputs) have no job
            # record; they are listed by name, never dropped silently.
            unrecorded = [f for f in shards if f not in recorded]
            if unrecorded:
                with open(out.replace(".csv", "_unrecorded.txt"), "w") as fh:
                    fh.write("files under interventions/ without an intervention job record (not in sample_sizes):\n")
                    fh.write("".join(f"{f}\n" for f in unrecorded))
                summaries.append(os.path.basename(out.replace(".csv", "_unrecorded.txt")))
            shards = [os.path.join(raw, f) for f in shards if f in recorded]
        if args.shard_status and shards:
            cmd = [sys.executable, os.path.join(analysis, "sample_sizes.py"), *shards, "--status", args.shard_status,
                   "--root", raw, "--work-prefix", args.remote_work, "--out-csv", out.replace(".csv", "_shards.csv"),
                   "--by-item", out]
            q = subprocess.run(cmd, capture_output=True, text=True)
            if q.returncode != 0:
                raise RuntimeError(f"{r['item']}: sample sizes failed: {q.stderr[-800:]}")
            summaries.append("sample_sizes.csv")
        record[r["item"]]["summaries"] = " ".join(summaries)
        print(f"{r['item']}: {record[r['item']]['files_count']} files, {len(summaries)} summaries", flush=True)
    write_records(args.dest, rows, files, raws, record)
    return 0


def write_records(dest, rows, files, raws, record):
    """MANIFEST.csv and CHECKSUMS.csv for everything collected so far (earlier pulls are kept)."""
    os.makedirs(dest, exist_ok=True)
    mpath = os.path.join(dest, "MANIFEST.csv")
    old = {}
    if os.path.exists(mpath):
        with open(mpath, newline="") as fh:
            old = {r["item"]: r for r in csv.DictReader(fh)}
    extra = ["files_count", "bytes", "pulled_at", "repo_commit", "summaries"]
    with open(mpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS + extra)
        w.writeheader()
        for r in rows:
            base = {c: r[c] for c in COLUMNS}
            info = record.get(r["item"]) or {c: old.get(r["item"], {}).get(c, "") for c in extra}
            w.writerow({**base, **info})
    cpath = os.path.join(dest, "CHECKSUMS.csv")
    sums = {}
    if os.path.exists(cpath):
        with open(cpath, newline="") as fh:
            sums = {(r["item"], r["path"]): r for r in csv.DictReader(fh)}
    for item in record:
        sums = {k: v for k, v in sums.items() if k[0] != item}
        for f in files[item]:
            p = os.path.join(raws[item], f)
            sums[(item, f)] = {"item": item, "path": f, "bytes": os.path.getsize(p), "sha256": sha256(p)}
    with open(cpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "path", "bytes", "sha256"])
        w.writeheader()
        for k in sorted(sums):
            w.writerow(sums[k])


if __name__ == "__main__":
    sys.exit(main())
