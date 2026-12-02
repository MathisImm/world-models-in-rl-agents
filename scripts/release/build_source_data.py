"""Stage the source-data deposit (Zenodo) from the collected paper results, or list what it would hold.

    build_source_data.py --results <Paper/paper_results> --manifest paper/results_manifest.csv --repo <this repository>
                         --out <new staging folder> --forbid <text> [--forbid <text> ...] --archive-by item|place
                         --workers N (--list-only | --copy) [--rewrite OLD=NEW ...] [--skip-unpulled]
                         [--include <csv with a path column>] [--extra NAME=FILE ...] [--commit-map <commit_map.csv>]

What goes in: every file of the results folder, nothing left out silently -
  main/<place>/<item>/{raw,summary}/...      the items of the results manifest (collect_paper_results.py layout)
  appendix/<place>/<item>/{raw,summary}/...
  figdata/<figure>/*.csv                      the figure source data (figdata_*.py)
  textdata/*.csv                              the numbers the text reports that no figure or table holds (textdata.py)
  the files at the top level                  tables (sample sizes, used interventions, ...), MANIFEST.csv,
                                              CHECKSUMS.csv, shard_status_*.csv, README.md
Anything else (another directory, a symbolic link, an item folder the results manifest does not name, a manifest item
without its folder, an entry of an item other than raw/ and summary/) is a problem.

Writes into --out, which must not exist or be empty (nothing is overwritten):
  deposit_manifest.csv   one row per file: path (in the deposit, as in the results folder), bytes, sha256 of the
                         deposited content, source_sha256 (the file as it is in the results folder), rewritten, item,
                         section, place, archive (the zip it goes into; empty: uploaded as it is), commit and
                         commit_full (the code version that produced it), commit_public (its snapshot, with
                         --commit-map)
  deposit_archives.csv   per archive: files and bytes (uncompressed)
  deposit_problems.csv   path, problem
  deposit_excluded.csv   path, bytes, reason (only the files --skip-unpulled leaves out)
and with --copy the files themselves under --out/files/<path>.

The commit is taken only where the names give it, never guessed:
  raw files      the first folder below raw/ whose name ends in _<hex> (7 to 40 characters) that resolves to a commit
                 of --repo (e.g. probe_round2000_fa99519); a folder name that ends in _<hex> but resolves to nothing,
                 or to more than one commit, is a problem;
  summary files  the item's repo_commit in the results folder's MANIFEST.csv (the summaries are rerun at each pull);
  other files    none.
Raw files are checked against CHECKSUMS.csv: a raw file without a checksum, a checksum without its file and a mismatch
are problems. A raw file without a checksum is a leftover of an earlier pull that the current manifest patterns no
longer match (collect_paper_results.py adds files, it does not remove them); --skip-unpulled leaves these out of the
deposit and lists them in deposit_excluded.csv instead of counting them as problems.

--forbid: texts that must not be published (personal or cluster paths, user names); give them on the command line, not
in a file. Every file is scanned. --rewrite OLD=NEW replaces OLD by NEW in the deposited copy of text files (.txt,
.json, .csv, .md) that hold a forbidden text; the results folder is never changed. A file still holding a forbidden
text after the rewrites is a problem.

--include: only the listed files (paths relative to the results folder) are deposited: the raw
files a reported result reads and the files the figure, table and claim scripts read. Every other file is listed in
deposit_excluded.csv ("not read by a reported result"); a listed path that is not a file of the results folder is a
problem. CHECKSUMS.csv rows of files left out this way are not problems. --extra NAME=FILE adds a file from outside the
results folder at the top level of the deposit (e.g. collection_sources.csv), as it is (it must hold no forbidden
text). --commit-map (columns commit, commit_public) fills the column commit_public: the snapshot commit of the
public repository that holds the code version in column commit_full; a version without a snapshot is a problem.

Exit status 1 if there is any problem (all are written to deposit_problems.csv first). --copy copies only when there is
none: the check pass runs first, and a problem stops before any file is copied.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = ("main", "appendix")
DATA_DIRS = ("figdata", "textdata")
ITEM_PARTS = ("raw", "summary")
TEXT_SUFFIXES = (".txt", ".json", ".csv", ".md")
HEX_SUFFIX = re.compile(r"_([0-9a-f]{7,40})$")
CHUNK = 8 << 20
MANIFEST_COLUMNS = ["path", "bytes", "sha256", "source_sha256", "rewritten", "item", "section", "place", "archive",
                    "commit", "commit_full", "commit_public"]


def _collector():
    spec = importlib.util.spec_from_file_location(
        "collect_paper_results", os.path.join(HERE, "..", "analysis", "collect_paper_results.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parse_rewrites(pairs):
    out = []
    for p in pairs:
        if "=" not in p:
            raise ValueError(f"--rewrite {p!r}: expected OLD=NEW")
        old, new = p.split("=", 1)
        if not old or "\n" in old or "\n" in new:
            raise ValueError(f"--rewrite {p!r}: OLD must be non-empty and neither side may hold a newline")
        out.append((old.encode(), new.encode()))
    return out


def resolve_commits(repo, tokens):
    """{token: (full hash or None, 'ok'|'missing'|'ambiguous')} through git cat-file --batch-check."""
    tokens = sorted(set(tokens))
    if not tokens:
        return {}
    if not os.path.isdir(os.path.join(repo, ".git")) and not os.path.isfile(os.path.join(repo, ".git")):
        raise ValueError(f"--repo {repo}: not a git checkout")
    proc = subprocess.run(["git", "-C", repo, "cat-file", "--batch-check"], check=True, capture_output=True,
                          input="".join(f"{t}^{{commit}}\n" for t in tokens), text=True)
    lines = proc.stdout.splitlines()
    if len(lines) != len(tokens):
        raise RuntimeError(f"git cat-file answered {len(lines)} lines for {len(tokens)} hashes")
    out = {}
    for t, line in zip(tokens, lines):
        parts = line.split()
        if len(parts) == 3 and parts[1] == "commit":
            out[t] = (parts[0], "ok")
        elif line.endswith(" ambiguous"):
            out[t] = (None, "ambiguous")
        elif line.endswith(" missing"):
            out[t] = (None, "missing")
        else:
            raise RuntimeError(f"git cat-file: unexpected answer {line!r} for {t}")
    return out


def walk(results, rows, problems):
    """Every file of the results folder as (relative path, group dict). Unexpected entries go to problems."""
    wanted = {(r["section"], r["place"], r["item"]) for r in rows}
    files, found = [], set()
    for entry in sorted(os.listdir(results)):
        full = os.path.join(results, entry)
        if os.path.islink(full):
            problems.append((entry, "symbolic link"))
        elif os.path.isfile(full):
            files.append((entry, {"item": "", "section": "top-level", "place": "", "archive": ""}))
        elif entry in SECTIONS:
            for place in sorted(os.listdir(full)):
                pdir = os.path.join(full, place)
                if not os.path.isdir(pdir) or os.path.islink(pdir):
                    problems.append((f"{entry}/{place}", "not a place folder"))
                    continue
                for item in sorted(os.listdir(pdir)):
                    idir = os.path.join(pdir, item)
                    rel_item = f"{entry}/{place}/{item}"
                    if not os.path.isdir(idir) or os.path.islink(idir):
                        problems.append((rel_item, "not an item folder"))
                        continue
                    if (entry, place, item) not in wanted:
                        problems.append((rel_item, "item folder not in the results manifest"))
                    found.add((entry, place, item))
                    for part in sorted(os.listdir(idir)):
                        if part not in ITEM_PARTS or not os.path.isdir(os.path.join(idir, part)):
                            problems.append((f"{rel_item}/{part}", "item entry other than raw/ and summary/"))
                            continue
                        group = {"item": item, "section": entry, "place": place, "part": part}
                        files.extend(_files_below(results, f"{rel_item}/{part}", group, problems))
        elif entry in DATA_DIRS:
            files.extend(_files_below(results, entry, {"item": "", "section": entry, "place": "", "archive": entry},
                                      problems))
        else:
            problems.append((entry, "unexpected directory in the results folder"))
    for key in sorted(wanted - found):
        problems.append(("/".join(key), "results manifest item without its folder"))
    return files


def _files_below(results, rel, group, problems):
    out = []
    for dirpath, dirnames, filenames in os.walk(os.path.join(results, rel)):
        for d in list(dirnames):
            if os.path.islink(os.path.join(dirpath, d)):
                problems.append((os.path.relpath(os.path.join(dirpath, d), results), "symbolic link"))
                dirnames.remove(d)
        dirnames.sort()
        for f in sorted(filenames):
            full = os.path.join(dirpath, f)
            relf = os.path.relpath(full, results)
            if os.path.islink(full):
                problems.append((relf, "symbolic link"))
            else:
                out.append((relf, dict(group)))
    return out


def archive_name(group, archive_by):
    if group["section"] not in SECTIONS:
        return group["archive"]
    if archive_by == "item":
        return f"{group['section']}_{group['place']}_{group['item']}"
    return f"{group['section']}_{group['place']}"


def scan(path, forbid, rewrites, is_text):
    """sha256 of the file, sha256 after the rewrites, the forbidden texts before and after (read in one pass for
    files without a forbidden text; text files that hold one are read again line by line for the rewrite)."""
    h, tail, hits = hashlib.sha256(), b"", set()
    keep = max((len(f) for f in forbid), default=1) - 1
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
            window = tail + chunk
            hits.update(f for f in forbid if f in window)
            tail = window[-keep:] if keep else b""
    source = h.hexdigest()
    if not hits or not rewrites or not is_text:
        return source, source, hits, hits
    h2, left = hashlib.sha256(), set()
    for line in rewritten_lines(path, rewrites):
        h2.update(line)
        left.update(f for f in forbid if f in line)
    return source, h2.hexdigest(), hits, left


def rewritten_lines(path, rewrites):
    with open(path, "rb") as fh:
        for line in fh:
            for old, new in rewrites:
                line = line.replace(old, new)
            yield line


def read_checksums(results):
    path = os.path.join(results, "CHECKSUMS.csv")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or list(rows[0].keys()) != ["item", "path", "bytes", "sha256"]:
        raise ValueError(f"{path}: columns must be item,path,bytes,sha256")
    out = {}
    for r in rows:
        key = (r["item"], r["path"])
        if key in out:
            raise ValueError(f"{path}: {key} appears twice")
        out[key] = (int(r["bytes"]), r["sha256"])
    return out


def read_pull_commits(results):
    """{item: repo_commit} from the results folder's MANIFEST.csv (written by collect_paper_results.py)."""
    path = os.path.join(results, "MANIFEST.csv")
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if "item" not in header or "repo_commit" not in header:
            raise ValueError(f"{path}: needs the columns item and repo_commit")
        i_item, i_commit = header.index("item"), header.index("repo_commit")
        out = {}
        for row in reader:
            if row[i_item] in out:
                raise ValueError(f"{path}: item {row[i_item]} appears twice")
            if not row[i_commit]:
                raise ValueError(f"{path}: item {row[i_item]} has no repo_commit")
            out[row[i_item]] = row[i_commit]
    return out


def commit_token(relpath):
    """(token, folder) of the first folder below raw/ whose name ends in _<hex>, else (None, None)."""
    parts = relpath.split("/")
    below = parts[parts.index("raw") + 1:-1]
    for folder in below:
        m = HEX_SUFFIX.search(folder)
        if m:
            return m.group(1), folder
    return None, None


def read_include(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "path" not in rows[0]:
        raise ValueError(f"{path}: needs a path column")
    out = {r["path"] for r in rows}
    if len(out) != len(rows):
        raise ValueError(f"{path}: a path appears twice")
    return out


def read_commit_map(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not {"commit", "commit_public"} <= set(rows[0]):
        raise ValueError(f"{path}: needs the columns commit and commit_public")
    out = {r["commit"]: r["commit_public"] for r in rows}
    if len(out) != len(rows) or any(not v for v in out.values()):
        raise ValueError(f"{path}: a commit appears twice or has no public commit")
    return out


def parse_extras(pairs, files):
    out = []
    taken = {f[0] for f in files}
    for p in pairs:
        if "=" not in p:
            raise ValueError(f"--extra {p!r}: expected NAME=FILE")
        name, src = p.split("=", 1)
        if not name or "/" in name or name in taken:
            raise ValueError(f"--extra {p!r}: NAME must be a new top-level file name")
        if not os.path.isfile(src):
            raise ValueError(f"--extra {p!r}: {src} is not a file")
        taken.add(name)
        out.append((name, os.path.abspath(src)))
    return out


def build(args):
    results, out = os.path.abspath(args.results), os.path.abspath(args.out)
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise SystemExit(f"--out {out} exists and is not an empty folder; nothing is overwritten")
    if out == results or out.startswith(results + os.sep):
        raise SystemExit("--out must lie outside the results folder")
    forbid = [f.encode() for f in args.forbid]
    if any(not f for f in forbid):
        raise SystemExit("--forbid texts must be non-empty")
    rewrites = parse_rewrites(args.rewrite or [])
    rows = [r for r in _collector().read_manifest(args.manifest)]
    pending = [r["item"] for r in rows if r["status"] != "ready"]
    problems = [(f"results manifest item {i}", "status is not ready") for i in pending]

    files = walk(results, rows, problems)
    include = read_include(args.include) if args.include else None
    not_read = []
    if include is not None:
        present = {f[0] for f in files}
        problems += [(p, "--include path is not a file of the results folder") for p in sorted(include - present)]
        not_read = [f for f in files if f[0] not in include]
        files = [f for f in files if f[0] in include]
    extras = parse_extras(args.extra or [], files)
    commit_map = read_commit_map(args.commit_map) if args.commit_map else None
    checksums = read_checksums(results)
    pull_commits = read_pull_commits(results)

    tokens = {}
    for rel, g in files:
        g["archive"] = archive_name(g, args.archive_by)
        if g.get("part") == "raw":
            tok, folder = commit_token(rel)
            g["token"], g["folder"] = tok, folder
            if tok:
                tokens[rel] = tok
        elif g.get("part") == "summary":
            if g["item"] not in pull_commits:
                problems.append((rel, "item missing from the results folder's MANIFEST.csv"))
                g["token"] = None
            else:
                g["token"], g["folder"] = pull_commits[g["item"]], None
                tokens[rel] = g["token"]
    resolved = resolve_commits(args.repo, tokens.values())

    print(f"{len(files)} files; hashing and scanning with {args.workers} workers", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        scans = list(pool.map(lambda f: scan(os.path.join(results, f[0]), forbid, rewrites,
                                             f[0].endswith(TEXT_SUFFIXES)), files))

    records, seen_raw = [], set()
    excluded = [(rel, os.path.getsize(os.path.join(results, rel)), "not read by a reported result")
                for rel, _ in not_read]
    for rel, g in not_read:
        if g.get("part") == "raw":
            seen_raw.add((g["item"], rel.split("/raw/", 1)[1]))
    for (rel, g), (source, deposited, hits, left) in zip(files, scans):
        size = os.path.getsize(os.path.join(results, rel))
        if (args.skip_unpulled and g.get("part") == "raw"
                and (g["item"], rel.split("/raw/", 1)[1]) not in checksums):
            excluded.append((rel, size, "raw file without a row in CHECKSUMS.csv (left from an earlier pull)"))
            continue
        commit = commit_full = commit_public = ""
        if g.get("token"):
            full, status = resolved[g["token"]]
            where = (f"folder {g['folder']}" if g.get("part") == "raw"
                     else "MANIFEST.csv repo_commit (summaries rerun at the pull)")
            if status == "ok":
                commit, commit_full = g["token"], full
                if commit_map is not None:
                    if full in commit_map:
                        commit_public = commit_map[full]
                    else:
                        problems.append((rel, f"commit {full} has no snapshot in --commit-map"))
            else:
                problems.append((rel, f"commit {g['token']} from {where} is {status} in --repo"))
        if g.get("part") == "raw":
            key = (g["item"], rel.split("/raw/", 1)[1])
            seen_raw.add(key)
            if key not in checksums:
                problems.append((rel, "raw file without a row in CHECKSUMS.csv"))
            elif checksums[key] != (size, source):
                problems.append((rel, "size or sha256 differs from CHECKSUMS.csv"))
        if any(f in rel.encode() for f in forbid):
            problems.append((rel, "the path holds a forbidden text"))
        if left:
            problems.append((rel, "holds a forbidden text" + (" after the rewrites" if rewrites and hits else "")))
        records.append({"path": rel, "bytes": size, "sha256": deposited, "source_sha256": source,
                        "rewritten": "yes" if deposited != source else "no", "item": g["item"],
                        "section": g["section"], "place": g["place"], "archive": g["archive"], "commit": commit,
                        "commit_full": commit_full, "commit_public": commit_public})
    for key in sorted(set(checksums) - seen_raw):
        problems.append((f"{key[0]}: {key[1]}", "CHECKSUMS.csv row without its raw file"))
    for name, src in extras:
        source, deposited, hits, left = scan(src, forbid, [], False)
        if hits:
            problems.append((name, "--extra file holds a forbidden text"))
        records.append({"path": name, "bytes": os.path.getsize(src), "sha256": source, "source_sha256": source,
                        "rewritten": "no", "item": "", "section": "top-level", "place": "", "archive": "",
                        "commit": "", "commit_full": "", "commit_public": ""})

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "deposit_manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(records)
    archives = {}
    for r in records:
        a = archives.setdefault(r["archive"], [0, 0])
        a[0] += 1
        a[1] += r["bytes"]
    with open(os.path.join(out, "deposit_archives.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["archive", "files", "bytes"])
        for name in sorted(archives):
            w.writerow([name, *archives[name]])
    with open(os.path.join(out, "deposit_problems.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "problem"])
        w.writerows(problems)
    if args.skip_unpulled or include is not None:
        with open(os.path.join(out, "deposit_excluded.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "bytes", "reason"])
            w.writerows(excluded)

    total = sum(r["bytes"] for r in records)
    uploads = len([a for a in archives if a]) + archives.get("", [0])[0]
    print(f"{len(records)} files, {total / 1e9:.2f} GB uncompressed; {uploads} uploads "
          f"({len([a for a in archives if a])} archives + {archives.get('', [0])[0]} files as they are); "
          f"{sum(1 for r in records if r['commit'])} files with a commit; {len(excluded)} left out "
          f"({sum(e[1] for e in excluded) / 1e6:.1f} MB); {len(problems)} problems", file=sys.stderr)
    if problems:
        for p in problems[:20]:
            print(f"  problem: {p[0]}: {p[1]}", file=sys.stderr)
        if len(problems) > 20:
            print(f"  ... {len(problems) - 20} more in deposit_problems.csv", file=sys.stderr)
        print("not copied: fix the problems first" if args.copy else "", file=sys.stderr)
        return 1
    if args.copy:
        extra_src = dict(extras)
        for r in records:
            src = extra_src.get(r["path"]) or os.path.join(results, r["path"])
            dst = os.path.join(out, "files", r["path"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if r["rewritten"] == "yes":
                h = hashlib.sha256()
                with open(dst, "xb") as fh:
                    for line in rewritten_lines(src, rewrites):
                        fh.write(line)
                        h.update(line)
                if h.hexdigest() != r["sha256"]:
                    raise RuntimeError(f"{r['path']}: the rewritten copy changed between the passes")
            else:
                shutil.copyfile(src, dst)
        print(f"copied to {os.path.join(out, 'files')}", file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, help="the paper results folder (collect_paper_results.py --dest)")
    ap.add_argument("--manifest", required=True, help="paper/results_manifest.csv")
    ap.add_argument("--repo", required=True, help="the code repository checkout the commits are looked up in")
    ap.add_argument("--out", required=True, help="staging folder; must not exist or be empty")
    ap.add_argument("--forbid", action="append", required=True, help="text that must not be published (repeat)")
    ap.add_argument("--rewrite", action="append", help="OLD=NEW in the deposited copy of text files (repeat)")
    ap.add_argument("--archive-by", choices=("item", "place"), required=True,
                    help="one zip per manifest item or per section and place (figdata and textdata: one zip each)")
    ap.add_argument("--workers", type=int, required=True, help="threads for hashing")
    ap.add_argument("--include", help="CSV with a path column: deposit only these files of the results folder")
    ap.add_argument("--extra", action="append", help="NAME=FILE: a file from outside the results folder (repeat)")
    ap.add_argument("--commit-map", help="commit_map.csv (commit, commit_public): fills commit_public")
    ap.add_argument("--skip-unpulled", action="store_true",
                    help="leave out raw files without a CHECKSUMS.csv row and list them in deposit_excluded.csv")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list-only", action="store_true", help="write the CSVs only")
    mode.add_argument("--copy", action="store_true", help="also copy the files into --out/files")
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
