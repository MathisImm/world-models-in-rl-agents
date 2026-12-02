"""The collections behind the reported results, followed through the Slurm submit lines of the jobs that made them.

    collection_sources.py --jobs <sacct dump> [<sacct dump> ...] --work <cluster work dir> --used <used_all.csv>
                          --collections <collections_list.csv> --out <csv> --unresolved <csv>

--jobs: `sacct -X -P -n -o JobID,JobName,State,SubmitLine` of each cluster. --used: used_interventions.py --scope all
(every result file under raw/ that a reported result reads). A used file <part>/<place>/<item>/raw/<path> is
<work>/<path> on the cluster. Each file is traced to the jobs whose output (--out-csv, --out-dir, --out, --output, -o,
--save-readout; a continuation's <shard>_from<K>.csv and a skipped shard's .skipped.json count as its shard) holds it,
then through those jobs' input paths under <work>: a path inside <work>/<root>/activations/episodes/<run>_<update>/ is
that collection, <work>/<root>/activations/episodes every collection of that root (a refit over training); any other
input is traced on to the job that wrote it, or for a folder the jobs that wrote inside it (read-outs, trips, probe
outputs). A path may follow a label (--pool B_s1=<path>). Paths under
<work>/runs (checkpoints) are not inputs to a collection. Every job that wrote a path counts (reruns and continuations
write the same files from the same inputs).

Writes <out>: root, run, update, files (used files reaching it), main (a main-text result among them), items.
Writes <unresolved>: every used file or input with no producing job and no collection, and stops with status 1 if
there is one, or if a collection reached is not in the collections list.
"""
import argparse
import re
import shlex
import sys
from collections import defaultdict

import pandas as pd

OUT_FLAGS = ("--out-csv", "--out-dir", "--out", "--output", "-o", "--save-readout")
POOL = re.compile(r"^([^/]+)/activations/episodes/(.+)_(\d{6})(/|$)")


def parse_jobs(paths, work):
    """[(job id, name, state, outputs, inputs)]: the paths under <work> of each job's submit line."""
    jobs = []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                jid, name, state, submit = line.split("|", 3)
                try:
                    tokens = shlex.split(submit)
                except ValueError:
                    tokens = submit.split()
                outs, ins = set(), set()
                for i, tok in enumerate(tokens):
                    flag = tok.split("=", 1)[0] if tok.startswith("-") and "=" in tok else (tokens[i - 1] if i else "")
                    at = tok.find(work + "/")   # also a labelled path, as --pool B_s1=<path>
                    if at < 0:
                        continue
                    rel = tok[at + len(work) + 1:].rstrip("/")
                    if rel.startswith("runs/") or rel == "runs":
                        continue
                    (outs if flag in OUT_FLAGS else ins).add(rel)
                jobs.append((jid, name, state, outs, ins))
    return jobs


def shard_of(rel):
    """A continuation file or a skipped-shard note stands for its shard; the behaviour job's <x>_trips.csv is written
    with its <x>.csv."""
    rel = re.sub(r"\.skipped\.json$", "", rel)
    rel = re.sub(r"_from\d+(\.csv)$", r"\1", rel)
    return re.sub(r"_excursions_trips\.csv$", "_excursions.csv", rel)


def producers(jobs):
    index = defaultdict(list)
    for job in jobs:
        for o in job[3]:
            index[o].append(job)
    def find(rel):
        found, p = [], shard_of(rel)
        for cand in {rel, p}:
            parts = cand.split("/")
            for k in range(len(parts), 0, -1):
                found += index.get("/".join(parts[:k]), [])
        if not found:   # a folder input (probe outputs): the jobs that wrote inside it
            found = [j for o, js in index.items() if o.startswith(rel + "/") for j in js]
        return found
    return find


def trace(rel, find, seen, listed):
    """(collections {(root, run, update)}, unresolved paths) behind one path under <work>."""
    m = POOL.match(rel)
    if m:
        return {(m.group(1), m.group(2), int(m.group(3)))}, set()
    m = re.match(r"^([^/]+)/activations(/episodes)?$", rel)   # a whole collection root (--episodes-root)
    if m:
        cols = {c for c in listed if c[0] == m.group(1)}
        return (cols, set()) if cols else (set(), {rel})
    if rel in seen:
        return set(), set()
    seen.add(rel)
    jobs = find(rel)
    if not jobs:
        return set(), {rel}
    cols, lost = set(), set()
    for job in jobs:
        for i in job[4]:
            c, u = trace(i, find, seen, listed)
            cols |= c
            lost |= u
    return cols, lost


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--used", required=True)
    ap.add_argument("--collections", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unresolved", required=True)
    args = ap.parse_args(argv)
    work = args.work.rstrip("/")
    find = producers(parse_jobs(args.jobs, work))
    listed = pd.read_csv(args.collections, header=None, names=["root", "run", "update", "episodes", "obs", "ages"])
    known = set(zip(listed["root"], listed["run"], listed["update"]))
    used = pd.read_csv(args.used)
    rows, lost = [], []
    for path, main_ in zip(used.path, used.main):
        m = re.match(r"^[^/]+/[^/]+/([^/]+)/raw/(.+)$", path)
        if not m:
            raise SystemExit(f"{path}: not a raw result file")
        cols, unresolved = trace(m.group(2), find, set(), known)
        lost += [(path, u) for u in sorted(unresolved)]
        if not cols and not unresolved:
            lost.append((path, "(no collection among its inputs)"))
        rows += [(r, run, up, path, bool(main_), m.group(1)) for r, run, up in cols]
    d = pd.DataFrame(rows, columns=["root", "run", "update", "path", "main", "item"])
    out = (d.groupby(["root", "run", "update"])
           .agg(files=("path", "nunique"), main=("main", "any"), items=("item", lambda x: ";".join(sorted(set(x)))))
           .reset_index())
    unlisted = [c for c in zip(out["root"], out["run"], out["update"]) if c not in known]
    lost += [("(collection not in the list)", f"{r}/{run}_{u:06d}") for r, run, u in unlisted]
    out.to_csv(args.out, index=False)
    pd.DataFrame(lost, columns=["used_file", "unresolved"]).to_csv(args.unresolved, index=False)
    print(f"{len(used)} used files -> {len(out)} collections ({int(out.main.sum())} behind a main-text result) -> "
          f"{args.out}; {len(lost)} unresolved -> {args.unresolved}")
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main())
