"""The trained networks (checkpoints) behind the reported results, followed through the Slurm submit lines.

    checkpoint_sources.py --jobs <sacct dump> [<sacct dump> ...] --work <cluster work dir> --used <used_all.csv>
                          --collections <collections_list.csv> --out <csv> --unresolved <csv>

The arguments are those of collection_sources.py, and the trace is the same: each used file (used_interventions.py
--scope all) is followed to the jobs whose output holds it and on through their inputs. A network counts when
- a collection is reached (<root>/activations/episodes/<run>_<update>/, or a whole root: every listed collection of
  it): the episodes were recorded with checkpoint <update> of <run>; or
- a job on the way loads one itself: a checkpoint path <work>/runs/<run>/model_<update>.pt among its arguments
  (--checkpoint), or --runs-dir with --run-id and --ckp (state edits and patches).
A job that names --runs-dir without both --run-id and --ckp is unresolved: it loads a network this cannot name.

Writes <out>: run, update, collection (reached as a collection), loaded (loaded by a job; job_states: the states of
those jobs), files (used files reaching it), main (a main-text result among them), items, checkpoint (the path under
<work>). Writes <unresolved> and stops with status 1 if there is anything unresolved, as collection_sources.py does
(29 Nov 2026).
"""
import argparse
import os
import re
import shlex
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collection_sources import POOL, parse_jobs, producers  # noqa: E402

CHECKPOINT = re.compile(r"/runs/([^/]+)/model_(\d+)\.pt$")


def flag_value(tokens, flag):
    """The value of --flag (as '--flag v' or '--flag=v'), or None."""
    for i, tok in enumerate(tokens):
        if tok == flag and i + 1 < len(tokens):
            return tokens[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def networks(submit, work):
    """({(run, update)} the job loads itself, problem or None)."""
    try:
        tokens = shlex.split(submit)
    except ValueError:
        tokens = submit.split()
    nets = set()
    for tok in tokens:
        m = CHECKPOINT.search(tok.split("=", 1)[-1])
        if m:
            if not tok.split("=", 1)[-1].startswith(work + "/"):
                return set(), f"checkpoint outside the work directory: {tok}"
            nets.add((m.group(1), int(m.group(2))))
    if flag_value(tokens, "--runs-dir") is not None:
        run, ckp = flag_value(tokens, "--run-id"), flag_value(tokens, "--ckp")
        if run is None or ckp is None or not ckp.isdigit():
            return set(), f"--runs-dir without --run-id and a single --ckp: {submit}"
        nets.add((run, int(ckp)))
    return nets, None


def load_jobs(paths, work):
    """collection_sources.parse_jobs, each job extended by the networks it loads and a problem (or None)."""
    lines = []
    for path in paths:
        with open(path) as fh:
            lines += [ln.rstrip("\n").split("|", 3) for ln in fh if ln.strip()]
    base = parse_jobs(paths, work)
    if len(base) != len(lines):
        raise SystemExit("job dumps parsed inconsistently")
    return [job + networks(submit, work) for job, (_, _, _, submit) in zip(base, lines)]


def trace(rel, find, seen, listed):
    """(collections {(root, run, update)}, loaded {(run, update): {job states}}, unresolved) behind one path."""
    m = POOL.match(rel)
    if m:
        return {(m.group(1), m.group(2), int(m.group(3)))}, {}, set()
    m = re.match(r"^([^/]+)/activations(/episodes)?$", rel)
    if m:
        cols = {c for c in listed if c[0] == m.group(1)}
        return (cols, {}, set()) if cols else (set(), {}, {rel})
    if rel in seen:
        return set(), {}, set()
    seen.add(rel)
    jobs = find(rel)
    if not jobs:
        return set(), {}, {rel}
    cols, loaded, lost = set(), defaultdict(set), set()
    for job in jobs:
        nets, problem = job[5], job[6]
        if problem:
            lost.add(problem)
        for net in nets:
            loaded[net].add(job[2].split(" ")[0])
        for i in job[4]:
            c, l, u = trace(i, find, seen, listed)
            cols |= c
            lost |= u
            for net, states in l.items():
                loaded[net] |= states
    return cols, dict(loaded), lost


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
    find = producers(load_jobs(args.jobs, work))
    listed = pd.read_csv(args.collections, header=None, names=["root", "run", "update", "episodes", "obs", "ages"])
    known = set(zip(listed["root"], listed["run"], listed["update"]))
    used = pd.read_csv(args.used)
    rows, lost = [], []
    for path, main_ in zip(used.path, used.main):
        m = re.match(r"^[^/]+/[^/]+/([^/]+)/raw/(.+)$", path)
        if not m:
            raise SystemExit(f"{path}: not a raw result file")
        cols, loaded, unresolved = trace(m.group(2), find, set(), known)
        lost += [(path, u) for u in sorted(unresolved)]
        nets = {(run, up): [True, False, set()] for _, run, up in cols}
        for net, states in loaded.items():
            nets.setdefault(net, [False, False, set()])
            nets[net][1], nets[net][2] = True, states
        if not nets and not unresolved:
            lost.append((path, "(no network among its inputs)"))
        rows += [(run, up, c, l, ";".join(sorted(s)), path, bool(main_), m.group(1))
                 for (run, up), (c, l, s) in nets.items()]
    d = pd.DataFrame(rows, columns=["run", "update", "collection", "loaded", "job_states", "path", "main", "item"])
    out = (d.groupby(["run", "update"])
           .agg(collection=("collection", "any"), loaded=("loaded", "any"),
                job_states=("job_states", lambda x: ";".join(sorted({s for v in x for s in v.split(";") if s}))),
                files=("path", "nunique"), main=("main", "any"),
                items=("item", lambda x: ";".join(sorted(set(x)))))
           .reset_index().sort_values(["run", "update"]))
    out["checkpoint"] = [f"runs/{r}/model_{u:06d}.pt" for r, u in zip(out["run"], out["update"])]
    out.to_csv(args.out, index=False)
    pd.DataFrame(lost, columns=["used_file", "unresolved"]).to_csv(args.unresolved, index=False)
    print(f"{len(used)} used files -> {len(out)} checkpoints of {out['run'].nunique()} runs "
          f"({int(out.main.sum())} behind a main-text result; {int((out.loaded & ~out.collection).sum())} loaded "
          f"only by a job, not recorded as a collection) -> {args.out}; {len(lost)} unresolved -> {args.unresolved}")
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main())
