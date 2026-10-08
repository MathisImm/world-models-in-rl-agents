"""Audit the results tree: is every item complete, and does what it points to exist?

    tree_audit.py <progress.json> --repo <rl-mt-repro checkout> [--existing-dirs <listing>]

The results tree (the ledger's progress.json) holds every result, decision and status of the mt2 programme. Before the
Results are written every leaf must say what it found and where the data are. Per leaf:

  * done        - needs `where` (the result folder), `note` (the result, with numbers) and `scripts` (what produced
                  and reads it); every listed script must exist in the repo. Manuscript decisions (ids P.*) carry
                  no data: done needs only the `note` with the decision;
  * running / queued - listed for a check against the queue: the tree cannot tell whether a job is still alive;
  * decide / build / gated - open manuscript decisions, listed;
  * optional / rejected - need a `note` saying why (rejected) or what would decide it (optional).

--existing-dirs: a listing of the work directory and its interventions directory (one name per line, e.g. from
`ls $MT2_WORK $MT2_WORK/interventions`). Every result-folder name in `where` (<name>_<7-hex commit>) must appear in
it. Without the listing that check is reported as not run, never as passed.

Prints every finding and exits 1 if any leaf is incomplete (2026-10-08, results tree audit before the Results draft).
"""
import argparse
import json
import pathlib
import re
import sys

FOLDER = re.compile(r"\b([A-Za-z0-9][A-Za-z0-9_]*_[0-9a-f]{7})\b")
OPEN = ("running", "queued")
DECISIONS = ("decide", "build", "gated")
MANUSCRIPT = "P."   # manuscript decisions: no result folder, no scripts
KNOWN = ("done", "rejected", "optional") + OPEN + DECISIONS


def leaves(nodes):
    for n in nodes:
        if n.get("children"):
            yield from leaves(n["children"])
        else:
            yield n


def audit(tree, repo, existing=None):
    """(problems, open items) as lists of (id, message)."""
    problems, open_items = [], []
    for n in leaves(tree["nodes"]):
        i, status = n.get("id", "?"), n.get("status")
        if status not in KNOWN:
            problems.append((i, f"status {status!r} is not one of {KNOWN}"))
            continue
        if status == "done":
            for field in (("note",) if i.startswith(MANUSCRIPT) else ("where", "note", "scripts")):
                if not n.get(field):
                    problems.append((i, f"done without {field}"))
        if status in ("rejected", "optional") and not n.get("note"):
            problems.append((i, f"{status} without a note saying why"))
        for script in n.get("scripts") or []:
            if not (pathlib.Path(repo) / script).exists():
                problems.append((i, f"script {script} not in the repo"))
        if existing is not None:
            for folder in FOLDER.findall(n.get("where") or ""):
                if folder not in existing:
                    problems.append((i, f"result folder {folder} not in the listing"))
        if status in OPEN:
            open_items.append((i, f"{status}: check against the queue - {n.get('title', '')}"))
        if status in DECISIONS:
            open_items.append((i, f"{status}: open decision - {n.get('title', '')}"))
    return problems, open_items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tree")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--existing-dirs", default=None)
    args = ap.parse_args(argv)
    tree = json.load(open(args.tree))
    existing = None
    if args.existing_dirs:
        existing = {line.strip().rstrip("/").split("/")[-1] for line in open(args.existing_dirs) if line.strip()}
    problems, open_items = audit(tree, args.repo, existing)
    n = sum(1 for _ in leaves(tree["nodes"]))
    print(f"{n} leaves; {len(problems)} problems; {len(open_items)} open items")
    if existing is None:
        print("result folders: not checked (no --existing-dirs)")
    for i, msg in problems:
        print(f"PROBLEM {i}: {msg}")
    for i, msg in open_items:
        print(f"OPEN    {i}: {msg}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
