"""Complete intervention shards stopped by the time limit: rerun each job's own command over the episodes it did not reach.

    continue_shards.py --sacct <dump> [--sacct ...] --status <shard_status csv> --shard <out csv> [--shard ...]
                       --sbatch "<sbatch command and options>" [--submit]

Every intervention episode reseeds the environment and the policy from --collection-seed and its index, so the
episodes a stopped job did not reach can be run by a second job with the same arguments and --first-episode K,
where K is the number of episodes the first job completed (shard_status.py, from its log). The continuation writes
<shard>_from<K>.csv next to the shard; the analyses pool the two as parts of one run (necessity / path_fade pool the
shards of a run, prereturn.py --pool, position_edit.py --pool). Only the stream that draws intervention moments and
arms restarts, so the continuation is a sample of the same design, not a copy of what the first job would have done.

Refused: a shard whose current job finished, has no log, was not an intervention job, already passed --first-episode,
or whose continuation file exists. Without --submit the commands are printed (2026-10-08).
"""
import argparse
import csv
import os
import shlex
import subprocess
import sys

SLURM = "scripts/cluster/mt2_intervene_tinyfat.slurm"


def submit_lines(paths):
    lines = {}
    for path in paths:
        for line in open(path):
            parts = line.rstrip("\n").split("|", 4)
            if len(parts) == 5:
                lines[parts[0]] = parts[4]
    return lines


def continuation(submit, completed, requested, out_csv):
    """The job's own arguments with --first-episode and a new --out-csv; raises if the design does not allow it."""
    words = shlex.split(submit)
    if SLURM not in words:
        raise ValueError(f"not an intervention job: {submit[:120]}")
    args = words[words.index(SLURM) + 1:]
    if "--first-episode" in args:
        raise ValueError(f"{out_csv}: the stopped job was itself a continuation; continue from its own file")
    if args[args.index("--out-csv") + 1] != out_csv or int(args[args.index("--episodes") + 1]) != requested:
        raise ValueError(f"{out_csv}: submit line and status table disagree")
    if not 0 < completed < requested:
        raise ValueError(f"{out_csv}: completed {completed} of {requested}, nothing to continue")
    new_csv = out_csv[:-4] + f"_from{completed}.csv"
    args[args.index("--out-csv") + 1] = new_csv
    return args + ["--first-episode", str(completed)], new_csv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sacct", action="append", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--shard", action="append", required=True)
    ap.add_argument("--sbatch", required=True, help='e.g. "sbatch --parsable --constraint=kl|sl"')
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args(argv)
    lines = submit_lines(args.sacct)
    with open(args.status, newline="") as fh:
        status = [r for r in csv.DictReader(fh) if r["superseded"] == "False"]
    by_csv = {r["out_csv"]: r for r in status}
    for shard in args.shard:
        r = by_csv.get(shard)
        if r is None:
            raise SystemExit(f"{shard}: no current job in the status table")
        if r["finished"] != "False" or r["log_missing"] == "True":
            raise SystemExit(f"{shard}: finished={r['finished']}, log_missing={r['log_missing']}; not continued")
        cont, new_csv = continuation(lines[r["job_id"]], int(r["completed_episodes"]), int(r["requested_episodes"]), shard)
        if os.path.exists(new_csv):
            raise SystemExit(f"{new_csv} exists")
        cmd = shlex.split(args.sbatch) + [f"--job-name={r['name']}_cont", SLURM] + cont
        print(f"{r['name']}: episodes {r['completed_episodes']}-{int(r['requested_episodes']) - 1} -> {new_csv}")
        if args.submit:
            out = subprocess.run(cmd, capture_output=True, text=True)
            if out.returncode != 0:
                raise SystemExit(f"sbatch failed for {shard}: {out.stderr}")
            print(f"  job {out.stdout.strip()}")
        else:
            print("  " + shlex.join(cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
