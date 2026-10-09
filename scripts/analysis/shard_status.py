"""Which intervention shards finished, and how many episodes did each one complete?

    shard_status.py --sacct <dump> [--sacct <dump> ...] --log-dir <logs> --out-csv <status csv>

Every intervention job writes its rows per episode and flushes them, so a job stopped by the time limit leaves a valid
CSV with the episodes it completed. Whether a shard finished, and how much of its design it covers, is therefore not
in the CSV: the requested number of episodes is in the job's submit line, and the completed ones are in its log
(`--debug` prints "episode k: ..." after each episode, and a finished job ends with "<n> events -> <csv>").

--sacct: the pipe-separated output of `sacct -X -P -n -o JobID,JobName,State,End,SubmitLine` (one per cluster; jobs
ran on Woody and on TinyFat). Only jobs of scripts/cluster/mt2_intervene_tinyfat.slurm with an --out-csv are read.
--log-dir: the directory of the job logs (intervene_<name>_<id>.log).

Per job: out_csv, job id, name, Slurm state, end time, requested episodes, completed episodes (one more than the last
"episode k" line), whether the log shows the final "events ->" line, and the events it reports. When several jobs wrote
the same CSV (resubmissions), the last to end is the one whose rows are on disk; the others are kept with
`superseded` set. A job whose log is missing is reported with completed episodes empty and `log_missing` set - never
guessed. The status table is read by sample_sizes.py (2026-10-08, sample sizes for the paper).
"""
import argparse
import csv
import os
import re
import shlex
import sys

EPISODE = re.compile(r"^episode (\d+): (\d+) events so far")
FINAL = re.compile(r"^(\d+) events -> (\S+)")
FIELDS = ["out_csv", "job_id", "name", "state", "end", "requested_episodes", "completed_episodes", "finished",
          "events_logged", "log_missing", "superseded"]


CONTINUED = re.compile(r"^continuation of \S+: episodes \d+-\d+ -> (\S+)$")
NOTHING = re.compile(r"the first job finished; nothing to continue$")


def deferred_csv(path):
    """The file a deferred continuation (mt2_continue_tinyfat.slurm) writes, from its log; None when it had nothing
    to continue or has not started."""
    if not os.path.exists(path):
        return None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = CONTINUED.match(line.strip())
            if m:
                return m.group(1)
            if NOTHING.search(line.strip()):
                return None
    return None


def submit_args(line):
    """--episodes and --out-csv from a submit line, or None if it is not an intervention job. For a deferred
    continuation (mt2_continue_tinyfat.slurm) the file is only known from its log: out-csv is returned as None."""
    if "mt2_continue_tinyfat.slurm" in line:
        words = shlex.split(line)
        if "--episodes" not in words:
            raise ValueError(f"continuation job without --episodes: {line[:200]}")
        return int(words[words.index("--episodes") + 1]), None
    if "mt2_intervene_tinyfat.slurm" not in line:
        return None
    words = shlex.split(line)
    get = lambda flag: words[words.index(flag) + 1] if flag in words else None
    out, episodes = get("--out-csv"), get("--episodes")
    if out is None:
        return None
    if episodes is None:
        raise ValueError(f"intervention job without --episodes: {line[:200]}")
    return int(episodes), out


def read_log(path):
    """(completed episodes, finished, events) from a job log."""
    last, finished, events = -1, False, None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = EPISODE.match(line)
            if m:
                last = int(m.group(1))
                events = int(m.group(2))
                continue
            m = FINAL.match(line)
            if m:
                finished, events = True, int(m.group(1))
    return last + 1, finished, events


def status(sacct_lines, log_dir):
    rows = []
    for line in sacct_lines:
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("|", 4)
        if len(parts) != 5:
            raise ValueError(f"not a JobID|JobName|State|End|SubmitLine row: {line[:200]}")
        job, name, state, end, submit = parts
        parsed = submit_args(submit)
        if parsed is None:
            continue
        requested, out = parsed
        log = os.path.join(log_dir, f"intervene_{name}_{job}.log")
        if out is None:                       # deferred continuation: its file is in its log, or there is none yet
            out = deferred_csv(log)
            if out is None:
                continue
        row = {"out_csv": out, "job_id": job, "name": name, "state": state, "end": end,
               "requested_episodes": requested, "superseded": False}
        if os.path.exists(log):
            completed, finished, events = read_log(log)
            row.update(completed_episodes=completed, finished=finished, events_logged=events, log_missing=False)
        else:
            row.update(completed_episodes="", finished="", events_logged="", log_missing=True)
        rows.append(row)
    latest = {}
    for r in rows:
        if r["out_csv"] not in latest or r["end"] > latest[r["out_csv"]]["end"]:
            latest[r["out_csv"]] = r
    for r in rows:
        r["superseded"] = latest[r["out_csv"]] is not r
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sacct", action="append", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    lines = []
    for path in args.sacct:
        lines += open(path).readlines()
    rows = status(lines, args.log_dir)
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    current = [r for r in rows if not r["superseded"]]
    stopped = [r for r in current if r["finished"] is False]
    missing = [r for r in current if r["log_missing"]]
    print(f"{len(rows)} intervention jobs, {len(current)} shards on disk: {len(stopped)} stopped before the end, "
          f"{len(missing)} without a log -> {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
