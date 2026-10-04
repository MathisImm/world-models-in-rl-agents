"""Verify a probe run before its collection is queued for deletion (plan D7: Mathis performs every deletion).

    python -m rlmt_repro.probing.verify_outputs --episodes-dir <.../pool> --probe-dir <probe out-dir> \
        --targets position --inputs c,h,obs --queue <deletion_queue.csv>

All checks must pass:
  * the collection is complete: as many episode files as its metadata declares;
  * every (target, input) fit has a results row with a finite headline metric on a non-empty test set;
  * every fit saved its test predictions.
Then one row is appended to the queue CSV, with the columns of Paper/deletion_queue.csv: the collection directory, its
size, the probe directory that replaces it and what was verified. Nothing is deleted. On any failure the script exits
non-zero and appends nothing.
"""
import argparse
import csv
import glob
import json
import math
import os
import time

HEADLINE = {"position": "accuracy_per_coordinate", "hp": "mae", "food": "mae", "water": "mae", "tile_type": "accuracy"}
QUEUE_FIELDS = ["path", "size_gb", "reason", "outputs_that_replace_it", "verified_by", "date_added"]
META_FILES = ("collection_meta_episodes_v3.json", "collection_meta_episodes_v2.json", "collection_meta_episodes_v1.json")


def collection_status(episodes_dir):
    """(declared, found) episode counts of a collection directory."""
    metas = [m for m in META_FILES if os.path.exists(os.path.join(episodes_dir, m))]
    if len(metas) != 1:
        raise SystemExit(f"{episodes_dir}: expected exactly one of {META_FILES}, found {metas}")
    with open(os.path.join(episodes_dir, metas[0])) as fh:
        declared = int(json.load(fh)["episodes"])
    return declared, len(glob.glob(os.path.join(episodes_dir, "episode_*.pt")))


def missing_fits(results_csv, targets, inputs):
    """(target, input) pairs without a finite headline metric on a non-empty test set."""
    if not os.path.exists(results_csv):
        return [(t, i) for t in targets for i in inputs]
    good = set()
    with open(results_csv) as fh:
        for row in csv.DictReader(fh):
            target = row["target"]
            if target not in HEADLINE or row["metric"] != HEADLINE[target] or row.get("stratum", "all") != "all":
                continue
            try:
                ok = math.isfinite(float(row["value"])) and int(float(row["n_test"])) > 0
            except (TypeError, ValueError):
                ok = False
            if ok:
                good.add((target, row["input"]))
    return [(t, i) for t in targets for i in inputs if (t, i) not in good]


def missing_predictions(probe_dir, targets, inputs, record_set="sampled", model="mlp", split_seed=0, refit=0):
    """Fits whose saved test predictions are absent (file names as written by episode_probes)."""
    missing = []
    for t in targets:
        for i in inputs:
            name = f"pred_{record_set}_{t}_{i}_{model}_split{split_seed}_refit{refit}.npz"
            if not os.path.exists(os.path.join(probe_dir, name)):
                missing.append(name)
    return missing


def dir_size_gb(path):
    return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(path) for f in files) / 1e9


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes-dir", required=True, help=".../episodes/<run>_NNNNNN/pool")
    p.add_argument("--probe-dir", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--queue", required=True, help="deletion queue CSV to append to (created with a header if absent)")
    args = p.parse_args(argv)
    targets = [t for t in args.targets.split(",") if t]
    inputs = [i for i in args.inputs.split(",") if i]
    unknown = [t for t in targets if t not in HEADLINE]
    if unknown:
        raise SystemExit(f"no headline metric known for targets {unknown}")
    declared, found = collection_status(args.episodes_dir)
    problems = []
    if found != declared:
        problems.append(f"collection has {found} episode files, its metadata declares {declared}")
    fits = missing_fits(os.path.join(args.probe_dir, "results.csv"), targets, inputs)
    if fits:
        problems.append(f"fits without a finite headline metric: {fits}")
    preds = missing_predictions(args.probe_dir, targets, inputs)
    if preds:
        problems.append(f"missing prediction files: {preds}")
    if problems:
        raise SystemExit("verification failed, nothing queued:\n  " + "\n  ".join(problems))
    collection = os.path.dirname(os.path.abspath(args.episodes_dir.rstrip("/")))
    row = {"path": collection, "size_gb": round(dir_size_gb(collection), 3),
           "reason": "collection probed and verified by verify_outputs",
           "outputs_that_replace_it": os.path.abspath(args.probe_dir),
           "verified_by": f"{len(targets) * len(inputs)} fits with finite metrics and predictions; {found} episode files as declared",
           "date_added": time.strftime("%Y-%m-%d")}
    new = not os.path.exists(args.queue)
    with open(args.queue, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=QUEUE_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(f"verified and queued {collection} ({row['size_gb']} GB)")


if __name__ == "__main__":
    main()
