"""List every recorded collection from its meta file, for the supplement's collections table.

    python scripts/mt2/collection_list.py --mt2-dir <cluster mt2 dir> --out-csv collections.csv

Walks <mt2-dir>/<root>/activations/episodes/<run>_<update>/pool/collection_meta*.json and writes one row per
collection: root, run, update, episodes, history (stored observations per record), fixed ages joined by dashes.
Raises on a pool without a meta file, on more than one meta file, and on a meta file missing a field.
"""
import argparse
import csv
import json
import pathlib

FIELDS = ("run", "ckp", "episodes", "obs_history", "fixed_ages")


def rows(mt2_dir):
    out = []
    for pool in sorted(pathlib.Path(mt2_dir).glob("*/activations/episodes/*/pool")):
        metas = sorted(pool.glob("collection_meta*.json"))
        if len(metas) != 1:
            raise SystemExit(f"{pool}: {len(metas)} meta files")
        meta = json.load(open(metas[0]))
        missing = [k for k in FIELDS if k not in meta]
        if missing:
            raise SystemExit(f"{metas[0]}: fields missing: {missing}")
        root = pool.parents[3].name   # <root>/activations/episodes/<run>_<update>/pool
        out.append((root, meta["run"], int(meta["ckp"]), int(meta["episodes"]), int(meta["obs_history"]),
                    "-".join(str(a) for a in meta["fixed_ages"])))
    if not out:
        raise SystemExit(f"no collections under {mt2_dir}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mt2-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    found = rows(args.mt2_dir)
    with open(args.out_csv, "w", newline="") as fh:
        csv.writer(fh).writerows(found)
    print(f"{len(found)} collections -> {args.out_csv}")


if __name__ == "__main__":
    main()
