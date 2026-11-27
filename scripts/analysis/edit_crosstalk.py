"""How much does an edit of one read-out move another? Cross-talk of the minimum-norm edit and principal angles.

    edit_crosstalk.py <readout npz> [...] --pairs edited:read,... --cosine-pairs a:b,... --out-csv <csv>

For a read-out W_a (on c, saved by linear_readout.py with the state covariance S), the edit that changes the decoded
value of a by one unit runs along S W_a (W_a' S W_a)^-1. Applied to read-out b it moves the decoded value of b by

    M = W_b' S W_a (W_a' S W_a)^-1,

so M near 0 means independent edits and near the identity means an edit of a is also an edit of b. Also the cosines of
the principal angles between the two edit subspaces in the whitened metric (L' W, S = L L'). Unlike readout_overlap.py
it refits nothing: it reads the read-outs the interventions actually steer along. The analysis behind the water-path
overlap of 5 October (results tree X.7, II.2.d).

--pairs gives M for each edited:read pair, --cosine-pairs the principal cosines (unitless, so also for read-outs in
other units, such as the position in cells). Writes <csv> (27 Nov 2026, the supplementary cross-talk table): run (the
file name before "_readout"), kind (crosstalk: entry "<read axis><edited axis>", e.g. "xx", from M's rows and columns;
cosine: entry "1", "2", largest first), edited, read, entry, value.
"""
import argparse
import os

import numpy as np
import pandas as pd

def cross_talk(W, S, a, b):
    return W[b].T @ S @ W[a] @ np.linalg.inv(W[a].T @ S @ W[a])


def principal_cosines(W, S, a, b):
    L = np.linalg.cholesky(S)
    qa, _ = np.linalg.qr(L.T @ W[a])
    qb, _ = np.linalg.qr(L.T @ W[b])
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def parse_pairs(text):
    pairs = [tuple(p.split(":")) for p in text.split(",")]
    if any(len(p) != 2 for p in pairs):
        raise SystemExit(f"pairs must be a:b, got {text}")
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("readouts", nargs="+")
    ap.add_argument("--pairs", required=True, help="comma-separated edited:read pairs for the cross-talk M")
    ap.add_argument("--cosine-pairs", required=True, help="comma-separated a:b pairs for the principal cosines")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    np.set_printoptions(precision=2, suppress=True)
    pairs, cos_pairs = parse_pairs(args.pairs), parse_pairs(args.cosine_pairs)
    rows = []
    for path in args.readouts:
        name = os.path.basename(path)
        if "_readout" not in name:
            raise SystemExit(f"{path}: no run name before _readout")
        run = name[:name.index("_readout")]
        z = np.load(path, allow_pickle=True)
        S = z["state_cov"].astype(float)
        W = {k[:-len("_weights")]: z[k].astype(float) for k in z.files if k.endswith("_weights")}
        for a, b in pairs + cos_pairs:
            if a not in W or b not in W:
                raise SystemExit(f"{path}: read-out {a if a not in W else b} missing (has {sorted(W)})")
        print(f"== {path}")
        for a, b in pairs:
            if W[a].shape[1] != 2 or W[b].shape[1] != 2:
                raise SystemExit(f"{path}: {a}:{b}: the cross-talk table expects two axes per read-out")
            M = cross_talk(W, S, a, b)
            print(f"  edit {a:16s} -> decoded {b:16s} per unit: {M.ravel()}")
            rows += [dict(run=run, kind="crosstalk", edited=a, read=b, entry="xy"[r] + "xy"[c], value=M[r, c])
                     for r in range(2) for c in range(2)]
        for a, b in cos_pairs:
            cos = principal_cosines(W, S, a, b)
            print(f"  {a:16s} ~ {b:16s} principal cosines {cos}")
            rows += [dict(run=run, kind="cosine", edited=a, read=b, entry=str(k + 1), value=v) for k, v in enumerate(cos)]
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"{len(rows)} rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
