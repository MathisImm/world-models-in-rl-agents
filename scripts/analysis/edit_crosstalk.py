"""How much does an edit of one read-out move another? Cross-talk of the minimum-norm edit and principal angles.

    edit_crosstalk.py <readout npz> [...] [--pairs nearest_water:past_offset_8,...]

For a read-out W_a (on c, saved by linear_readout.py with the state covariance S), the edit that changes the decoded
value of a by one unit runs along S W_a (W_a' S W_a)^-1. Applied to read-out b it moves the decoded value of b by

    M = W_b' S W_a (W_a' S W_a)^-1,

so M near 0 means independent edits and near the identity means an edit of a is also an edit of b. Also the cosines of
the principal angles between the two edit subspaces in the whitened metric (L' W, S = L L'). Unlike readout_overlap.py
it refits nothing: it reads the read-outs the interventions actually steer along. The analysis behind the water-path
overlap of 5 October (results tree X.7, II.2.d).
"""
import argparse

import numpy as np

DEFAULT_PAIRS = ("nearest_water:past_offset_8,past_offset_8:nearest_water,nearest_foliage:past_offset_8,"
                 "nearest_water:nearest_foliage,home_water:past_offset_8,nearest_water:spawn_offset,"
                 "home_water:position,position:home_water,past_offset_8:spawn_offset")


def cross_talk(W, S, a, b):
    return W[b].T @ S @ W[a] @ np.linalg.inv(W[a].T @ S @ W[a])


def principal_cosines(W, S, a, b):
    L = np.linalg.cholesky(S)
    qa, _ = np.linalg.qr(L.T @ W[a])
    qb, _ = np.linalg.qr(L.T @ W[b])
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("readouts", nargs="+")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS, help="comma-separated edited:read pairs")
    args = ap.parse_args(argv)
    np.set_printoptions(precision=2, suppress=True)
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    for path in args.readouts:
        z = np.load(path, allow_pickle=True)
        S = z["state_cov"].astype(float)
        W = {k[:-len("_weights")]: z[k].astype(float) for k in z.files if k.endswith("_weights")}
        print(f"== {path}")
        for a, b in pairs:
            if a not in W or b not in W:
                raise SystemExit(f"{path}: read-out {a if a not in W else b} missing (has {sorted(W)})")
            print(f"  edit {a:16s} -> decoded {b:16s} per unit: {cross_talk(W, S, a, b).ravel()}  "
                  f"principal cosines {principal_cosines(W, S, a, b)}")


if __name__ == "__main__":
    main()
