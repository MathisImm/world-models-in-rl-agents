"""Do read-outs fitted on recordings of different size steer the same way? Pairs of read-outs of one network.

    readout_pool_agreement.py --pair LABEL SMALL.npz LARGE.npz [--pair ...] --target past_offset_8 --out <csv>

Over training, the edits write along read-outs fitted on two recording sizes: the path fade of Fig. 3d on the
800-episode training-curve recordings at most updates, and on the 2,400-episode recordings at 2,000 and, on structured
64, at 200, 400 and 1,000 (the read-outs that existed were reused). Where one network has a read-out of the same target
fitted on each - structured 64, seeds 1-3, at 200, 400 and 1,000: the observation patch's read-outs on the 800-episode
recordings and the path fade's on the 2,400-episode ones - this compares the two, from the saved files alone
(linear_readout.py --save-readout, with the .csv of the same name beside each .npz), in the metric of LARGE's state
covariance S, the metric the edits are sized in:

  * cos1, cos2: the principal cosines between the two read-outs' weights, whitened (L'W, S = LL'); 1: the same plane;
  * corr_k: the correlation over states with covariance S of the values the two read-outs decode, per coordinate k;
  * seen_k: of a unit edit made with SMALL's read-out (the whitened minimal edit the interventions make, along S_s W_s),
    the share LARGE's read-out decodes, per coordinate (1: it sees all of it); seen_rev_k the same the other way;
  * r2_small, r2_large: each read-out's test R^2 for the target, from its .csv, and n_train of each.

Stops on a missing file, a missing target or a target fitted on a different input (30 Nov 2026).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def load(path, target):
    """(weights (d, k), state covariance (d, d), input, r2, n_train) of one saved read-out and its .csv."""
    if not os.path.isfile(path):
        raise SystemExit(f"{path} missing")
    csv = os.path.splitext(path)[0] + ".csv"
    if not os.path.isfile(csv):
        raise SystemExit(f"{csv} missing (the read-out's metrics, written beside the .npz)")
    data = np.load(path)
    if f"{target}_weights" not in data:
        raise SystemExit(f"{path}: no read-out of {target}")
    w = np.atleast_2d(data[f"{target}_weights"].T).T
    rows = pd.read_csv(csv)
    rows = rows[(rows.target == target) & (rows.metric == "r2")]
    if len(rows) != 1:
        raise SystemExit(f"{csv}: {len(rows)} r2 rows for {target} (need one)")
    if rows.input.iloc[0] != str(data["input"]):
        raise SystemExit(f"{csv}: input {rows.input.iloc[0]}, the .npz says {data['input']}")
    return w, data["state_cov"], str(data["input"]), float(rows.value.iloc[0]), int(rows.n_train.iloc[0])


def principal_cosines(a, b, cov):
    """Cosines of the principal angles between span(a) and span(b), both whitened by cov."""
    chol = np.linalg.cholesky(cov)
    qa, _ = np.linalg.qr(chol.T @ a)
    qb, _ = np.linalg.qr(chol.T @ b)
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)


def decoded_correlation(wa, wb, cov):
    """Per coordinate, the correlation of the two decoded values over states with covariance cov."""
    cross = np.einsum("dk,de,ek->k", wa, cov, wb)
    va, vb = np.einsum("dk,de,ek->k", wa, cov, wa), np.einsum("dk,de,ek->k", wb, cov, wb)
    return cross / np.sqrt(va * vb)


def seen_share(w_from, cov_from, w_to):
    """Per coordinate, the share of a unit whitened minimal edit made with (w_from, cov_from) that w_to decodes: the
    diagonal of w_to' D, with D = A (w_from' A)^-1 and A = cov_from w_from, the edit for each unit change."""
    axes = cov_from @ w_from
    edits = axes @ np.linalg.inv(w_from.T @ axes)
    return np.diag(w_to.T @ edits)


def compare(label, small, large, target):
    ws, ss, inp_s, r2s, ns = load(small, target)
    wl, sl, inp_l, r2l, nl = load(large, target)
    if inp_s != inp_l:
        raise SystemExit(f"{label}: read-outs on different inputs ({inp_s}, {inp_l})")
    if ws.shape != wl.shape:
        raise SystemExit(f"{label}: weights of shape {ws.shape} and {wl.shape}")
    row = {"pair": label, "target": target, "input": inp_s}
    for i, c in enumerate(principal_cosines(ws, wl, sl), 1):
        row[f"cos{i}"] = c
    for name, values in (("corr", decoded_correlation(ws, wl, sl)), ("seen", seen_share(ws, ss, wl)),
                         ("seen_rev", seen_share(wl, sl, ws))):
        for k, v in enumerate(values, 1):
            row[f"{name}_{k}"] = v
    row.update(r2_small=r2s, r2_large=r2l, n_train_small=ns, n_train_large=nl)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("LABEL", "SMALL", "LARGE"))
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    labels = [p[0] for p in args.pair]
    if len(set(labels)) != len(labels):
        raise SystemExit("pair labels must be unique")
    out = pd.DataFrame([compare(label, s, l, args.target) for label, s, l in args.pair])
    out.to_csv(args.out, index=False)
    nums = out.select_dtypes("number")
    print(pd.DataFrame({"min": nums.min(), "max": nums.max()}).round(3).to_string())
    print(f"{len(out)} pairs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
