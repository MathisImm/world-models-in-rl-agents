"""Do two read-out targets occupy the same directions in the state, or only look alike because their labels agree?

    readout_overlap.py --episodes-dir <pool> --config-path <yaml> [--input c] [--margin 3] [--split-seed 0]

home_water and nearest_water name the same cell at 78-92 % of states, and their pooled read-outs are the same plane:
principal-angle cosines of 0.99 / 0.98 and 1.00 / 0.99 on the two pilots. That is what the label overlap predicts and
it says nothing about whether the state holds a separate home code, because a ridge fit minimises total error and is
therefore dominated by the states where the two labels agree. A distinct component living in the 8-22 % where they
differ would contribute almost nothing to the pooled fit and would be invisible at 0.99 - the same blindness that
makes a pooled probe unable to speak about an age band.

So both read-outs are fitted twice: on every eligible state, and on the states where the two cells are at least
`--margin` tiles apart. If the subspaces separate on the disagreement stratum there are two codes with overlapping
labels, and an intervention has to fire on that stratum to tell them apart. If they stay together there is one code
with two names, and running the interchange on both is running it twice.

Reported as the cosines of the principal angles between the two 2-D subspaces (1.0 = the same plane), for the
read-out weights and for the whitened steering axes the edits actually move along.
"""
import argparse

import numpy as np
import yaml

from rlmt_repro.probing.episode_data import load_records
from rlmt_repro.probing.episode_probes import splits_of
from rlmt_repro.probing.linear_readout import fit_ridge
from rlmt_repro.probing.memory_probes import drink_site_targets, nearest_targets


def principal_cosines(a, b):
    """Cosines of the principal angles between the column spaces of `a` and `b`; 1.0 means the same plane."""
    qa, _ = np.linalg.qr(np.asarray(a, dtype=np.float64))
    qb, _ = np.linalg.qr(np.asarray(b, dtype=np.float64))
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)


def whitened_axes(weights, x):
    """The axes an edit steers along: Sigma W, the read-out's directions in the metric the states actually vary in."""
    cov = np.cov(np.asarray(x, dtype=np.float64), rowvar=False)
    return cov @ np.asarray(weights, dtype=np.float64)


def fit_on(x, y, splits, keep):
    """Ridge read-out fitted only on the states in `keep`, with the splits restricted the same way."""
    sub = {name: np.array([i for i in idx if keep[i]]) for name, idx in splits.items()}
    short = {name: len(idx) for name, idx in sub.items() if len(idx) < 50}
    if short:
        raise SystemExit(f"too few states to fit on this stratum: {short}; widen --margin or use a larger collection")
    return fit_ridge(x, y, sub), {name: len(idx) for name, idx in sub.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--input", default="c", choices=("c", "h"))
    ap.add_argument("--margin", type=float, default=3.0,
                    help="tiles the two remembered cells must differ by to count as a disagreement")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args(argv)

    records = load_records(args.episodes_dir, "sampled", args.split_seed)
    x = records.inputs[args.input]
    splits = splits_of(records.meta["split"])

    near, near_ok = nearest_targets(records, "water")[:2]
    drink = drink_site_targets(records)
    home, home_ok = drink["home_water"]
    both = near_ok & home_ok
    apart = np.linalg.norm(near - home, axis=1)
    disagree = both & (apart >= args.margin)
    print(f"states with both targets: {int(both.sum())}   of which the cells differ by >= {args.margin:g} tiles: "
          f"{int(disagree.sum())} ({disagree.mean():.1%} of all records)")
    print(f"median separation where both exist: {np.median(apart[both]):.1f} tiles")

    for label, keep in (("all eligible states", both), (f"only where they differ by >= {args.margin:g}", disagree)):
        (wn, *_), n_near = fit_on(x, near, splits, keep)
        (wh, *_), _ = fit_on(x, home, splits, keep)
        w = principal_cosines(wn, wh)
        a = principal_cosines(whitened_axes(wn, x[splits["train"]]), whitened_axes(wh, x[splits["train"]]))
        print(f"\n{label}   (train/val/test = {n_near['train']}/{n_near['validation']}/{n_near['test']})")
        print(f"   read-out weights : {w[0]:.3f} / {w[1]:.3f}")
        print(f"   steering axes    : {a[0]:.3f} / {a[1]:.3f}")


if __name__ == "__main__":
    main()
