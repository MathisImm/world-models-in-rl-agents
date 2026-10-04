"""Linear read-outs of the recurrent state, and whether a counterfactual value can be written into it (plan P3d).

Steering tests whether the policy *reads* a quantity: install a false value in the state and see whether behaviour
follows it. That needs a linear read-out y = W c + b, because the counterfactual edit is then the minimum-norm

    c* = c + W^+ (y* - W c),

which changes the decoded value to y* and leaves everything orthogonal to W untouched. This module measures, per run
and target, whether that is feasible at all:

  * decoding quality of a ridge read-out on the map-grouped test split (error, the constant-predictor error and R^2;
    for vector targets also the share of directions within 45 degrees),
  * the size of the edit that installs a counterfactual value (offsets: rotated by 90 degrees; body state: swapped for
    the opposite end of its range; position: the position of another record), as the median ||dc|| relative to the
    spread of the state itself, and the share of edits beyond one standard deviation of that spread,
  * cross-talk: how much the edit moves the decoded value of every *other* target, in units of that target's own
    spread. Small cross-talk is what makes a steering result specific.

Targets are the ones the causal experiments need: the remembered-resource offsets (world model), the body state (self
model), the agent's position and the path-memory offset. Output: one CSV row per (target, metric).
"""
import argparse
import csv
import os
import time

import numpy as np
import yaml

from .episode_data import body_targets, load_records, playable_bounds
from .episode_probes import code_version, splits_of
from .memory_probes import drink_site_targets, nearest_targets, past_offsets, spawn_targets

LAMBDAS = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
RESULT_FIELDS = ["run", "ckp", "record_set", "input", "target", "split_seed", "metric", "value", "n_train", "n_test",
                 "selected", "seconds", "code_version", "timestamp"]
ROTATE_90 = np.array([[0.0, -1.0], [1.0, 0.0]])
SHRINKAGE = 1e-3  # ridge on the state covariance, as a fraction of its mean eigenvalue
MIN_CONTRAST = 50  # records per tail before a difference of means is used instead of the cross-covariance


EXTRA_TARGETS = ("home_water",)  # opt-in: needs vitals and a drink rule every rise satisfies


def targets_of(records, map_size, map_center, extra=()):
    """{name: (y, mask, kind)} for the targets the causal experiments need; kind drives the counterfactual. `extra`
    adds opt-in targets from EXTRA_TARGETS."""
    unknown = set(extra) - set(EXTRA_TARGETS)
    if unknown:
        raise ValueError(f"unknown extra targets {sorted(unknown)}; choose from {EXTRA_TARGETS}")
    out = {}
    if "home_water" in extra:
        y, ok = drink_site_targets(records)["home_water"]
        out["home_water"] = (y.astype(np.float64), ok, "offset")
    for name, material in (("nearest_water", 1), ("nearest_foliage", 4)):
        y, ok, _, _ = nearest_targets(records, material)
        out[name] = (y.astype(np.float64), ok, "offset")
    y, ok = past_offsets(records, 8)
    out["past_offset_8"] = (y.astype(np.float64), ok, "offset")
    y, ok = spawn_targets(records, "spawn_offset", map_size, map_center)
    out["spawn_offset"] = (y.astype(np.float64), ok, "offset")
    low, _ = playable_bounds(map_size, map_center)
    pos = np.stack([records.meta["row"], records.meta["col"]], 1).astype(np.float64) - low
    out["position"] = (pos, np.ones(len(records), bool), "position")
    for name in ("hp", "food", "water"):
        out[name] = (body_targets(records, name).astype(np.float64)[:, None], np.ones(len(records), bool), "level")
    return out


def fit_ridge(x, y, splits):
    """Ridge read-out with the L2 strength chosen on the validation split; returns weights (zero on columns that are
    constant on the train split), the bias and the strength."""
    tr, va = splits["train"], splits["validation"]
    mean, std = x[tr].mean(0), x[tr].std(0)
    keep = std > 1e-6
    if not keep.any():
        raise ValueError("every input column is constant on the train split")
    scale = std[keep]
    z = lambda idx: (x[idx][:, keep] - mean[keep]) / scale
    gram, rhs = z(tr).T @ z(tr), z(tr).T @ (y[tr] - y[tr].mean(0))
    best = None
    for lam in LAMBDAS:
        w = np.linalg.solve(gram + lam * len(tr) * np.eye(gram.shape[0]), rhs)
        err = np.linalg.norm(z(va) @ w + y[tr].mean(0) - y[va], axis=1).mean()
        if best is None or err < best[0]:
            best = (err, lam, w)
    _, lam, w = best
    full = np.zeros((x.shape[1], y.shape[1]))
    full[keep] = w / scale[:, None]
    return full, y[tr].mean(0) - (mean[keep] / scale) @ w, lam


def mean_difference(x, y, splits):
    """Difference-of-means steering directions (d, k), one per target coordinate, fitted on the train split.

    The ridge read-out is optimised to *read*: its weights are Sigma_cc^-1 Sigma_cy, so they lean on low-variance
    directions that cancel nuisance variance. Writing along them is what pushes a state off the manifold. The
    mean-difference direction is the raw cross-covariance Sigma_cy - for a binary contrast exactly the difference of
    the two class means, and for a continuous coordinate its natural generalisation - so it points along the axis the
    population actually varies on. Levels are contrasted between the bottom and top third, offsets between the
    bottom and top third of each coordinate, which is the same statistic without a whitening step.
    """
    tr = splits["train"]
    xc = x[tr] - x[tr].mean(0)
    out = np.zeros((x.shape[1], y.shape[1]))
    for j in range(y.shape[1]):
        lo, hi = np.quantile(y[tr, j], [1 / 3, 2 / 3])
        low, high = y[tr, j] <= lo, y[tr, j] >= hi
        if low.sum() < MIN_CONTRAST or high.sum() < MIN_CONTRAST:  # too concentrated to contrast: fall back on the
            out[:, j] = xc.T @ (y[tr, j] - y[tr, j].mean()) / max(len(tr) - 1, 1)      # cross-covariance itself
        else:
            out[:, j] = x[tr][high].mean(0) - x[tr][low].mean(0)
    return out


def steer(delta_y, w, direction):
    """The state edit that installs delta_y in the read-out, along the given axes (d, k), scaled by a k x k solve so
    the read-out still moves by exactly delta_y. "pinv" is the special case of the minimum-norm edit in Euclidean
    terms, delta_y @ pinv(w). Pass whitened_axes(w, var) for the edit that is minimal in standard deviations of the
    data instead - the metric LEACE uses for erasure - or mean_difference(...) for the difference-of-means axes."""
    if isinstance(direction, str) and direction == "pinv":
        return delta_y @ np.linalg.pinv(w)
    gram = direction.T @ w                                  # (k, k): how far the read-out moves per unit of each axis
    if np.linalg.matrix_rank(gram) < gram.shape[0]:
        return np.full((len(delta_y), w.shape[0]), np.nan)  # the axes do not span the read-out: no edit is defined
    return np.linalg.solve(gram.T, delta_y.T).T @ direction.T


def whitened_axes(w, cov):
    """Axes (d, k) whose edit is the smallest in the distribution's own metric: the solution of
    min delta' Sigma^-1 delta subject to delta W = delta_y lies in the span of Sigma W. Euclidean minimality is the
    wrong objective because the state is strongly anisotropic and correlated - a short step along a direction the
    states barely use is a large step in the distribution the policy was trained on."""
    return cov @ w


def state_covariance(x, train, shrinkage=SHRINKAGE):
    """Covariance of the training states with a little ridge shrinkage towards its own scale, so the inverse exists
    even where dimensions are constant or collinear. The state has 64 dimensions and tens of thousands of records,
    so the full covariance is well determined and there is no reason to approximate it by its diagonal - which
    would ignore exactly the correlations that make the state anisotropic."""
    cov = np.atleast_2d(np.cov(x[train], rowvar=False))
    return cov + shrinkage * (np.trace(cov) / len(cov)) * np.eye(len(cov))


def mahalanobis_norm(delta, cov):
    """Length of each row of `delta` in standard deviations of the data: sqrt(delta' Sigma^-1 delta)."""
    solved = np.linalg.solve(cov, np.atleast_2d(delta).T).T
    return np.sqrt(np.maximum((np.atleast_2d(delta) * solved).sum(1), 0.0))


def counterfactual(y, kind, rng):
    """The value to install: offsets rotated by 90 degrees, levels swapped to the other end, positions shuffled."""
    if kind == "offset":
        return y @ ROTATE_90.T
    if kind == "level":
        return 100.0 - y
    return y[rng.permutation(len(y))]


def evaluate(name, kind, y, mask, x, splits, readouts, rng):
    """Decoding quality, edit size and cross-talk for one target."""
    sub = {k: v[mask[v]] for k, v in splits.items()}
    if min(len(v) for v in sub.values()) == 0:  # no eligible records in some split (e.g. the resource is always in view)
        return [("insufficient_records", float(len(sub["test"])))], len(sub["train"]), len(sub["test"]), "none"
    w, b, lam = readouts[name]
    te = sub["test"]
    pred, true = x[te] @ w + b, y[te]
    err = np.linalg.norm(pred - true, axis=1)
    const = np.linalg.norm(true - y[sub["train"]].mean(0), axis=1)
    var = ((true - true.mean(0)) ** 2).sum(1).mean()
    metrics = [("error", float(err.mean())), ("constant_predictor_error", float(const.mean())),
               ("r2", float(1 - (err ** 2).mean() / var) if var > 0 else np.nan)]
    if kind != "level":
        angle = np.abs(np.angle(np.exp(1j * (np.arctan2(pred[:, 0], pred[:, 1]) - np.arctan2(true[:, 0], true[:, 1])))))
        metrics.append(("direction_within_45deg", float((angle <= np.pi / 4).mean())))
    # the edits that install the counterfactual value, by the minimum-norm route and along the difference of means
    target = counterfactual(true, kind, rng)
    shift = target - pred
    spread = float(np.sqrt((x[te].var(0)).sum()))
    metrics.append(("readout_weight_norm", float(np.linalg.norm(w))))  # zero: constant read-out, steering is impossible
    dim = mean_difference(x, y, {"train": sub["train"]})
    cov = state_covariance(x, sub["train"])
    # Reference for the whitened length: a real centred state. In d dimensions that is about sqrt(d), so a raw
    # Mahalanobis number means nothing on its own - what matters is the edit as a fraction of it.
    state_maha = float(np.median(mahalanobis_norm(x[te] - x[sub["train"]].mean(0), cov)))
    metrics.append(("state_mahalanobis", state_maha))
    routes = (("", steer(shift, w, "pinv")), ("dim_", steer(shift, w, dim)),
              ("wht_", steer(shift, w, whitened_axes(w, cov))))
    for tag, delta in routes:
        if np.isnan(delta).all():  # the difference-of-means axes do not span this read-out
            metrics.append((f"{tag}edit_undefined", 1.0))
            continue
        step = np.linalg.norm(delta, axis=1)
        # Euclidean length flatters an edit that runs along a direction the states barely vary on, so the same edit is
        # also measured in standard deviations of the training states (Mahalanobis): that is the off-manifold risk.
        maha = mahalanobis_norm(delta, cov)
        metrics += [(f"{tag}edit_norm", float(np.nanmedian(step))),
                    (f"{tag}edit_norm_over_spread", float(np.nanmedian(step) / spread) if spread else np.nan),
                    (f"{tag}share_edits_above_one_spread", float(np.mean(step > spread))),
                    (f"{tag}edit_mahalanobis", float(np.nanmedian(maha))),
                    (f"{tag}edit_maha_over_state", float(np.nanmedian(maha) / state_maha) if state_maha else np.nan),
                    (f"{tag}share_edits_above_one_state", float(np.mean(maha > state_maha)))]
        if not tag:
            metrics.append(("state_spread", spread))
        for other, (w_o, b_o, _) in readouts.items():
            if other == name or np.linalg.norm(w_o) == 0:
                continue
            moved = delta @ w_o                                       # how the other read-out follows this edit
            other_spread = float(np.sqrt(((x[te] @ w_o + b_o).var(0)).sum()))
            metrics.append((f"{tag}crosstalk_{other}",
                            float(np.nanmedian(np.linalg.norm(moved, axis=1)) / other_spread) if other_spread else np.nan))
            # Direction, not only size: is the other target dragged by exactly -shift, as it must be if it is computed
            # from this one in a common frame (slope 1), or is it left alone because it is stored in its own right
            # (slope 0)? Only defined between two-dimensional spatial targets.
            if kind != "level" and w_o.shape[1] == shift.shape[1] and shift.shape[1] == 2:
                denom = float((shift ** 2).sum())
                slope = -float((moved * shift).sum() / denom) if denom else np.nan
                total = float((moved ** 2).sum())
                explained = 1 - float(((moved + slope * shift) ** 2).sum()) / total if total else np.nan
                metrics += [(f"{tag}crosstalk_slope_{other}", slope),
                            (f"{tag}crosstalk_explained_{other}", explained)]
    return metrics, len(sub["train"]), len(te), f"lambda={lam}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Linear read-outs and counterfactual-edit feasibility (plan P3d).")
    p.add_argument("--episodes-dir", required=True)
    p.add_argument("--config-path", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--record-set", choices=("sampled", "final"), required=True,
                   help="records the read-out is fitted on (the interventions use sampled)")
    p.add_argument("--input", choices=("c", "h"), required=True, help="recorded state the read-out is fitted on")
    p.add_argument("--split-seed", type=int, required=True)
    p.add_argument("--seed", type=int, required=True, help="counterfactual shuffling")
    p.add_argument("--out-csv", required=True)
    p.add_argument("--extra-targets", default="", help=f"comma-separated opt-in targets from {EXTRA_TARGETS}")
    p.add_argument("--save-readout", default=None,
                   help="npz for the fitted weights and biases (<target>_weights, <target>_bias), used by the "
                        "counterfactual edits of collection/intervene.py")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if os.path.exists(args.out_csv):
        raise SystemExit(f"{args.out_csv} exists; choose a new file")
    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    map_size, map_center = env["map_size"], env["map_center"]
    records = load_records(args.episodes_dir, args.record_set, args.split_seed)
    splits = splits_of(records.meta["split"])
    x = records.inputs[args.input].astype(np.float64)
    targets = targets_of(records, map_size, map_center, tuple(t for t in args.extra_targets.split(",") if t))
    rng = np.random.default_rng(args.seed)
    readouts, dim_axes = {}, {}
    for name, (y, mask, kind) in targets.items():
        sub = {k: v[mask[v]] for k, v in splits.items()}
        if min(len(v) for v in sub.values()) > 0:
            readouts[name] = fit_ridge(x, y, sub)
            dim_axes[name] = mean_difference(x, y, sub)  # on the eligible records only, as the read-out is
    if args.save_readout:
        # the state statistics travel with the weights so a rollout can steer along the whitened or the
        # difference-of-means axes without re-reading the collection
        np.savez(args.save_readout, input=args.input, record_set=args.record_set, split_seed=args.split_seed,
                 state_cov=state_covariance(x, splits["train"]), state_mean=x[splits["train"]].mean(0),
                 **{f"{name}_{part}": value for name, (w, b, _) in readouts.items()
                    for part, value in (("weights", w), ("bias", b), ("dim", dim_axes[name]))})
    rows = []
    for name, (y, mask, kind) in targets.items():
        start = time.time()
        metrics, n_train, n_test, selected = evaluate(name, kind, y, mask, x, splits, readouts, rng)
        for metric, value in metrics:
            rows.append({"run": args.run_id, "ckp": args.ckp, "record_set": args.record_set, "input": args.input,
                         "target": name, "split_seed": args.split_seed, "metric": metric, "value": value,
                         "n_train": n_train, "n_test": n_test, "selected": selected,
                         "seconds": round(time.time() - start, 2), "code_version": code_version(),
                         "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})
        print(f"{name}: " + ", ".join(f"{m} {v:.3f}" for m, v in metrics if not m.startswith("crosstalk")), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
