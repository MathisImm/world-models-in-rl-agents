"""Summarise the whole-state water transplant (collection/intervene.py --experiment transplant).

    summarise_transplant.py <csv> [<csv> ...]

A recipient that does not see water receives a donor's whole state: intact (treated), with the water memory
LEACE-erased from h and c (placebo), or with a random subspace of equal rank erased (erased_random). The donor's
remembered offset, relocated to the recipient, points at an *implanted target* where there is almost certainly no
water. A path integrator acting on that memory predicts a specific signature, which is what is scored here:

  * ``cos_injected_<k>`` - heading along the implanted offset after k steps;
  * ``approach_<k>``     - how much closer the agent is to the implanted target after k steps than at the start;
  * ``arrived``          - whether it comes within one cell (Chebyshev) of the target within the follow window;
  * ``dwell_after``      - the share of steps after its first arrival spent within two cells of the target, the
                           "found nothing, keeps searching here" part of the prediction;
  * ``drank``            - whether it drank at all.

Every arm is contrasted with the placebo (treated - placebo is the memory beyond everything else a state carries;
erased_random - placebo checks that erasure as such is not what matters), bootstrapped over episodes, per need
class and per recipient naivety (never seen water: Mathis's original condition).
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

HORIZONS = (2, 4, 8, 16)
_spec = importlib.util.spec_from_file_location("summarise_interventions",
                                               pathlib.Path(__file__).with_name("summarise_interventions.py"))
_si = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_si)
contrast = _si.contrast


def trajectories(d):
    """(n, K, 2) displacement from the start at steps 1..K (NaN after death) and K."""
    k = 1
    while f"dr_{k}" in d.columns:
        k += 1
    steps = k - 1
    traj = np.stack([d[[f"dr_{i}", f"dc_{i}"]].to_numpy(float) for i in range(1, steps + 1)], axis=1)
    return traj, steps


def event_metrics(d):
    """Per-event signature metrics; rows align with d."""
    traj, steps = trajectories(d)
    target = d[["injected_dr", "injected_dc"]].to_numpy(float)
    cheb = np.abs(traj - target[:, None, :]).max(2)                        # Chebyshev distance to the target
    start = np.abs(target).max(1)
    out = pd.DataFrame(index=d.index)
    unit = lambda v: v / np.where(np.linalg.norm(v, axis=-1, keepdims=True) > 0,
                                  np.linalg.norm(v, axis=-1, keepdims=True), np.nan)
    for k in HORIZONS:
        if k > steps:
            continue
        pos = traj[:, k - 1]
        out[f"cos_injected_{k}"] = np.nan_to_num((unit(pos) * unit(target)).sum(1), nan=0.0)
        out.loc[np.isnan(pos).any(1), f"cos_injected_{k}"] = np.nan
        out[f"approach_{k}"] = start - cheb[:, k - 1]
    reached = np.nan_to_num(cheb, nan=np.inf) <= 1
    out["arrived"] = reached.any(1).astype(float)
    dwell = np.full(len(d), np.nan)
    for i in np.flatnonzero(reached.any(1)):
        first = int(np.argmax(reached[i]))
        after = cheb[i, first + 1:]
        after = after[~np.isnan(after)]
        if len(after):
            dwell[i] = float((after <= 2).mean())
    out["dwell_after"] = dwell
    out["drank"] = d["drank"].to_numpy(float)
    return out


def summarise(d, rng):
    m = event_metrics(d)
    rows = []
    naive_levels = [("all", np.ones(len(d), bool))]
    if "recipient_naive" in d.columns:
        naive = pd.to_numeric(d["recipient_naive"], errors="coerce")
        naive_levels += [("naive", (naive == 1).to_numpy()), ("not_naive", (naive == 0).to_numpy())]
    for need in sorted(d.need.unique()):
        for label, mask in naive_levels:
            sel = (d.need == need).to_numpy() & mask
            for metric in m.columns:
                values = m[metric].to_numpy(float)
                keep = sel & ~np.isnan(values)
                frame = d[keep]
                if len(frame) < 20:
                    continue
                for arm in [a for a in frame.arm.unique() if a != "placebo"]:
                    point, lo, hi, means = contrast(frame, values[keep], rng, arm)
                    rows.append({"run": d.run.iloc[0], "need": need, "recipients": label, "metric": metric,
                                 "arm": arm, "arm_mean": means[0], "placebo_mean": means[1],
                                 "arm-placebo": point, "ci_low": lo, "ci_high": hi,
                                 "n_arm": int((frame.arm == arm).sum()), "n_placebo": int((frame.arm == "placebo").sum())})
    return pd.DataFrame(rows)


def main(paths):
    rng = np.random.default_rng(0)
    out = pd.concat([summarise(pd.read_csv(p), rng) for p in paths], ignore_index=True)
    pd.set_option("display.width", 240)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
