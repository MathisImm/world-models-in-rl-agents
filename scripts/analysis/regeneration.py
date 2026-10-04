"""Does the recurrence rebuild an erased memory? (collection/intervene.py --experiment erase --edit-state both
--hold-steps 0)

    regeneration.py <csv> [<csv> ...]

The remembered-water read-out is LEACE-erased from h and c once (treated), or a random subspace of the same rank is
erased from each (placebo), and nothing is re-applied. At every following step the offset is decoded linearly from
c and from h and compared with the true offset to the nearest remembered water at that step. Per arm and step:

  * ``r2``          - 1 - SSE / SST of the decoded against the true offset (SST around the arm's mean true offset);
  * ``cosine``      - mean cosine between decoded and true offset;

with 95 % intervals from resampling episodes. Step 0 is the state right after erasure, and ``before`` the state just
before it. If the treated curve climbs back to the placebo curve within a step or two, while no water is in view, the
recurrence regenerates the linear component from what the linear erasure left - the leak that makes a held erasure
uninterpretable for multi-step behaviour. If it stays down, linear erasure of both tensors is enough.
"""
import sys

import numpy as np
import pandas as pd

DRAWS = 600


def _pairs(d, prefix, k):
    if k == "before":
        return d[[f"{prefix}_before_dr", f"{prefix}_before_dc"]].to_numpy(float)
    if k == 0:
        return d[[f"{prefix}_after_dr", f"{prefix}_after_dc"]].to_numpy(float)
    return d[[f"{prefix}_{k}_dr", f"{prefix}_{k}_dc"]].to_numpy(float)


def _true(d, k):
    if k in ("before", 0):
        return d[["own_dr", "own_dc"]].to_numpy(float)
    return d[[f"true_{k}_dr", f"true_{k}_dc"]].to_numpy(float)


def scores(pred, true, w):
    sw = w.sum()
    mean = (w[:, None] * true).sum(0) / sw
    sst = (w * ((true - mean) ** 2).sum(1)).sum()
    sse = (w * ((pred - true) ** 2).sum(1)).sum()
    norm = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1)
    cos = np.divide((pred * true).sum(1), norm, out=np.zeros(len(pred)), where=norm > 0)
    return 1 - sse / sst if sst > 0 else np.nan, (w * cos).sum() / sw


def summarise(d, rng):
    steps = ["before", 0] + [k for k in range(1, 100) if f"true_{k}_dr" in d.columns]
    rows = []
    for arm in ("treated", "placebo"):
        a = d[d.arm == arm]
        for tensor, prefix in (("c", "decoded"), ("h", "decoded_h")):
            for k in steps:
                pred, true = _pairs(a, prefix, k), _true(a, k)
                ok = ~(np.isnan(pred).any(1) | np.isnan(true).any(1))
                if ok.sum() < 30:
                    continue
                pred, true, ep = pred[ok], true[ok], a.episode.to_numpy()[ok]
                unique, idx = np.unique(ep, return_inverse=True)
                point = scores(pred, true, np.ones(len(pred)))
                boots = np.array([scores(pred, true, np.bincount(rng.integers(0, len(unique), len(unique)),
                                                                 minlength=len(unique))[idx].astype(float))
                                  for _ in range(DRAWS)])
                lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
                rows.append({"run": d.run.iloc[0].replace("pilot_", "").replace("_s1", ""), "arm": arm, "tensor": tensor,
                             "step": k, "n": int(ok.sum()), "r2": point[0], "r2_ci": f"[{lo[0]:.3f}, {hi[0]:.3f}]",
                             "cosine": point[1], "cos_ci": f"[{lo[1]:.3f}, {hi[1]:.3f}]"})
    return rows


def main(paths):
    rng = np.random.default_rng(0)
    out = pd.DataFrame([r for p in paths for r in summarise(pd.read_csv(p), rng)])
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
