"""Does a patched body state change where the agent goes, or only whether it drinks?

    body_behaviour.py <obs_patch csv> [...] [--steps 4,8,16] [--boot 2000]

Pre-registered in Paper/methods_notes/ledger/design-body-behaviour.html before these columns were looked at.

The body state drives every gate of the recurrence at six to eight standard deviations and moves the move logits
by a spread of 1.87, and patching it moves drinking by about 18 points. None of that says whether it changes the
agent's *route*. This reads the displacement over the follow window along three directions:

  * the agent's own remembered nearest water - the destination a thirsty agent should acquire;
  * the remembered nearest foliage - the other diagonal, since the food arm patches a different need;
  * the heading at the event - the momentum control, because the remembered cell is collinear with the recent
    path at 0.89 to 0.98 and a pure speed change would load here.

The contrast is always against the `noop` arm, which overwrites the same observation slot with the agent's own
true value, so the act of patching is held constant and only the information differs.

Every event in these runs has its remembered cell at distance >= 2, outside the 3x3 view, so no effect here can
be reactive approach to something visible. The memory inference comes from that fact about the design; it is not
a measurement of the state, and it should be written that way.

Intervals are bootstrapped over episodes, paired across arms.
"""
import argparse

import numpy as np
import pandas as pd

RECENCY = ((1, 8), (9, 32), (33, 10**6))
DISTANCE = ((2, 4), (5, 8), (9, 10**6))
MIN_EVENTS = 60


def unit(d, prefix):
    """Unit vectors of a logged direction; rows with no direction become NaN."""
    v = d[[f"{prefix}_dr", f"{prefix}_dc"]].to_numpy(float)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    out = np.divide(v, n, out=np.full_like(v, np.nan), where=n > 0)
    return out


def displacement(d, k):
    return d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)


def path_length(d, k):
    """Distance actually walked over the window, from the cumulative displacements."""
    prev = np.zeros((len(d), 2))
    total = np.zeros(len(d))
    for i in range(1, k + 1):
        cur = displacement(d, i)
        total += np.linalg.norm(cur - prev, axis=1)
        prev = cur
    return total


def paired_bootstrap(values, arm, episodes, a, b, rng, draws):
    """Mean(a) - mean(b) with a 95 % interval, resampling episodes and using the same draw for both arms."""
    keep = np.isfinite(values) & np.isin(arm, (a, b))
    if keep.sum() < MIN_EVENTS:
        return None
    v, ar, ep = values[keep], arm[keep], episodes[keep]
    uniq, index = np.unique(ep, return_inverse=True)
    by = [np.where(index == i)[0] for i in range(len(uniq))]
    point = v[ar == a].mean() - v[ar == b].mean()
    out = np.empty(draws)
    for t in range(draws):
        pick = np.concatenate([by[i] for i in rng.integers(0, len(uniq), len(uniq))])
        va, vb = v[pick][ar[pick] == a], v[pick][ar[pick] == b]
        out[t] = va.mean() - vb.mean() if len(va) and len(vb) else np.nan
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return point, lo, hi, int((ar == a).sum())


def strata(d):
    yield "all", np.ones(len(d), bool)
    if "water_recency" in d:
        r = d.water_recency.to_numpy(float)
        for lo, hi in RECENCY:
            yield f"recency {lo}-{hi if hi < 10**6 else '+'}", (r >= lo) & (r <= hi)
    dist = d.distance.to_numpy(float)
    for lo, hi in DISTANCE:
        yield f"distance {lo}-{hi if hi < 10**6 else '+'}", (dist >= lo) & (dist <= hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(args.seed)

    for path in args.csvs:
        d = pd.read_csv(path)
        if set(d.experiment) != {"obs_patch"}:
            raise SystemExit(f"{path}: expected obs_patch rows only, got {sorted(set(d.experiment))}")
        for arm in ("treated", "noop", "food"):
            if arm not in set(d.arm):
                raise SystemExit(f"{path}: no '{arm}' arm; the crossed design needs all three")
        tag = path.split("/")[-1].replace("pilot_", "").replace(".csv", "")
        arm, ep = d.arm.to_numpy(), d.episode.to_numpy()
        dirs = {"own water": unit(d, "own"), "foliage": unit(d, "foliage"), "heading": unit(d, "heading")}

        print(f"\n{'='*104}\n{tag}   n={len(d)}   needs={sorted(set(d.need))}   "
              f"episodes={d.episode.nunique()}")
        print(f"drinking: treated {d[d.arm=='treated'].drank.mean():.3f}  noop {d[d.arm=='noop'].drank.mean():.3f}  "
              f"food {d[d.arm=='food'].drank.mean():.3f}")

        for contrast, a in (("water patched", "treated"), ("food patched", "food")):
            print(f"\n  --- {contrast} minus noop: tiles moved along each direction")
            print(f"  {'stratum':<18}{'k':>3}  " + "".join(f"{n:>26}" for n in dirs))
            for name, keep in strata(d):
                if keep.sum() < MIN_EVENTS * 2:
                    continue
                for k in steps:
                    step = displacement(d, k)
                    cells = []
                    for u in dirs.values():
                        proj = np.where(keep, (step * u).sum(1), np.nan)
                        r = paired_bootstrap(proj, arm, ep, a, "noop", rng, args.boot)
                        cells.append("        too few" if r is None else
                                     f"{r[0]:>9.3f} [{r[1]:.3f},{r[2]:.3f}]")
                    print(f"  {name:<18}{k:>3}  " + "".join(f"{c:>26}" for c in cells))

        print(f"\n  --- vigour: does it move more, or just elsewhere?")
        k = max(steps)
        for label, values in (("path length", path_length(d, k)),
                              ("straightness", np.linalg.norm(displacement(d, k), axis=1)
                               / np.maximum(path_length(d, k), 1e-9))):
            cells = []
            for a in ("treated", "food"):
                r = paired_bootstrap(values, arm, ep, a, "noop", rng, args.boot)
                cells.append("too few" if r is None else f"{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]")
            print(f"  {label:<14} k={k}   water {cells[0]:<28} food {cells[1]}")


if __name__ == "__main__":
    main()
