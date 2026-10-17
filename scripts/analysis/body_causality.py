"""Does the *represented* body state drive behaviour, or only the observed one?

    body_causality.py <body csv> [<body csv> ...] [--steps 4,8,16]

Rows come from collection/intervene.py --experiment body: the decoded water level is moved by a fixed whitened dose
(0, 1, 2, 4 sigma) in one direction, held for the follow window, with a "blind" arm that writes the largest dose
into a rank-matched subspace of the read-out's complement and so moves the level by exactly zero.

Why this experiment exists. Every causal result we have about need intervenes on the *observation* - patch the
water value the agent is shown and it drinks differently. That shows the body's signal is read and used. It does
not show that the body's representation is used, which is the claim the protoself framing actually needs, and it is
the one the previous paper's future-work paragraph promised. The first internal attempt is void: it demanded an
absolute decoded level and paid 18 to 358 sigma for it, so behaviour ranked by dose rather than by need - at 57.9
sigma drinking fell 23 points while *eating* fell 42, which no thirst manipulation should do.

Here the dose is chosen and the level change is measured, so every write stays inside the training distribution.
Reported per need class and follow step:

  * drinking, eating and heading toward the agent's own remembered water, per arm (with --within also drinking and
    eating within the first k follow steps, from the per-step gains);
  * the slope of each on the *delivered* level change, holding the written dose fixed. Across the dose arms the two
    rise together, so neither alone separates "the represented level drives behaviour" from "writing hurts"; the
    blind arm writes the largest dose and delivers nothing, which is what identifies them.

The benchmark is the observation patch on the same variable: drinking 65 -> 83 % when satiety is replaced by thirst,
87 -> 58 % the other way, with the food control 4-10x smaller. An internal effect of the same sign that is some
fraction of that is the result; one that moves eating as much as drinking is damage, whatever its dose.
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "necessity", pathlib.Path(__file__).resolve().parent / "necessity.py")
_nec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_nec)
partial_slopes = _nec.partial_slopes


def delivered(d):
    """The change in decoded body level the write actually bought, in level units (negative = thirstier)."""
    return d.decoded_after_dr.to_numpy(float) - d.decoded_before_dr.to_numpy(float)


def written(d):
    """The whitened length of the write, which is what a damage explanation scales with."""
    return d.edit_whitened.to_numpy(float)


def toward_own(d, k):
    """Cosine between the displacement after k steps and the direction to the agent's own remembered water."""
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    step = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    length = np.linalg.norm(own, axis=1, keepdims=True)
    unit = np.divide(own, length, out=np.zeros_like(own), where=length > 0)
    norm = np.linalg.norm(step, axis=1)
    out = np.where(norm > 0, (step * unit).sum(1) / np.where(norm > 0, norm, 1), 0.0)
    out[np.isnan(step).any(1) | (length[:, 0] == 0)] = np.nan
    return out


def consumed(d, kind, k):
    """1 where the agent gained water (food) on any of the first k follow steps, from the per-step gain columns (the
    rule of obs_patch.consumed; files from intervene.py 18c7091 on)."""
    cols = [f"{kind}_gain_{j}" for j in range(1, k + 1)]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise SystemExit(f"no per-step consumption columns {missing[:2]}...: file written before intervene.py 18c7091")
    return (d[cols].fillna(0.0).to_numpy(float).sum(axis=1) > 0).astype(float)


def summarise(d, steps, rng, path, within=False):
    """within: also drank_k / ate_k (drinking and eating within the first k follow steps), per arm and as the largest
    dose and the blind arm against sigma 0 (raises on files without the per-step gains)."""
    if set(d.experiment) != {"body"}:
        raise SystemExit(f"{path}: expected body rows only")
    for column in ("decoded_before_dr", "decoded_after_dr", "edit_whitened", "drank", "ate"):
        if column not in d.columns:
            raise SystemExit(f"{path}: no '{column}' column")
    if not (d.arm == "blind").any():
        raise SystemExit(f"{path}: no blind arm, so the delivered level and the written dose cannot be separated")
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "")
    rows = []
    for need, part in d.groupby("need"):
        episodes = part.episode.to_numpy()
        base = {"run": run, "need": need}
        for arm, sub in part.groupby("arm"):
            rows.append({**base, "step": "", "metric": "delivered level", "arm": arm,
                         "value": float(np.nanmean(delivered(sub))), "ci_low": np.nan, "ci_high": np.nan,
                         "events": len(sub), "dose": float(np.nanmean(written(sub)))})
        for name, values in (("drank", part.drank.to_numpy(float)), ("ate", part.ate.to_numpy(float))):
            for arm, sub in part.groupby("arm"):
                v = values[(part.arm == arm).to_numpy()]
                rows.append({**base, "step": "window", "metric": name, "arm": arm, "value": float(np.nanmean(v)),
                             "ci_low": np.nan, "ci_high": np.nan, "events": len(v), "dose": np.nan})
            fit = partial_slopes(values, [delivered(part), written(part)], episodes, rng)
            if fit is not None:
                for label, (point, lo, hi, n) in zip(("slope on delivered", "slope on written"), fit):
                    rows.append({**base, "step": "window", "metric": name, "arm": label, "value": point,
                                 "ci_low": lo, "ci_high": hi, "events": n, "dose": np.nan})
            rows += contrasts(values, part, episodes, rng, {**base, "step": "window", "metric": name})
        for k in steps:
            values = toward_own(part, k)
            for arm, sub in part.groupby("arm"):
                v = values[(part.arm == arm).to_numpy()]
                v = v[~np.isnan(v)]
                if len(v):
                    rows.append({**base, "step": k, "metric": "toward_own", "arm": arm, "value": float(v.mean()),
                                 "ci_low": np.nan, "ci_high": np.nan, "events": len(v), "dose": np.nan})
            fit = partial_slopes(values, [delivered(part), written(part)], episodes, rng)
            if fit is not None:
                for label, (point, lo, hi, n) in zip(("slope on delivered", "slope on written"), fit):
                    rows.append({**base, "step": k, "metric": "toward_own", "arm": label, "value": point,
                                 "ci_low": lo, "ci_high": hi, "events": n, "dose": np.nan})
            rows += contrasts(values, part, episodes, rng, {**base, "step": k, "metric": "toward_own"})
        if within:
            for k in steps:
                for kind, name in (("water", "drank"), ("food", "ate")):
                    values = consumed(part, kind, k)
                    for arm, sub in part.groupby("arm"):
                        v = values[(part.arm == arm).to_numpy()]
                        rows.append({**base, "step": k, "metric": f"{name}_within", "arm": arm,
                                     "value": float(v.mean()), "ci_low": np.nan, "ci_high": np.nan, "events": len(v),
                                     "dose": np.nan})
                    rows += contrasts(values, part, episodes, rng, {**base, "step": k, "metric": f"{name}_within"})
    return rows


def contrasts(values, part, episodes, rng, base):
    """The largest dose and the blind arm (same write, read-out untouched) against sigma = 0, with episode intervals
    (2026-10-07): the effect of moving the decoded level, and of writing that much without moving it."""
    arms = part.arm.to_numpy()
    top = max((a for a in set(arms) if a.startswith("sigma_")), key=lambda a: float(a[6:].replace("p", ".")))
    rows = []
    for arm in (top, "blind"):
        fit = _nec.contrast(values, arms, episodes, arm, "sigma_0", rng)
        if fit is not None:
            point, lo, hi, n = fit
            rows.append({**base, "arm": f"{arm} - sigma_0", "value": point, "ci_low": lo, "ci_high": hi,
                         "events": n, "dose": np.nan})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--shadow-drift", choices=_nec.SHADOW_DRIFT, default=None,
                    help="held ladders: keep or drop sigma-0 events that drifted from their shadow (required if any)")
    ap.add_argument("--within", action="store_true",
                    help="also drinking and eating within the first k follow steps (metric drank_within, ate_within)")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(0)
    frames = []
    for p in args.csvs:
        d = _nec.shadow_drift(pd.read_csv(p), args.shadow_drift, p)
        frames.append(pd.DataFrame(summarise(d, steps, rng, p, args.within)).assign(file=p))
    out = pd.concat(frames)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 600)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
