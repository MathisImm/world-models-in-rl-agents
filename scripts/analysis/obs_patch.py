"""Observation patch: does perceived thirst, rather than time since drinking, set how agents move relative to water?

    obs_patch.py <obs_patch csv> [<obs_patch csv> ...] [--steps 2,4,8]

Rows come from collection/intervene.py --experiment obs_patch. The agent's own observed water value was overwritten
("treated"), rewritten with its true value ("noop") or its food value was overwritten instead ("food"), for
--patch-steps steps. Per need class (true need at the event), follow step k and arm:

  * toward_water: cosine between the displacement after k steps and the direction to the agent's own remembered water
    (0 for an agent that did not move);
  * drank: whether it drank within the follow window;
  * drank_k, ate_k: whether it drank (ate) within the first k follow steps, from the per-step gains (water_gain_j,
    food_gain_j; files from intervene.py 18c7091 on), so consumption can be read within the patched steps; a step the
    agent did not live to counts as no consumption, as for drank. Asked of a file without the gains, it raises.

treated - noop is the effect of the perceived water level; food - noop is the specificity control. Intervals come from
resampling episodes. If need is read from the observation, sated agents shown a low level approach remembered water
more (treated - noop > 0) and thirsty agents shown a high level less (< 0); if the need effects are route phase,
treated - noop is about 0.
"""
import argparse
import os

import numpy as np
import pandas as pd

DRAWS = 2000


def toward(d, k, target="own"):
    """Cosine of the displacement after k steps with the direction to the remembered water ("own") or foliage."""
    own = d[[f"{target}_dr", f"{target}_dc"]].to_numpy(float)
    step = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    length = np.linalg.norm(own, axis=1, keepdims=True)
    unit = np.divide(own, length, out=np.full_like(own, np.nan), where=length > 0)
    norm = np.linalg.norm(step, axis=1)
    out = np.where(norm > 0, (step * unit).sum(1) / np.where(norm > 0, norm, 1), 0.0)
    out[np.isnan(step).any(1) | np.isnan(own).any(1) | (np.linalg.norm(own, axis=1) == 0)] = np.nan
    return out


def contrast(values, arms, episodes, arm, reference, rng, draws=DRAWS):
    keep = ~np.isnan(values)
    values, arms, episodes = values[keep], arms[keep], episodes[keep]
    unique, index = np.unique(episodes, return_inverse=True)
    sums = np.zeros((2, len(unique)))
    counts = np.zeros((2, len(unique)))
    for a, name in enumerate((arm, reference)):
        m = arms == name
        np.add.at(sums[a], index[m], values[m])
        np.add.at(counts[a], index[m], 1)
    if counts[0].sum() == 0 or counts[1].sum() == 0:
        return None
    w = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                  for _ in range(draws)]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ sums[0]) / (w @ counts[0]) - (w @ sums[1]) / (w @ counts[1])
    point = sums[0].sum() / counts[0].sum() - sums[1].sum() / counts[1].sum()
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi), int(counts[0].sum()), int(counts[1].sum())


def consumed(d, kind, k):
    """1 where the agent gained water (food) on any of the first k follow steps, from the per-step gain columns."""
    cols = [f"{kind}_gain_{j}" for j in range(1, k + 1)]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise ValueError(f"no per-step consumption columns {missing[:2]}...: file written before intervene.py 18c7091")
    return (d[cols].fillna(0.0).to_numpy(float).sum(axis=1) > 0).astype(float)


def summarise(d, steps, rng, within=False):
    """within: also drank_k / ate_k from the per-step gains (raises on files without them)."""
    if set(d.experiment) != {"obs_patch"}:
        raise ValueError("expected obs_patch rows only")
    rows = []
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "")
    for need, part in d.groupby("need"):
        arms, episodes = part.arm.to_numpy(), part.episode.to_numpy()
        metrics = {f"toward_water_{k}": toward(part, k) for k in steps}
        metrics["drank"] = part.drank.to_numpy(float)
        # the food arm is a hunger (or food-satiety) patch: score it on its own need too (2026-10-06); files written
        # before intervene.py logged foliage and eating carry only the water measures
        if {"foliage_dr", "foliage_dc", "ate"} <= set(part.columns):
            metrics.update({f"toward_foliage_{k}": toward(part, k, "foliage") for k in steps})
            metrics["ate"] = part.ate.to_numpy(float)
        if within:
            for k in steps:
                metrics[f"drank_{k}"], metrics[f"ate_{k}"] = (consumed(part, kind, k) for kind in ("water", "food"))
        for metric, values in metrics.items():
            for arm_name in ("treated", "food", "noop"):
                m = (arms == arm_name) & ~np.isnan(values)
                rows.append({"run": run, "need": need, "metric": metric, "contrast": f"{arm_name} mean",
                             "value": float(values[m].mean()) if m.any() else np.nan, "ci_low": np.nan,
                             "ci_high": np.nan, "n": int(m.sum()), "n_reference": np.nan})
            for arm_name in ("treated", "food"):
                got = contrast(values, arms, episodes, arm_name, "noop", rng)
                if got is not None:
                    rows.append({"run": run, "need": need, "metric": metric, "contrast": f"{arm_name} - noop",
                                 "value": got[0], "ci_low": got[1], "ci_high": got[2], "n": got[3],
                                 "n_reference": got[4]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="2,4,8")
    ap.add_argument("--within", action="store_true",
                    help="also drinking and eating within the first k follow steps (drank_k, ate_k), from the per-step "
                         "gains; --compact then shows these at the last step instead of the whole window")
    ap.add_argument("--compact", action="store_true",
                    help="one line per file and need: drinking without the patch, treated - noop and food - noop for "
                         "drinking and for heading toward water at the last step (seeds side by side)")
    args = ap.parse_args(argv)
    steps = [int(k) for k in args.steps.split(",") if k]
    rng = np.random.default_rng(0)
    out = pd.concat([pd.DataFrame(summarise(pd.read_csv(p), steps, rng, args.within)).assign(file=p)
                     for p in args.csvs])
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    if args.compact:
        k = steps[-1]
        out["label"] = out.file.map(lambda f: os.path.basename(f).replace(".csv", ""))
        cell = lambda r: (f"{r.value:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if r.ci_low == r.ci_low
                          else f"{r.value:.3f}")
        out["cell"] = out.apply(cell, axis=1)
        consumption = [f"drank_{k}", f"ate_{k}"] if args.within else ["drank", "ate"]
        keep = out[(out.metric.isin(consumption + [f"toward_water_{k}", f"toward_foliage_{k}"]))
                   & out.contrast.isin(["noop mean", "treated - noop", "food - noop"])]
        print(keep.pivot_table(index=["label", "need"], columns=["metric", "contrast"], values="cell",
                               aggfunc="first").to_string())
        return
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
