"""Whose path does a recipient take after a swap or interchange: its own natural one, or the donor's?

    replay_similarity.py <csv> [<csv> ...] [--steps 2,4,8] [--first-only]

Rows come from collection/intervene.py --replay: "cf_" columns are the recipient's displacement in the natural run of
the same episode (no intervention), "donor_cf_" the donor's, both from the event tick. Per group (need, donor need and
interchange mode where logged, arm) and follow step k, on rows whose natural run agreed with the real one up to the
event (replay_prefix_ok and donor_replay_prefix_ok):

  * dist_own_cf / dist_donor_cf: Euclidean distance between the recipient's displacement and the recipient's own / the
    donor's natural displacement;
  * closer_to_donor: share of rows with dist_donor_cf < dist_own_cf (ties count half);
  * cos_donor_cf / cos_own_cf: cosine between the recipient's displacement and the two natural displacements;
  * cos_donor_cell_updated / cos_donor_direction_fixed: direction of the step taken at k against the direction to the
    donor's remembered water as seen from the recipient's current position (the donor's offset minus the recipient's
    displacement so far) and against the donor's offset as a fixed direction - the location-versus-travel-direction
    test.

Placebo pairs (same remembered direction) show how similar two agents' natural paths are anyway. --first-only keeps
events with no earlier intervention in their episode. Means with episode-bootstrap intervals.
"""
import argparse

import numpy as np
import pandas as pd

DRAWS = 1000


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.full_like(v, np.nan), where=n > 0)


def per_event(d, k):
    disp = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    own = d[[f"cf_dr_{k}", f"cf_dc_{k}"]].to_numpy(float)
    donor = d[[f"donor_cf_dr_{k}", f"donor_cf_dc_{k}"]].to_numpy(float)
    prev = d[[f"dr_{k - 1}", f"dc_{k - 1}"]].to_numpy(float) if k > 1 else np.zeros_like(disp)
    injected = d[["injected_dr", "injected_dc"]].to_numpy(float)
    d_own, d_donor = np.linalg.norm(disp - own, axis=1), np.linalg.norm(disp - donor, axis=1)
    step = unit(disp - prev)
    out = pd.DataFrame({
        "episode": d.episode.to_numpy(),
        "dist_own_cf": d_own, "dist_donor_cf": d_donor,
        "closer_to_donor": np.where(np.isnan(d_own) | np.isnan(d_donor), np.nan,
                                    (d_donor < d_own) + 0.5 * (d_donor == d_own)),
        "cos_donor_cf": (unit(disp) * unit(donor)).sum(1), "cos_own_cf": (unit(disp) * unit(own)).sum(1),
        "cos_donor_cell_updated": (step * unit(injected - prev)).sum(1),
        "cos_donor_direction_fixed": (step * unit(injected)).sum(1)})
    return out


def interval(frame, metric, rng, draws=DRAWS):
    f = frame.dropna(subset=[metric])
    if f.empty:
        return np.nan, np.nan, np.nan, 0
    unique, index = np.unique(f.episode.to_numpy(), return_inverse=True)
    sums = np.bincount(index, weights=f[metric].to_numpy(), minlength=len(unique))
    counts = np.bincount(index, minlength=len(unique)).astype(float)
    w = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                  for _ in range(draws)]).astype(float)
    boot = (w @ sums) / (w @ counts)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(f[metric].mean()), float(lo), float(hi), len(f)


def summarise(d, steps, rng, first_only=False):
    need_cols = [c for c in ("replay_prefix_ok", "donor_replay_prefix_ok", "cf_dr_1", "donor_cf_dr_1") if c not in d.columns]
    if need_cols:
        raise ValueError(f"missing replay columns {need_cols}; was the rollout run with --replay?")
    d = d[(d.replay_prefix_ok == 1) & (d.donor_replay_prefix_ok == 1)]
    if first_only:
        d = d[d.prior_events == 0]
    keys = ["need"] + [k for k in ("donor_need", "mode") if k in d.columns and d[k].notna().any()] + ["arm"]
    rows = []
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "") if len(d) else ""
    for values, part in d.groupby(keys, sort=True):
        label = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        for k in steps:
            ev = per_event(part, k)
            for metric in ("dist_own_cf", "dist_donor_cf", "closer_to_donor", "cos_own_cf", "cos_donor_cf",
                           "cos_donor_cell_updated", "cos_donor_direction_fixed"):
                mean, lo, hi, n = interval(ev, metric, rng)
                rows.append({"run": run, **label, "step": k, "metric": metric, "value": mean, "ci_low": lo,
                             "ci_high": hi, "n": n})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="2,4,8")
    ap.add_argument("--first-only", action="store_true")
    args = ap.parse_args(argv)
    steps = [int(k) for k in args.steps.split(",") if k]
    rng = np.random.default_rng(0)
    out = pd.concat([pd.DataFrame(summarise(pd.read_csv(p), steps, rng, args.first_only)).assign(file=p)
                     for p in args.csvs])
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 1000)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
