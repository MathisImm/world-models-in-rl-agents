"""Does an installed value survive because the recurrence keeps it, or because the agent acts on it?

    self_fulfilment.py <edit csv> [<edit csv> ...] [--steps 1,2,4,8,16]

Rows come from collection/intervene.py --experiment edit --replay, once as usual and once with --freeze-actions,
which drives the episode with the actions of its natural run so the edited agent sees exactly the observations it
would have seen.

Per follow step k the deviation the edit still holds is

    kept_k = (decoded_k - nat_decoded_k) . u / d,     u, d = direction and length of (decoded_after - decoded_before)

with nat_decoded the read-out's value at the same tick of the unedited run. kept_0 = 1 by construction.

Free running and frozen actions answer different questions:

  * frozen: what the recurrence alone carries. It must follow the one-step gain measured by collection/dynamics.py,
    kept_k ~ gain^k (gain in c is 0.33-0.75, so a few per cent by step 8);
  * free: what a rollout shows. Every part above the frozen curve is the agent re-creating the value by acting on
    it - it turns towards the false position, and its own observations then confirm the shift.

The placebo arms bound the measurement: a random edit of the same length carries no value the agent could act on, so
its free and frozen curves should agree. With frozen actions the displacement columns must equal the replayed ones
(dr_k == cf_dr_k); the script checks this and refuses a file where they do not, since the freeze did not take.
"""
import argparse

import numpy as np
import pandas as pd

DRAWS = 2000


def kept(d, k):
    """Per-event share of the installed deviation still decodable at follow step k (NaN where the run ended)."""
    before = d[["decoded_before_dr", "decoded_before_dc"]].to_numpy(float)
    after = d[["decoded_after_dr", "decoded_after_dc"]].to_numpy(float)
    now = d[[f"decoded_{k}_dr", f"decoded_{k}_dc"]].to_numpy(float)
    natural = d[[f"nat_decoded_{k}_dr", f"nat_decoded_{k}_dc"]].to_numpy(float)
    installed = after - before
    length = np.linalg.norm(installed, axis=1)
    if not (length > 0).any():
        raise SystemExit("no event installed anything; is this an edit file?")
    unit = installed / np.where(length[:, None] > 0, length[:, None], 1.0)
    out = ((now - natural) * unit).sum(1) / np.where(length > 0, length, np.nan)
    out[np.isnan(now).any(1) | np.isnan(natural).any(1)] = np.nan
    return out


def check_freeze(d, path):
    """With frozen actions the agent must walk the natural run's path exactly."""
    for k in (1, 4):
        got, natural = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float), d[[f"cf_dr_{k}", f"cf_dc_{k}"]].to_numpy(float)
        both = ~np.isnan(got).any(1) & ~np.isnan(natural).any(1)
        if both.sum() and not np.allclose(got[both], natural[both]):
            share = float((np.abs(got[both] - natural[both]).max(1) > 0).mean())
            raise SystemExit(f"{path}: frozen_actions is set but {share:.1%} of the events left the natural path "
                             f"at step {k}; the replay did not drive the episode")


def interval(values, episodes, rng, draws=DRAWS):
    keep = ~np.isnan(values)
    values, episodes = values[keep], episodes[keep]
    if len(values) == 0:
        return None
    unique, index = np.unique(episodes, return_inverse=True)
    sums, counts = np.zeros(len(unique)), np.zeros(len(unique))
    np.add.at(sums, index, values)
    np.add.at(counts, index, 1)
    w = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                  for _ in range(draws)]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ sums) / (w @ counts)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(lo), float(hi), int(len(values))


def summarise(d, steps, rng, path):
    if set(d.experiment) != {"edit"}:
        raise SystemExit(f"{path}: expected edit rows only")
    if "nat_decoded_1_dr" not in d.columns:
        raise SystemExit(f"{path}: no natural read-out trace; run the collection with --replay")
    frozen = bool(d.frozen_actions.iloc[0]) if "frozen_actions" in d.columns else False
    if frozen:
        check_freeze(d, path)
    rows = []
    for arm, part in d.groupby("arm"):
        for k in steps:
            got = interval(kept(part, k), part.episode.to_numpy(), rng)
            if got is None:
                continue
            value, lo, hi, n = got
            rows.append({"run": d.run.iloc[0].replace("pilot_", "").replace("_s1", ""),
                         "actions": "frozen" if frozen else "free", "arm": arm, "step": k,
                         "kept": value, "ci_low": lo, "ci_high": hi, "events": n})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="1,2,4,8,16")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(0)
    out = pd.concat([pd.DataFrame(summarise(pd.read_csv(p), steps, rng, p)).assign(file=p) for p in args.csvs])
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
