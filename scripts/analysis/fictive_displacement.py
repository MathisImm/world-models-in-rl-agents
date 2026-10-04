"""Fictive homes: do agents head for where their home would be if the edited state were true?

    fictive_displacement.py <edit csv> [<edit csv> ...] [--steps 4,8,16,24]

Rows come from collection/intervene.py --experiment edit with --edit-target position --eligibility home_trip (fictive
displacement) or --edit-target home_offset --eligibility oasis_departure (a rotated oasis memory): "own" is the offset
to the home water at the edit, "injected" the offset to the fictive home an agent reading the edit would go to. The
"shift" is own - injected (drawn for the placebo too, but not installed). Per follow step k and arm:

  * along_shift: displacement after k steps projected on -shift / |shift| (tiles). Believing it stands at p + s, an
    agent homing by a vector walks towards home - s, i.e. along -s relative to where it would otherwise go;
  * closer_home: decrease of the Manhattan distance to the true home; closer_fictive: the same for the fictive home
    (true home - shift, rounded);
  * home_in_view: the true home within the 3x3 view at step k.

Each row is one arm against one reference, with an interval from resampling episodes (the arms share episodes).
Placebo edits have the same whitened length, so a treated effect along -shift is about the direction of the installed
position, not about disturbing the state. With --hold-steps the placebo is re-installed at every held step, and eight
random writes degrade the policy on their own: the held placebo drifts away from home about 2.5x as far as a
single-edit placebo, which inflates treated - placebo on closer_home and closer_fictive (along_shift is immune, since
random damage projects to zero on the shift drawn for each event). Files with a sham arm (--sham-hold) therefore also
report treated - sham, the false information at matched writing activity, and placebo - sham, that damage itself.
Rows are split by need and by the offset's distance bin.
"""
import argparse

import numpy as np
import pandas as pd

DRAWS = 2000
DISTANCE_BINS = (("all", 0, 10 ** 6), ("4-7", 4, 7), ("8-15", 8, 15), ("16+", 16, 10 ** 6))  # Chebyshev to home


def event_metrics(d, k):
    """Per-event metrics at follow step k; NaN where the agent did not live k steps."""
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    shift = own - d[["injected_dr", "injected_dc"]].to_numpy(float)
    norm = np.linalg.norm(shift, axis=1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError("an event carries no shift (own == injected); is this a position edit file?")
    step = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    fictive = np.rint(own - shift)
    out = pd.DataFrame({
        "episode": d.episode.to_numpy(), "arm": d.arm.to_numpy(), "need": d.need.to_numpy(),
        "home_distance": np.abs(own).max(1),
        "along_shift": (step * (-shift / norm)).sum(1),
        "closer_home": np.abs(own).sum(1) - np.abs(own - step).sum(1),
        "closer_fictive": np.abs(fictive).sum(1) - np.abs(fictive - step).sum(1),
        "home_in_view": (np.abs(own - step).max(1) <= 1).astype(float)})
    out.loc[np.isnan(step).any(1), ["along_shift", "closer_home", "closer_fictive", "home_in_view"]] = np.nan
    return out


def contrast(frame, metric, rng, arm="treated", reference="placebo", draws=DRAWS):
    """Arm mean, reference mean, their difference with an episode-bootstrap interval, and the event counts."""
    f = frame.dropna(subset=[metric])
    t, p = f[f.arm == arm], f[f.arm == reference]
    if len(t) == 0 or len(p) == 0:
        return None
    episodes = np.unique(f.episode.to_numpy())
    index = {e: i for i, e in enumerate(episodes)}
    sums = np.zeros((2, len(episodes)))
    counts = np.zeros((2, len(episodes)))
    for a, part in enumerate((t, p)):
        idx = part.episode.map(index).to_numpy()
        np.add.at(sums[a], idx, part[metric].to_numpy())
        np.add.at(counts[a], idx, 1)
    w = np.stack([np.bincount(rng.integers(0, len(episodes), len(episodes)), minlength=len(episodes))
                  for _ in range(draws)]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ sums[0]) / (w @ counts[0]) - (w @ sums[1]) / (w @ counts[1])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    tm, pm = float(t[metric].mean()), float(p[metric].mean())
    return tm, pm, tm - pm, float(lo), float(hi), len(t), len(p)


def summarise(d, steps, rng):
    rows = []
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "")
    hold = int(d.hold_steps.iloc[0]) if "hold_steps" in d.columns else None
    # With a sham arm (--sham-hold: the agent's own true value re-installed every step) the act of writing is
    # controlled for twice: treated - sham isolates the false information, placebo - sham the damage a repeated
    # random write does on its own, which inflates the distance metrics of a held placebo.
    pairs = [("treated", "placebo")] + ([("treated", "sham"), ("placebo", "sham")] if (d.arm == "sham").any() else [])
    for k in steps:
        m = event_metrics(d, k)
        for need in ["all"] + sorted(m.need.unique()):
            for name, lo, hi in DISTANCE_BINS:
                sel = m[((m.need == need) | (need == "all")) & (m.home_distance >= lo) & (m.home_distance <= hi)]
                for metric in ("along_shift", "closer_home", "closer_fictive", "home_in_view"):
                    for arm, reference in pairs:
                        got = contrast(sel, metric, rng, arm, reference)
                        if got is None:
                            continue
                        tm, pm, diff, clo, chi, nt, npl = got
                        rows.append({"run": run, "hold": hold, "step": k, "need": need, "home_distance": name,
                                     "metric": metric, "arm": arm, "reference": reference, "arm_mean": tm,
                                     "reference_mean": pm, "difference": diff, "ci_low": clo, "ci_high": chi,
                                     "n_arm": nt, "n_reference": npl})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16,24")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(0)
    frames = []
    for path in args.csvs:
        d = pd.read_csv(path)
        if set(d.experiment) != {"edit"} or len(set(d.edit_target)) != 1 or d.edit_target.iloc[0] not in (
                "position", "home_offset"):
            raise SystemExit(f"{path}: expected position or home_offset edits only, one target per file")
        frames.append(pd.DataFrame(summarise(d, steps, rng)).assign(file=path))
    out = pd.concat(frames)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 500)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
