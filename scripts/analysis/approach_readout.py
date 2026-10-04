"""Does the remembered-water read-out still work when the water is *ahead* of the agent?

    approach_readout.py --episodes-dir <pool> --config-path <yaml> [--target nearest_water] [--input c]

The question this settles. The remembered cell is collinear with the recent path at a median of 0.98, because "the
nearest water seen earlier in the life" is overwhelmingly a place the agent has already visited and left. 73 to 81 %
of states are departures. So a read-out fitted on all states could be recovering "where the water is" or "where I
came from", and nothing in its pooled accuracy distinguishes them.

Splitting the *evaluation* by whether the agent is closing on the cell does distinguish them:

  * if the state holds where the water is, accuracy should be similar on approach and on departure;
  * if it holds where the agent came from, accuracy should collapse on approach - the read-out would be predicting
    "behind" when the answer is "in front".

The observation baseline is fitted and evaluated the same way, because approach states could simply be harder for
everyone: a drop in the state that the baseline shares is about the states, not about the code. What matters is the
advantage of the state over the baseline, within each stratum.
"""
import argparse

import numpy as np

from rlmt_repro.probing.episode_data import load_records
from rlmt_repro.probing.episode_probes import splits_of
from rlmt_repro.probing.linear_readout import fit_ridge
from rlmt_repro.probing.memory_probes import drink_site_targets, nearest_targets

PAST = 8  # the window over which "closing on the cell" is judged, as in the intervention eligibility


def approach_mask(records, offsets, margin=0.5):
    """True where the agent is closer to the cell than it was `PAST` steps ago; False where further; NaN-free."""
    closer = np.zeros(len(offsets), dtype=bool)
    known = np.zeros(len(offsets), dtype=bool)
    rows, cols = np.asarray(records.meta["row"]), np.asarray(records.meta["col"])
    for i, (e, a, age) in enumerate(zip(records.meta["episode"], records.meta["agent"], records.meta["age"])):
        track = records.trajectories[(int(e), int(a))]
        if age < PAST:
            continue
        back = track[int(age) - PAST].astype(np.float64) - np.array([rows[i], cols[i]], dtype=np.float64)
        now = np.linalg.norm(offsets[i])
        then = np.linalg.norm(offsets[i] - back)
        known[i] = True
        closer[i] = now < then - margin
    return closer, known


def errors(weights, bias, x, y):
    """Distance between the predicted and the true offset, in tiles."""
    return np.linalg.norm(x @ weights + bias - y, axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--target", default="nearest_water", choices=("nearest_water", "nearest_foliage", "home_water"))
    ap.add_argument("--input", default="c", choices=("c", "h"))
    ap.add_argument("--baseline", default="enc_obs")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args(argv)

    records = load_records(args.episodes_dir, "sampled", args.split_seed)
    if args.target == "home_water":
        y, ok = drink_site_targets(records)["home_water"]
    else:
        material = "water" if args.target == "nearest_water" else "food"
        y, ok = nearest_targets(records, material)[:2]
    closer, known = approach_mask(records, y)
    splits = splits_of(records.meta["split"])
    usable = ok & known
    print(f"{args.target}: {int(usable.sum())} usable states, of which approaching "
          f"{closer[usable].mean():.1%}")

    out = {}
    for name in (args.input, args.baseline):
        x = records.inputs[name]
        sub = {k: np.array([i for i in idx if usable[i]], dtype=int) for k, idx in splits.items()}
        (w, b, *_) = fit_ridge(x, y, sub)
        out[name] = errors(w, b, x, y)

    # dtype matters: an empty list becomes a float array and cannot index anything
    test = np.array([i for i in splits["test"] if usable[i]], dtype=int)
    print(f"\n{'stratum':<24}{'n':>7}{'  state err':>13}{'  baseline':>12}{'  advantage':>13}")
    for label, sel in (("all test states", test),
                       ("departing", test[~closer[test]]),
                       ("approaching", test[closer[test]])):
        if len(sel) < 40:
            print(f"{label:<24}{len(sel):>7}   too few")
            continue
        s, base = out[args.input][sel].mean(), out[args.baseline][sel].mean()
        print(f"{label:<24}{len(sel):>7}{s:>13.2f}{base:>12.2f}{base - s:>13.2f}")
    print("\nA state advantage that survives on the approaching stratum is a memory of where the resource is.\n"
          "One that collapses there is a memory of where the agent has been.")


if __name__ == "__main__":
    main()
