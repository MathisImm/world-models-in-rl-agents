"""Where do agents go when a pre-return patch changes their perceived body state?

    patch_destination.py <obs_patch csv> [...] [--arm food] [--steps 4,8,16,24] [--draws 2000] [--pool]

Rows come from collection/intervene.py --experiment obs_patch: the pre-return patches (--eligibility pre_return
--replay, prereturn.py) or the observation patch at any moment with a remembered water out of view (obs_patch.py;
16 follow steps, so --steps up to 16). On the
foliage variants a hunger patch (the arm named "food"; "treated" always patches water) makes agents get *less* close
to their main foliage and eat less (2026-10-06), and they do not approach their main water either. This asks where
they go instead. Per follow step k, the chosen arm against noop (episode intervals, prereturn.difference):

  * moves      - steps on which the agent changed cell (does it stop?);
  * net        - Manhattan length of the displacement (does it go far?);
  * closer_own / closer_nearest / closer_home - tiles gained toward the event's target (the main site on the
    pre-return variants - the main foliage on the foliage ones; the nearest remembered water on the observation
    patch), the nearest remembered site of that resource when it is a different cell (foliage variants), and the main
    water;
  * closer_foliage - tiles gained toward the nearest remembered foliage at the event, in every file;
  * outward    - tiles gained *away* from the centre of the area explored so far (exploring new ground > 0);
  * retrace    - share of moves entering a cell of the agent's own 16 steps before the event (going back the way it
    came);
  * ate, drank - within the follow window.

Reported overall and by the agent's true need at the event. --pool: the files are parts of one run (a shard stopped by
the time limit and its continuation), analysed together as prereturn.py --pool does (2026-10-10).
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("prereturn", pathlib.Path(__file__).resolve().parent / "prereturn.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


def landmark(d, name):
    return d[[f"{name}_dr", f"{name}_dc"]].to_numpy(float)


def gained(target, disp):
    return np.abs(target).sum(1) - np.abs(target - disp).sum(1)


def path(d, k):
    """Positions relative to the event after steps 1..k, shape (n, k, 2)."""
    return np.stack([d[[f"dr_{j}", f"dc_{j}"]].to_numpy(float) for j in range(1, k + 1)], axis=1)


def measures(d, k):
    disp = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    p = path(d, k)
    cells = np.concatenate([np.zeros((len(d), 1, 2)), p], axis=1)
    moved = np.any(cells[:, 1:] != cells[:, :-1], axis=2)
    back = np.stack([d[[f"back_dr_{j}", f"back_dc_{j}"]].to_numpy(float) for j in range(1, 17)], axis=1)
    retrace = np.full(len(d), np.nan)
    for i in range(len(d)):
        if np.isnan(cells[i]).any() or not moved[i].any():
            continue
        trail = {tuple(v) for v in back[i] if np.isfinite(v).all()}
        entered = [tuple(c) for c, m in zip(cells[i, 1:], moved[i]) if m]
        retrace[i] = np.mean([c in trail for c in entered])
    own, nearest = landmark(d, "own"), landmark(d, "foliage" if set(d.resource) == {"foliage"} else "own")
    differs = np.any(np.abs(nearest - own) > 0, axis=1)
    out = {"moves": moved.sum(1).astype(float), "net": np.abs(disp).sum(1),
           "closer_own": gained(own, disp),
           "closer_nearest": np.where(differs, gained(nearest, disp), np.nan),
           "closer_home": gained(landmark(d, "home"), disp),
           "closer_foliage": gained(landmark(d, "foliage"), disp),
           "outward": -gained(landmark(d, "explored"), disp),
           "retrace": retrace}
    bad = np.isnan(disp).any(1)
    for v in out.values():
        v[bad] = np.nan
    return out


def table(d, arm, steps, rng, draws):
    arms, episodes = d.arm.to_numpy(), d.episode.to_numpy()
    rows = []
    for k in steps:
        for name, values in measures(d, k).items():
            point, lo, hi = pr.difference(values, arms, episodes, arm, "noop", rng, draws)
            ref = values[(arms == "noop") & np.isfinite(values)]
            rows.append({"measure": name, "step": k, "noop": ref.mean() if len(ref) else np.nan,
                         "minus_noop": point, "lo": lo, "hi": hi})
    for name in ("ate", "drank"):
        values = d[name].to_numpy(float)
        point, lo, hi = pr.difference(values, arms, episodes, arm, "noop", rng, draws)
        rows.append({"measure": name, "step": np.nan, "noop": values[arms == "noop"].mean(), "minus_noop": point,
                     "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--arm", default="food", help="the arm compared with noop (food: the hunger / food-satiety patch)")
    ap.add_argument("--steps", default="4,8,16,24")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--pool", action="store_true", help="the files are parts of one run: analyse them together")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",")]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    parts = [(" + ".join(args.csvs), pr.pooled(args.csvs))] if args.pool else \
        [(p, pr.agreed(pd.read_csv(p), p)) for p in args.csvs]
    for path_, d in parts:
        for column in ("arm", "episode", "need", "resource", "explored_dr", "back_dr_16", f"dr_{max(steps)}"):
            if column not in d.columns:
                raise SystemExit(f"{path_}: no {column} column")
        if args.arm not in set(d.arm) or "noop" not in set(d.arm):
            raise SystemExit(f"{path_}: needs the arms {args.arm} and noop")
        rng = np.random.default_rng(0)
        print(f"== {path_}: {args.arm} - noop, all needs ({(d.arm == args.arm).sum()} events)")
        print(table(d, args.arm, steps, rng, args.draws).round(3).to_string(index=False))
        for need, part in d.groupby("need"):
            t = table(part, args.arm, [steps[-2]], rng, args.draws)
            print(f"   need {need} ({(part.arm == args.arm).sum()} events), step {steps[-2]}: " + ", ".join(
                f"{r.measure} {r.minus_noop:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]" for r in t.itertuples()))
        print()


if __name__ == "__main__":
    main()
