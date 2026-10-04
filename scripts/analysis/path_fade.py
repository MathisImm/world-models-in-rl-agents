"""Is the path trace used? A relative fade on past_offset_8, scored so that momentum and avoidance stay apart.

    path_fade.py <fade csv> [<fade csv> ...] [--steps 4,8,16]

Act 1 measures a trace of where the agent has recently been; this asks whether the policy uses it. Every arm runs
the same machinery on walking agents (--eligibility walking): a share alpha of what the past_offset_8 read-out says is
replaced, at the event and at every follow step, by the mean state's value (alpha = 0 writes nothing); "scramble"
rotates the current value by a fixed random angle; "blind" writes the alpha = 1 dose into the read-out's complement.

Outcomes over the first k follow steps, counted on moves (stays and blocked moves removed):

  * forward    - displacement along the pre-event heading (the reverse of the true 8-step offset), per move. The
                 one-step steering found the policy moving *away* from an installed past position, i.e. continuing;
                 if that is how the trace is used, removing it lowers forward and rotating it turns the agent;
  * straight   - net Manhattan displacement / moves: directedness regardless of direction;
  * onto_trail - share of moves entering a cell of the agent's own 16 steps before the event: path avoidance;
  * turn_toward_installed (scramble only) - cosine of the displacement with the reverse of the installed offset minus
                 that with the reverse of the agent's own: does the agent head where the rotated trace points.

Momentum and avoidance are kept apart by reporting onto_trail twice: as is, and with straightness as a covariate, since
a straighter agent re-enters its trail less without avoiding anything (outbound_avoidance.py).

Reported per need class and step: arm means, the slope on alpha, blind and scramble against alpha = 0, all with
episode-bootstrap intervals; shards of one run are pooled (necessity.pooled_runs).
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("necessity", pathlib.Path(__file__).resolve().parent / "necessity.py")
nec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nec)

TRAIL_STEPS = 16


def positions(d, k):
    """(n, k, 2) cumulative displacement from the event cell after each of the first k follow steps; NaN after death."""
    return np.stack([d[[f"dr_{j}", f"dc_{j}"]].to_numpy(float) for j in range(1, k + 1)], 1)


def trail(d):
    """(n, 16, 2) the cells of the 16 steps before the event, relative to the event cell."""
    return np.stack([d[[f"back_dr_{j}", f"back_dc_{j}"]].to_numpy(float) for j in range(1, TRAIL_STEPS + 1)], 1)


def outcomes(d, k):
    pos, back = positions(d, k), trail(d)
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    heading = -own / np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-9)
    injected = d[["injected_dr", "injected_dc"]].to_numpy(float)
    n = len(d)
    forward, straight, onto, turn = (np.full(n, np.nan) for _ in range(4))
    for i in range(n):
        p = pos[i]
        if np.isnan(p).any():
            continue
        cells = [(0.0, 0.0)] + [tuple(v) for v in p]
        moves = [b for a, b in zip(cells, cells[1:]) if a != b]
        if not moves:
            forward[i], straight[i], onto[i] = 0.0, np.nan, np.nan
            continue
        net = np.asarray(cells[-1])
        forward[i] = float(net @ heading[i]) / len(moves)
        straight[i] = float(np.abs(net).sum()) / len(moves)
        past = {tuple(v) for v in back[i] if np.isfinite(v).all()}
        onto[i] = float(np.mean([m in past for m in moves]))
        if d.arm.iloc[i] == "scramble" and np.isfinite(injected[i]).all() and np.linalg.norm(net) > 0:
            u = net / np.linalg.norm(net)
            to = lambda v: float(u @ (-v / max(np.linalg.norm(v), 1e-9)))
            turn[i] = to(injected[i]) - to(own[i])
    return {"forward": forward, "straight": straight, "onto_trail": onto, "turn_toward_installed": turn}


def summarise(d, steps, rng, name):
    if set(d.experiment) != {"fade"} or set(d.edit_target) != {"past_offset_8"}:
        raise SystemExit(f"{name}: expected fade rows on past_offset_8 only")
    if set(d.fade_hold) not in ({"relative"}, {"shadow"}):
        raise SystemExit(f"{name}: expected one held fade, relative or shadow, got {sorted(set(d.fade_hold))}")
    rows = []
    for need, part in d.groupby("need"):
        alpha = np.array([nec.alpha_of(a) for a in part.arm])
        arms, episodes = part.arm.to_numpy(), part.episode.to_numpy()
        for k in steps:
            got = outcomes(part, k)
            for metric, values in got.items():
                for arm in sorted(set(arms)):
                    v = values[arms == arm]
                    v = v[np.isfinite(v)]
                    if len(v):
                        rows.append({"run": name, "need": need, "step": k, "metric": metric, "arm": arm,
                                     "value": float(v.mean()), "ci_low": np.nan, "ci_high": np.nan, "events": len(v)})
                if metric == "turn_toward_installed":
                    continue
                fit = nec.slope(values, alpha, episodes, rng)
                if fit is not None:
                    rows.append({"run": name, "need": need, "step": k, "metric": metric, "arm": "slope on alpha",
                                 "value": fit[0], "ci_low": fit[1], "ci_high": fit[2], "events": fit[3]})
                for other in nec.CONTRASTED:
                    fit = nec.contrast(values, arms, episodes, other, "fade_000", rng)
                    if fit is not None:
                        rows.append({"run": name, "need": need, "step": k, "metric": metric,
                                     "arm": f"{other} - fade_000", "value": fit[0], "ci_low": fit[1],
                                     "ci_high": fit[2], "events": fit[3]})
            # Avoidance net of directedness: alpha and straightness together, on the ladder arms.
            ladder = np.isfinite(alpha)
            both = nec.partial_slopes(np.where(ladder, got["onto_trail"], np.nan),
                                      [np.where(ladder, alpha, np.nan), got["straight"]], episodes, rng)
            if both is not None:
                point, lo, hi, n = both[0]
                rows.append({"run": name, "need": need, "step": k, "metric": "onto_trail | straight",
                             "arm": "slope on alpha", "value": point, "ci_low": lo, "ci_high": hi, "events": n})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--ended-holds", choices=nec.ENDED_HOLDS, required=True,
                    help="keep or drop events whose hold was ended by the dose cap")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(0)
    frames = []
    for name, d in nec.pooled_runs(args.csvs):
        d, share = nec.ended_holds(d, args.ended_holds, name)
        print(f"{name}: share of events whose hold ended at the dose cap, by arm\n{share.round(4).to_string()}\n")
        frames.append(pd.DataFrame(summarise(d, steps, rng, name)))
    out = pd.concat(frames)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 800)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
