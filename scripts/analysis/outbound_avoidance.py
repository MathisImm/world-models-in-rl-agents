"""On the way out, do the agents keep off their own trail - or does momentum explain it?

    outbound_avoidance.py --episodes-dir <pool> --trips <trips csv> [--walks 25]

On the way home agents retrace 68-76 % of their steps against a random walk's 39 %, so they revisit their own
cells twice as often as chance. Whatever a return is, it is not avoidance. The outbound leg is where avoidance
would actually pay - an explorer that does not re-cover ground - and it has never been measured.

The trap is that a *straight* walk revisits almost nothing without avoiding anything: going forward is enough.
A random walk is diffusive and revisits constantly, so comparing an agent to one would show "avoidance" for any
directed policy whatsoever. The reference therefore has to be directed to the same degree as the agent:

  * PERSISTENT WALK - keeps a heading and is drawn from a softmax over alignment with it, with the persistence
    calibrated per trip until the walk's straightness matches the agent's own. It has no memory of where it has
    been, so whatever it revisits is what momentum alone revisits.

Agent below the matched walk means it is keeping off its trail beyond what its directedness explains. Agent at the
walk means momentum is the whole story, and "moving away from the past" needs no avoidance term.
"""
import argparse

import numpy as np
import pandas as pd

from rlmt_repro.grid_paths import passable
from rlmt_repro.probing.episode_data import load_records

MOVES = ((-1, 0), (1, 0), (0, 1), (0, -1))


def moves_of(cells, start):
    """The cells actually entered, with stays and blocked moves dropped.

    A Stay (or a move into an impassable tile, which the environment turns into one) leaves the agent on the cell
    it is already on. Counted as a step, that is a "revisit" the memoryless walk can never make, since it always
    moves - so revisits are only ever counted over cells *entered*.
    """
    out, prev = [], tuple(start)
    for c in cells:
        if tuple(c) != prev:
            out.append(tuple(c))
        prev = tuple(c)
    return out


def revisit_rate(cells):
    """Share of moves landing on a cell already entered earlier in this leg (stays removed by moves_of)."""
    seen, hits = set(), 0
    for c in cells:
        if c in seen:
            hits += 1
        seen.add(c)
    return hits / len(cells) if cells else np.nan


def straightness(cells, start):
    path = [start] + list(cells)
    walked = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(path, path[1:]))
    net = abs(path[-1][0] - start[0]) + abs(path[-1][1] - start[1])
    return net / walked if walked else np.nan


def persistent_walk(free, start, heading, persistence, steps, rng):
    """A walk with a heading and no memory: momentum without avoidance."""
    cur, out, h = tuple(start), [], np.array(heading, dtype=float)
    if np.linalg.norm(h) == 0:
        h = np.array([1.0, 0.0])
    h = h / np.linalg.norm(h)
    for _ in range(steps):
        opts = [(cur[0] + dr, cur[1] + dc) for dr, dc in MOVES]
        keep = [(o, np.array([o[0] - cur[0], o[1] - cur[1]], float)) for o in opts
                if 0 <= o[0] < free.shape[0] and 0 <= o[1] < free.shape[1] and free[o]]
        if not keep:
            break
        align = np.array([float(v @ h) for _, v in keep])
        w = np.exp(persistence * align)
        j = rng.choice(len(keep), p=w / w.sum())
        nxt, step = keep[j]
        h = 0.5 * h + 0.5 * step / max(np.linalg.norm(step), 1e-9)   # the heading follows the walk
        h = h / max(np.linalg.norm(h), 1e-9)
        cur = nxt
        out.append(cur)
    return out


def calibrate(free, start, heading, target_straight, steps, rng,
              grid=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0), tries=5):
    """The persistence whose walks are as straight as the agent was."""
    best, gap = None, np.inf
    for p in grid:
        vals = [straightness(persistent_walk(free, start, heading, p, steps, rng), start) for _ in range(tries)]
        vals = [v for v in vals if np.isfinite(v)]
        if not vals:
            continue
        d = abs(np.mean(vals) - target_straight)
        if d < gap:
            best, gap = p, d
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--trips", required=True)
    ap.add_argument("--walks", type=int, default=25)
    ap.add_argument("--max-trips", type=int, default=2000)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    trips = pd.read_csv(args.trips)
    records = load_records(args.episodes_dir, "sampled", args.split_seed)
    rng = np.random.default_rng(args.seed)
    free_of, rows = {}, []
    take = trips.sample(min(args.max_trips, len(trips)), random_state=args.seed)
    for _, t in take.iterrows():
        key = (int(t.episode), int(t.agent))
        if key not in records.trajectories:
            continue
        traj = records.trajectories[key].astype(int)
        s, a = int(t.start), int(t.apex)
        if not (0 <= s < a < len(traj)) or a - s < 4:
            continue
        ep = int(t.episode)
        if ep not in free_of:
            free_of[ep] = passable(records.tiles[ep])
        free = free_of[ep]
        steps = [tuple(p) for p in traj[s + 1:a + 1]]
        start = tuple(traj[s])
        out = moves_of(steps, start)
        if len(out) < 4:
            continue
        stay_share = 1 - len(out) / len(steps)
        head = np.subtract(out[0], start)
        act_rev, act_str = revisit_rate(out), straightness(out, start)
        if not np.isfinite(act_str):
            continue
        p = calibrate(free, start, head, act_str, len(out), rng)
        walks = [persistent_walk(free, start, head, p, len(out), rng) for _ in range(args.walks)]
        rows.append({"episode": ep, "steps": len(out), "actual_revisit": act_rev, "actual_straight": act_str,
                     "persistence": p, "stay_share": stay_share,
                     "walk_revisit": float(np.nanmean([revisit_rate(w) for w in walks])),
                     "walk_straight": float(np.nanmean([straightness(w, start) for w in walks]))})
    d = pd.DataFrame(rows)
    print(f"{args.trips.split('/')[-1]}   {len(d)} outbound legs from {d.episode.nunique()} episodes, "
          f"{args.walks} matched walks each\n")
    print(f"  outbound length              {d.steps.mean():.1f} moves (stays and blocked moves removed: "
          f"{d.stay_share.mean():.1%} of steps)")
    print(f"  agent straightness           {d.actual_straight.mean():.3f}")
    print(f"  matched-walk straightness    {d.walk_straight.mean():.3f}   <- calibration check")
    print(f"\n  agent revisit rate           {d.actual_revisit.mean():.3f}")
    print(f"  matched-walk revisit rate    {d.walk_revisit.mean():.3f}")
    diff = (d.actual_revisit - d.walk_revisit).to_numpy()
    # Legs of one episode share a map and often an agent, so episodes are resampled, not legs (until 2026-10-04 the
    # bootstrap drew legs, which made the interval too narrow).
    unique, index = np.unique(d.episode.to_numpy(), return_inverse=True)
    sums, counts = np.bincount(index, diff, len(unique)), np.bincount(index, minlength=len(unique))
    boot = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        boot.append((w @ sums) / (w @ counts))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  difference                   {diff.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]   "
          f"(legs below the walk: {(diff < 0).mean():.1%}, at it: {(diff == 0).mean():.1%})")
    verdict = ("BELOW the matched walk: the agent keeps off its trail beyond what its directedness explains."
               if hi < 0 else
               "ABOVE the matched walk: the agent re-enters its own cells more than momentum alone would."
               if lo > 0 else
               "AT the matched walk: momentum is the whole story and no avoidance term is needed.")
    print("\n" + verdict)


if __name__ == "__main__":
    main()
