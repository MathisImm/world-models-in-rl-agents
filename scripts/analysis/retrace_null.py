"""Is retracing a strategy, or is it what any return looks like?

    retrace_null.py --episodes-dir <pool> --trips <trips csv> [--walks 20] [--max-trips 4000]

On the dense structured pilots three quarters of excursions ended with the home water back in view (the trips' end
before 22 Nov 2026; now beside it, and so here), and 67-80 % of
the return steps land on cells the agent already walked on the way out. Read as "they walk back the way they
came", that is a memory claim - the agent would be following a stored trace.

It needs two references before it can mean anything, and they pull in opposite directions.

  * A RANDOM WALK of the same length from the same apex. In a 33x33 arena, after a 7-tile excursion, a walk that
    happens to return has limited room to do it by a different route; some retracing comes free. Conditioned on
    returning, so it is matched to the trips that did.

  * The SHORTEST path back. If the outbound leg was roughly straight, the optimal return *is* the outbound path
    reversed, and a high retrace share is simply what an efficient return looks like. This is the reference that
    decides whether retracing is a strategy or an artefact of the geometry, and it is the stronger test: a walk
    can only beat it by being inefficient.

An actual retrace share near the shortest path's says the agents return efficiently and the overlap is geometry.
One well above it says they prefer their own footsteps to a shorter route, which is a different and much more
interesting claim.
"""
import argparse
import os

import numpy as np
import pandas as pd

from rlmt_repro.probing.episode_data import load_records

MOVES = ((-1, 0), (1, 0), (0, 1), (0, -1))


def passable(tiles):
    import nmmo.lib.material as material
    ok = {m.index for m in material.Habitable.materials}
    return np.isin(tiles, list(ok))


def beside(cell, home):
    """On one of the home's four neighbours, where the agent drinks from it: where a trip returns
    (behaviour.excursions, 22 Nov 2026; before, within Chebyshev 1, the home in view)."""
    return abs(cell[0] - home[0]) + abs(cell[1] - home[1]) == 1


def bfs_back(free, start, goal_view):
    """Shortest path from start to any cell beside the home; returns the cells walked, or None."""
    from collections import deque
    seen = {tuple(start): None}
    q = deque([tuple(start)])
    while q:
        cur = q.popleft()
        if beside(cur, goal_view):
            path, node = [], cur
            while node is not None:
                path.append(node); node = seen[node]
            return path[::-1]
        for dr, dc in MOVES:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in seen or not (0 <= nxt[0] < free.shape[0] and 0 <= nxt[1] < free.shape[1]):
                continue
            if not free[nxt]:
                continue
            seen[nxt] = cur
            q.append(nxt)
    return None


def goal_walk(free, start, home, bias, steps, rng):
    """A walk that knows only a bearing: each step is drawn from a softmax over how much it closes on the home.

    This is the reference the other two cannot supply. Retracing needs a stored route; the shortest path needs the
    home's position; a bearing needs neither, and it is the weakest competence that still gets an agent back. With
    `bias` = 0 it is the unbiased walk, and as bias grows it approaches the greedy direct route - so calibrating
    bias until the walk takes as many steps as the agent actually took compares like with like, at matched
    inefficiency rather than at matched length alone.
    """
    cur, out = tuple(start), []
    for _ in range(steps):
        opts = [(cur[0] + dr, cur[1] + dc) for dr, dc in MOVES]
        opts = [o for o in opts if 0 <= o[0] < free.shape[0] and 0 <= o[1] < free.shape[1] and free[o]]
        if not opts:
            break
        # Manhattan, because the move set is 4-connected: biasing on Chebyshev leaves plateaus where no available
        # move reduces the distance, and the walk then wanders at random exactly where the bearing should bite.
        d = np.array([abs(o[0] - home[0]) + abs(o[1] - home[1]) for o in opts], dtype=float)
        w = np.exp(-bias * (d - d.min()))
        cur = opts[rng.choice(len(opts), p=w / w.sum())]
        out.append(cur)
        if beside(cur, home):
            break
    return out


def calibrate_bias(free, start, home, target_steps, rng, grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0), tries=6):
    """The bearing strength whose walks take about as many steps as the agent did; None if none returns."""
    best, best_gap = None, np.inf
    for bias in grid:
        lens = [len(goal_walk(free, start, home, bias, target_steps * 4, rng)) for _ in range(tries)]
        done = [n for n in lens if n < target_steps * 4]
        if not done:
            continue
        gap = abs(np.mean(done) - target_steps)
        if gap < best_gap:
            best, best_gap = bias, gap
    return best


def random_walk(free, start, steps, rng):
    cur, out = tuple(start), []
    for _ in range(steps):
        opts = [(cur[0] + dr, cur[1] + dc) for dr, dc in MOVES]
        opts = [o for o in opts if 0 <= o[0] < free.shape[0] and 0 <= o[1] < free.shape[1] and free[o]]
        if not opts:
            break
        cur = opts[rng.integers(len(opts))]
        out.append(cur)
    return out


def share_on(cells, outbound):
    return float(np.mean([c in outbound for c in cells])) if cells else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--trips", required=True)
    ap.add_argument("--walks", type=int, default=20)
    ap.add_argument("--max-trips", type=int, default=4000)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", default=None,
                    help="write the per-trip rows (actual, shortest-path, random-walk and goal-biased references) here "
                         "(13 Oct 2026: the paper's numbers come from CSVs, not from this script's printout)")
    args = ap.parse_args(argv)

    trips = pd.read_csv(args.trips)
    trips = trips[trips.outcome == "returned"]
    if trips.empty:
        raise SystemExit("no returned trips in this file")
    records = load_records(args.episodes_dir, "sampled", args.split_seed)
    rng = np.random.default_rng(args.seed)
    free_of = {}

    rows = []
    take = trips.sample(min(args.max_trips, len(trips)), random_state=args.seed)
    for _, t in take.iterrows():
        key = (int(t.episode), int(t.agent))
        if key not in records.trajectories:
            continue
        traj = records.trajectories[key].astype(int)
        s, a, e = int(t.start), int(t.apex), int(t.end)
        if not (0 <= s < a < e < len(traj)):
            continue
        ep = int(t.episode)
        if ep not in free_of:
            free_of[ep] = passable(records.tiles[ep])
        free = free_of[ep]
        outbound = {tuple(p) for p in traj[s:a + 1]}
        actual = [tuple(p) for p in traj[a + 1:e + 1]]
        home = (int(t.home_row), int(t.home_col))
        best = bfs_back(free, traj[a], home)
        walks = [random_walk(free, traj[a], len(actual), rng) for _ in range(args.walks)]
        back = [w for w in walks if any(beside(c, home) for c in w)]
        bias = calibrate_bias(free, traj[a], home, len(actual), rng)
        gw = [goal_walk(free, traj[a], home, bias, len(actual) * 4, rng) for _ in range(args.walks)] if bias is not None else []
        gw = [w for w in gw if w and beside(w[-1], home)]
        rows.append({
            "actual_retrace": share_on(actual, outbound),
            "actual_steps": len(actual),
            "optimal_retrace": share_on(best[1:], outbound) if best and len(best) > 1 else np.nan,
            "optimal_steps": len(best) - 1 if best else np.nan,
            "walk_retrace_all": float(np.nanmean([share_on(w, outbound) for w in walks])),
            "walk_retrace_returned": float(np.nanmean([share_on(w, outbound) for w in back])) if back else np.nan,
            "walk_return_rate": len(back) / max(len(walks), 1),
            "bias": bias if bias is not None else np.nan,
            "goal_retrace": float(np.nanmean([share_on(w, outbound) for w in gw])) if gw else np.nan,
            "goal_steps": float(np.nanmean([len(w) for w in gw])) if gw else np.nan,
            "outbound_steps": a - s})
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("no returned trip could be matched to its trajectory")
    if args.out_csv:
        d.assign(trips=os.path.basename(args.trips)).to_csv(args.out_csv, index=False)
    print(f"{args.trips.split('/')[-1]}   {len(d)} returned trips, {args.walks} random walks each\n")
    print(f"  actual retrace share            {d.actual_retrace.mean():.3f}")
    print(f"  shortest-path retrace share     {d.optimal_retrace.mean():.3f}   <- what efficiency alone gives")
    print(f"  random walk, conditioned on return {d.walk_retrace_returned.mean():.3f}")
    print(f"  goal-biased walk, matched length  {d.goal_retrace.mean():.3f}   <- a bearing and nothing else")
    print(f"  random walk, all                {d.walk_retrace_all.mean():.3f}")
    print(f"\n  actual return steps {d.actual_steps.mean():.1f} vs shortest {d.optimal_steps.mean():.1f} "
          f"vs goal-biased {d.goal_steps.mean():.1f}   (outbound leg was {d.outbound_steps.mean():.1f})")
    print(f"  a random walk of the same length returns {d.walk_return_rate.mean():.1%} of the time")
    above = (d.actual_retrace > d.optimal_retrace).mean()
    print(f"\n  trips retracing MORE than the shortest path would: {above:.1%}")
    print("\nThree references, three competences. Near the SHORTEST path: the agent knows where home is. Near the\n"
          "GOAL-BIASED walk: it knows only a bearing. Above both, and near the outbound leg's own length: it is\n"
          "following its own route back, which is the only one of the three that needs a stored trace.")


if __name__ == "__main__":
    main()
