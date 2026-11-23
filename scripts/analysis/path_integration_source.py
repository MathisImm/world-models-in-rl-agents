"""What does the state integrate its displacement from: the move it favoured, or the move that happened?

    path_integration_source.py --episodes-dir <pool> --checkpoint <model.pt> --readout <c.npz> --out-csv <csv>
                               [--targets spawn_offset,past_offset_8,position] [--max-lives 3000]
                               [--horizons 1,2,4,8] [--boot 500] [--perms 200]

The observation holds no position and no record of the agent's own moves, yet the state holds its displacement
(Discussion, 17 Nov). Three sources are open to it: the move its own state favoured (the next step receives the h that
set the move distribution, but not the sampled move), the shift of the 3x3 view (only where neighbouring tiles
differ) and the consequences of moving. Recording samples the actions, so the move taken sometimes differs from the
one the policy favoured; on uniform ground a step leaves the view unchanged. Both separate the sources.

Lives are replayed exactly from spawn (pools with a 32-frame history, records at ages 16-31 outside the read-out's
training split, the oldest per life), so every step t has its state c_t, its move distribution p_t (the move head on
h_t, masked to the habitable neighbours) and the step's real move m_t = pos_{t+1} - pos_t. For each read-out target
the decoded change over the step, d_t = dec(c_{t+1}) - dec(c_t), is regressed on the real move and the favoured move
(argmax of p_t, as a unit vector or zero for "stay"), one scalar coefficient each over both coordinates; for the
8-step path offset the move dropping out of the window (pos_{t-7} - pos_{t-8}) is a third regressor. A move m changes
the spawn offset and the 8-step offset by -m and the position by +m, so integrating a move gives a negative
coefficient on the two offsets and a positive one on position.

Subsets (analysis "step"):
  all               every step from age 8 on
  mismatch          the sampled move differs from the favoured one (the only steps where the two can be told apart)
  mismatch_view     ... and the 3x3 view changed over the step (materials of the map, depletion ignored; first run)
  mismatch_blind    ... and it did not
  mismatch_obsview  ... and the tile values of the observation changed (depleted foliage counts as a change)
  mismatch_obsblind ... and the tile values stayed the same and no other entity was in view at t or t + 1: nothing in
                    the observation tells which move happened (the strict blind subset)
  mismatch_obs{view,blind}_{confident,unsure}: split at this network's median probability of the favoured move over
                    all mismatch steps (mismatches happen mostly where the policy is unsure)
  agree_obsview     the favoured move was taken, moved, the tile values changed: the reference, fitted on the real move
                    alone; every coefficient is also reported as a share of this one (share columns, same draws)
  agree_obsblind    the favoured move was taken and moved on an unchanged observation (real move alone)
  blocked           a move was taken and the position did not change (occupancy); the regressor is the move taken
If the state integrates what its policy favoured, the favoured coefficient carries the update where the two differ;
if it reads the outcome, the real-move coefficient does, and in mismatch_obsblind it should fall toward zero.

Further analyses:
  expected     mismatch_obsview and mismatch_obsblind fitted on the real move and the expected move under p_t instead
               of the argmax
  persistence  for events in mismatch_obsblind and mismatch_obsview, the decoded change from t to t + k (k in
               --horizons) regressed on the event's real and favoured moves, the real moves of the k - 1 steps after
               it (summed; "later") and, for the 8-step offset, the moves that left the window ("back"). If the state
               integrated a move that did not happen, the favoured coefficient stays as k grows (a carried error; for
               the 8-step offset until the move leaves the window); if the read-out only picks up where the agent is
               heading, it falls back toward zero.
Every fit has an intercept per coordinate (a drift of the decoded value, or a direction the agent prefers, would
otherwise load on any regressor with a nonzero mean). Intervals resample episodes (all analyses in the same draws).
For every favoured or expected coefficient a null permutes that regressor over the subset's steps (--perms draws, 2.5
and 97.5 percentiles; within episodes the few steps per episode leave too few permutations); where the agent is
heading is the persistence analysis's question. The action index is checked against the trajectories (MOVES order)
and the tile block of the observation against the map before anything is fitted; a replay that does not reproduce
the recorded state stops the script.
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import torch

_here = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gp", _here / "gate_pathway.py")
gp = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(gp)
_spec = importlib.util.spec_from_file_location("rr", _here / "retention_replay.py")
rr = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rr)

from rlmt_repro.collection.intervene import MOVES, load_readout
from rlmt_repro.probing.episode_data import ENTITY_STRIDE, obs_layout
from rlmt_repro.probing.memory_probes import MOVE_HEAD
from rlmt_repro.probing.steer_logits import move_head

MIN_AGE, MAX_AGE, LAG = 16, 31, 8
MIN_MOVE_AGREEMENT = 0.9   # share of non-stay actions whose move matches the trajectory; below it the order is wrong
MIN_TILE_AGREEMENT = 0.99  # share of frames whose tile block is the map crop (depleted foliage allowed)
MIN_STEPS = 30
FOLIAGE, SCRUB = 4, 3      # foliage depletes to scrub: the only way a frame's tiles may differ from the initial map
SIGN = {"spawn_offset": -1, "past_offset_8": -1, "position": 1}
STEP_SUBSETS = ("all", "mismatch", "mismatch_view", "mismatch_blind", "mismatch_obsview", "mismatch_obsblind",
                "mismatch_obsview_confident", "mismatch_obsview_unsure", "mismatch_obsblind_confident",
                "mismatch_obsblind_unsure", "agree_obsview", "agree_obsblind", "blocked")
REAL_ONLY = ("agree_obsview", "agree_obsblind")
EXPECTED_SUBSETS = ("mismatch_obsview", "mismatch_obsblind")
EVENT_SUBSETS = ("mismatch_obsblind", "mismatch_obsview")
REFERENCE = "agree_obsview"


def habitable_set():
    import nmmo.lib.material as material
    return {m.index for m in material.Habitable.materials}


def move_mask(tiles, pos, habitable):
    """(5,) moves the map allows from pos (water and stone impassable; occupancy ignored); stay always allowed."""
    mask = np.ones(len(MOVES), dtype=bool)
    for j, (dr, dc) in enumerate(MOVES[:4]):
        r, c = int(pos[0] + dr), int(pos[1] + dc)
        mask[j] = 0 <= r < tiles.shape[0] and 0 <= c < tiles.shape[1] and int(tiles[r, c]) in habitable
    return mask


def crop(tiles, pos):
    r, c = int(pos[0]), int(pos[1])
    return tiles[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]


class Frames:
    """The parts of a raw observation this analysis reads: the 3x3 tile block (row-major materials, the last 9
    values; checked against the map in main) and the entity rows (id first)."""

    def __init__(self, dim):
        self.own, self.row0, self.n = obs_layout(dim)
        self.tile0 = self.row0 + ENTITY_STRIDE * self.n
        if dim - self.tile0 != 9:
            raise ValueError(f"an observation of {dim} values leaves {dim - self.tile0} tile values, not 9")

    def tiles(self, frames):
        return frames[..., self.tile0:]

    def others(self, frames):
        """Whether an entity other than the agent itself is in each frame."""
        ids = frames[..., self.row0:self.tile0:ENTITY_STRIDE]
        return ((ids != 0) & (ids != frames[..., self.own:self.own + 1])).any(-1)


def tile_agreement(frame_tiles, traj, tiles):
    """(matching, compared) frames: tile blocks equal to the map crop at the agent's position, depleted foliage
    allowed. Frames whose crop is cut by the map edge are not compared."""
    ok = n = 0
    for t in range(len(frame_tiles)):
        expect = crop(tiles, traj[t]).ravel().astype(np.int64)
        if expect.size != 9:
            continue
        seen = frame_tiles[t].astype(np.int64)
        n += 1
        ok += bool(np.all((seen == expect) | ((expect == FOLIAGE) & (seen == SCRUB))))
    return ok, n


def life_steps(traj, actions, probs, tiles, frame_tiles, others, horizons):
    """Per step t (LAG <= t < len(probs) - 1) of one life, as a dict of arrays: the real, favoured, taken, expected and
    back moves (n, 2), p_fav, the flags, and per horizon k the summed real moves R_k = pos_{t+k} - pos_t, the moves
    that left the 8-step window B_k = pos_{t-8+k} - pos_{t-8} and whether t + k is still in the replay (valid_k).
    traj (A+1, 2) positions by age, actions (A, heads), probs (A+1, 5) masked move distributions, frame_tiles (A+1, 9)
    and others (A+1,) from the observation frames."""
    last = len(probs) - 1
    ts = np.arange(LAG, last)
    traj = np.asarray(traj, dtype=float)
    taken = np.asarray(actions)[ts, MOVE_HEAD].astype(int)
    fav = np.argmax(probs[ts], axis=1)
    real = traj[ts + 1] - traj[ts]
    out = {"t": ts, "real": real, "favoured": MOVES[fav].copy(), "taken": MOVES[taken].copy(),
           "expected": probs[ts] @ MOVES, "p_fav": probs[ts, fav],
           "back": traj[ts - LAG + 1] - traj[ts - LAG],
           "mismatch": taken != fav, "blocked": (taken < 4) & ~real.any(1),
           "view_changed": np.array([not np.array_equal(crop(tiles, traj[t]), crop(tiles, traj[t + 1])) for t in ts],
                                    dtype=bool),
           "obs_view_changed": np.any(frame_tiles[ts] != frame_tiles[ts + 1], axis=1),
           "obs_other": others[ts] | others[ts + 1]}
    for k in horizons:
        ok = ts + k <= last
        out[f"valid_{k}"] = ok
        out[f"R_{k}"] = np.where(ok[:, None], traj[np.minimum(ts + k, last)] - traj[ts], 0.0)
        out[f"B_{k}"] = np.where(ok[:, None], traj[ts - LAG + k] - traj[ts - LAG], 0.0)
    return out


def move_agreement(steps):
    """Share of steps with a non-stay action, not blocked, whose real move equals the action's move."""
    moved = steps["taken"].any(1) & steps["real"].any(1)
    if not moved.any():
        raise SystemExit("no step with a move")
    return float(np.mean(np.all(steps["taken"][moved] == steps["real"][moved], axis=1)))


def subset_masks(steps):
    """({subset: (n,) mask}, confidence cut) for the step analysis; the cut is the median p_fav over mismatch steps."""
    mis = steps["mismatch"] & ~steps["blocked"]
    moved = steps["real"].any(1)
    obsblind = ~steps["obs_view_changed"] & ~steps["obs_other"]
    agree = ~steps["mismatch"] & moved & ~steps["blocked"]
    out = {"all": np.ones(len(mis), bool), "mismatch": mis,
           "mismatch_view": mis & steps["view_changed"], "mismatch_blind": mis & ~steps["view_changed"],
           "mismatch_obsview": mis & steps["obs_view_changed"], "mismatch_obsblind": mis & obsblind,
           "agree_obsview": agree & steps["obs_view_changed"], "agree_obsblind": agree & obsblind,
           "blocked": steps["blocked"]}
    cut = float(np.median(steps["p_fav"][mis])) if mis.any() else np.inf
    for name in ("mismatch_obsview", "mismatch_obsblind"):
        out[f"{name}_confident"] = out[name] & (steps["p_fav"] >= cut)
        out[f"{name}_unsure"] = out[name] & (steps["p_fav"] < cut)
    return out, cut


def design(regs):
    """(n, 2, p + 2): the (n, 2) regressors, then an intercept for each coordinate."""
    n = len(regs[0])
    rows = np.broadcast_to(np.array([1.0, 0.0])[None, :], (n, 2))
    cols = np.broadcast_to(np.array([0.0, 1.0])[None, :], (n, 2))
    return np.stack(list(regs) + [rows, cols], axis=-1)


def per_episode_stats(d, regs, episode_index, n_episodes):
    """Per-episode sufficient statistics of the scalar regression of d (n, 2) on the (n, 2) regressors and the two
    intercepts, pooled over both coordinates: X'X (E, p + 2, p + 2) and X'y (E, p + 2)."""
    x = design(regs)
    p = x.shape[-1]
    xx = np.zeros((n_episodes, p, p)); xy = np.zeros((n_episodes, p))
    np.add.at(xx, episode_index, np.einsum("ncp,ncq->npq", x, x))
    np.add.at(xy, episode_index, np.einsum("ncp,nc->np", x, d))
    return xx, xy


def solve(xx, xy, weights):
    """Coefficients from per-episode statistics weighted by episode counts; None if singular."""
    a = np.tensordot(weights, xx, axes=1); b = weights @ xy
    if np.linalg.matrix_rank(a) < a.shape[0]:
        return None
    return np.linalg.solve(a, b)


def fit(d, regs):
    """Scalar coefficients of d (n, 2) on the (n, 2) regressors over both coordinates, then the two intercepts;
    None if singular."""
    x = design(regs)
    a = np.einsum("ncp,ncq->pq", x, x)
    if np.linalg.matrix_rank(a) < a.shape[0]:
        return None
    return np.linalg.solve(a, np.einsum("ncp,nc->p", x, d))


def specs_for(steps, decoded, masks, targets, horizons):
    """Every fit as (target, analysis, subset, horizon, regressor names, mask, d, regressors)."""
    specs = []
    for name in targets:
        d1 = decoded[name][1]
        back = name == "past_offset_8"
        for subset in STEP_SUBSETS:
            names = ["taken"] if subset == "blocked" else ["real"] if subset in REAL_ONLY else ["real", "favoured"]
            names = names + (["back"] if back else [])
            specs.append((name, "step", subset, 1, names, masks[subset], d1, [steps[r] for r in names]))
        for subset in EXPECTED_SUBSETS:
            names = ["real", "expected"] + (["back"] if back else [])
            specs.append((name, "expected", subset, 1, names, masks[subset], d1, [steps[r] for r in names]))
        for subset in EVENT_SUBSETS:
            for k in horizons:
                later = ["later"] if k > 1 else []
                names = ["real", "favoured"] + later + (["back"] if back else [])
                regs = [steps["real"], steps["favoured"]] + ([steps[f"R_{k}"] - steps["real"]] if later else []) \
                    + ([steps[f"B_{k}"]] if back else [])
                specs.append((name, "persistence", subset, k, names, masks[subset] & steps[f"valid_{k}"],
                              decoded[name][k], regs))
    return specs


def analyse(steps, decoded, targets, horizons, rng, boot, perms):
    """All fits, with episode-bootstrap intervals, shares of the reference coefficient and permutation nulls.
    steps: dict of per-step arrays (life_steps, concatenated, plus "episode" and "agent"); decoded: {target: {k: (n, 2)
    decoded change from t to t + k}}."""
    masks, cut = subset_masks(steps)
    unique, episode_index = np.unique(steps["episode"], return_inverse=True)
    n_ep = len(unique)
    specs = specs_for(steps, decoded, masks, targets, horizons)
    stats, points = [], []
    for (_, _, _, _, names, mask, d, regs) in specs:
        if mask.sum() < MIN_STEPS:
            stats.append(None); points.append(None); continue
        s = per_episode_stats(d[mask], [r[mask] for r in regs], episode_index[mask], n_ep)
        stats.append(s); points.append(solve(*s, np.ones(n_ep)))
    ref_of = {name: next(i for i, sp in enumerate(specs) if sp[0] == name and sp[1] == "step" and sp[2] == REFERENCE)
              for name in targets}
    draws = [[] for _ in specs]
    for _ in range(boot):
        w = np.bincount(rng.integers(0, n_ep, n_ep), minlength=n_ep).astype(float)
        sol = [None if s is None else solve(*s, w) for s in stats]
        for i, b in enumerate(sol):
            ref = sol[ref_of[specs[i][0]]]
            if b is not None and ref is not None:
                p = len(specs[i][4])
                draws[i].append(np.concatenate([b[:p], b[:p] / ref[0]]))
    out = []
    for i, (name, analysis, subset, k, names, mask, d, regs) in enumerate(specs):
        base = dict(target=name, analysis=analysis, subset=subset, horizon=k, steps=int(mask.sum()),
                    lives=len(set(zip(steps["episode"][mask], steps["agent"][mask]))), confidence_cut=cut)
        point, ref = points[i], points[ref_of[name]]
        if point is None:
            out.append({**base, "regressor": "none"}); continue
        nulls = {}
        for j, r in enumerate(names):
            if r not in ("favoured", "expected") or perms == 0:
                continue
            regs_p = [x[mask] for x in regs]
            values = []
            for _ in range(perms):
                regs_p[j] = regs[j][mask][rng.permutation(int(mask.sum()))]
                b = fit(d[mask], regs_p)
                if b is not None:
                    values.append(b[j])
            nulls[r] = np.percentile(values, [2.5, 97.5]) if values else (np.nan, np.nan)
        boots = np.array(draws[i])
        for j, r in enumerate(names):
            row = {**base, "regressor": r, "value": point[j], "share": np.nan if ref is None else point[j] / ref[0]}
            if len(boots):
                lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
                row.update(ci_low=lo[j], ci_high=hi[j], share_low=lo[len(names) + j], share_high=hi[len(names) + j])
            if r in nulls:
                row.update(null_low=nulls[r][0], null_high=nulls[r][1])
            out.append(row)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--readout", required=True, help="read-out npz on c (linear_readout --save-readout)")
    ap.add_argument("--targets", default="spawn_offset,past_offset_8,position")
    ap.add_argument("--max-lives", type=int, default=3000)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--horizons", default="1,2,4,8")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    targets = args.targets.split(",")
    unknown = set(targets) - set(SIGN)
    if unknown:
        raise SystemExit(f"unknown targets {sorted(unknown)}; choose from {sorted(SIGN)}")
    horizons = sorted({int(k) for k in args.horizons.split(",")})
    if horizons[0] != 1 or horizons[-1] > MIN_AGE - LAG:
        raise SystemExit(f"--horizons must include 1 and stay within {MIN_AGE - LAG} steps")

    loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    loaded.eval()
    policy, lstm = gp.inner_policy(loaded), gp.the_lstm(loaded)
    w_move, b_move = move_head(args.checkpoint)[:2]
    readouts = {k: load_readout(args.readout, k, "pinv")[:2] for k in targets}

    records = rr.load_records(args.episodes_dir, "sampled", args.split_seed)
    if "obs_history" not in records.inputs or records.actions is None:
        raise SystemExit(f"{args.episodes_dir}: needs an observation history and recorded actions (protocol v3)")
    layout = Frames(records.inputs["obs_history"].shape[2])
    meta = records.meta
    ok = (meta["age"] >= MIN_AGE) & (meta["age"] <= min(MAX_AGE, records.inputs["obs_history"].shape[1] - 1)) \
        & (np.asarray(meta["split"]).astype(str) != "train")
    if not ok.any():
        raise SystemExit("no sampled records at ages 16-31 outside the training split")
    frame = pd.DataFrame({"i": np.flatnonzero(ok), "episode": meta["episode"][ok], "agent": meta["agent"][ok],
                          "age": meta["age"][ok]})
    oldest = frame.sort_values("age").groupby(["episode", "agent"]).tail(1)
    if len(oldest) > args.max_lives:
        oldest = oldest.iloc[rng.permutation(len(oldest))[:args.max_lives]]
    print(f"{len(oldest)} lives, ages {oldest.age.min()}-{oldest.age.max()}")

    habitable = habitable_set()
    parts, gaps, tile_ok, tile_n = [], [], 0, 0
    for age, group in oldest.groupby("age"):
        idx = group.i.to_numpy()
        frames = records.inputs["obs_history"][idx][:, -(age + 1):].astype(np.float32)
        hs, cs = rr.replay(lstm, rr.encode_frames(policy, frames))
        gaps.append(max(np.abs(hs[:, -1] - records.inputs["h"][idx]).max(),
                        np.abs(cs[:, -1] - records.inputs["c"][idx]).max()))
        for k, i in enumerate(idx):
            e, aid = int(meta["episode"][i]), meta["agent"][i]
            traj, tiles = records.trajectories[(e, aid)][:age + 1].astype(np.int64), records.tiles[e]
            frame_tiles, others = layout.tiles(frames[k]), layout.others(frames[k])
            a, n = tile_agreement(frame_tiles, traj, tiles)
            tile_ok += a; tile_n += n
            masks = np.stack([move_mask(tiles, traj[t], habitable) for t in range(age + 1)])
            logits = np.where(masks, hs[k] @ w_move.T + b_move, -1e9)
            probs = np.exp(logits - logits.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)
            part = life_steps(traj, records.actions[(e, aid)], probs, tiles, frame_tiles, others, horizons)
            ts = part["t"]
            for name, (w, b) in readouts.items():
                dec = cs[k] @ w + b
                for h in horizons:
                    part[f"{name}_d_{h}"] = dec[np.minimum(ts + h, age)] - dec[ts]
            part["episode"] = np.full(len(ts), e)
            part["agent"] = np.full(len(ts), str(aid))
            parts.append(part)
    if max(gaps) > rr.REPLAY_TOLERANCE:
        raise SystemExit(f"replay does not reproduce the recorded states (max gap {max(gaps):.2e})")
    steps = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    agreement = move_agreement(steps)
    if agreement < MIN_MOVE_AGREEMENT:
        raise SystemExit(f"only {agreement:.1%} of moves match the trajectory: the action order is not MOVES")
    tiles_share = tile_ok / tile_n if tile_n else 0.0
    if tiles_share < MIN_TILE_AGREEMENT:
        raise SystemExit(f"only {tiles_share:.1%} of frames show the map crop in their tile block: layout or alignment "
                         f"is not what this script assumes")
    decoded = {name: {h: steps[f"{name}_d_{h}"] for h in horizons} for name in targets}
    print(f"{len(steps['t'])} steps; moves match the trajectory in {agreement:.1%}, frames the map in "
          f"{tiles_share:.2%}; mismatch {steps['mismatch'].mean():.1%}, map view unchanged "
          f"{(~steps['view_changed']).mean():.1%}, observed tiles unchanged {(~steps['obs_view_changed']).mean():.1%}, "
          f"other entity in view {steps['obs_other'].mean():.1%}, blocked {int(steps['blocked'].sum())}")

    out = analyse(steps, decoded, targets, horizons, rng, args.boot, args.perms)
    out["move_agreement"] = agreement
    out["tile_agreement"] = tiles_share
    out.to_csv(args.out_csv, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
