"""Position edit: does the agent act on a false position, and for how long?

    position_edit.py <edit csv> [<edit csv> ...] [--draws 2000]

Rows come from collection/intervene.py --experiment edit --edit-target position: the decoded position is set 12 cells
away in a random direction (treated), once (--hold-steps 0, the release test) or re-installed for 16 steps (held),
against a write of the same size the read-out cannot see (placebo) and, for held edits, the held writing with the
agent's own true position (sham). The shift s = own - injected is the false displacement the agent is told about.

Two analyses, the ones behind the pilot results of 4-5 October:

  1. Release test, per follow step k and arm:
       * walk   - displacement after k steps along -s (moving back by the displacement it was told about), with an
                  interval from resampling episodes;
       * belief - how much of the false displacement the decoded position still holds at step k: decoded position
                  minus (decoded before + the agent's own displacement), along -s.
     Treated minus placebo is the effect; a single write that is believed and then forgotten moves the agent only
     while the belief lasts. The sham logs no shift, so both are undefined for it (reported as NaN): it controls
     for the held writing, which needs measures without a direction (3).
  2. Goal points, treated events: the immediate change of the move distribution (toward the injected and toward the
     agent's own remembered water, solved into a 2-D vector) regressed jointly on "against the shift", "toward the real
     water" and "toward <place> as seen from the false position" for each remembered place in the row. A correction
     in a position frame loads on the first; re-aiming at a goal from the false position loads on the third.
  3. Measures without a direction, per arm and as a difference from placebo with an episode interval: distance
     moved after 8, 16 and 32 steps, drinking and eating in the follow window, steps alive, and how much the move
     distribution changes at the edit (move_tv). Here the sham is the control it was built for: does writing the
     state every step change behaviour by itself?
"""
import argparse

import numpy as np
import pandas as pd

PLACES = ("centre", "explored", "spawn", "past8", "past16", "home")
STEPS = (1, 2, 4, 8, 12, 16, 24, 32)


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def episode_interval(values, episodes, rng, draws):
    keep = np.isfinite(values)
    values, episodes = values[keep], episodes[keep]
    unique, index = np.unique(episodes, return_inverse=True)
    sums, counts = np.bincount(index, values, len(unique)), np.bincount(index, minlength=len(unique))
    boot = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        boot.append((w @ sums) / (w @ counts))
    return values.mean(), *np.percentile(boot, [2.5, 97.5]), len(values)


def release(d, rng, draws):
    s = d[["own_dr", "own_dc"]].to_numpy(float) - d[["injected_dr", "injected_dc"]].to_numpy(float)
    u = unit(-s)
    before = d[["decoded_before_dr", "decoded_before_dc"]].to_numpy(float)
    rows = []
    for k in STEPS:
        if f"dr_{k}" not in d.columns:
            continue
        disp = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
        walk = (disp * u).sum(1)
        belief = np.full(len(d), np.nan)
        if f"decoded_{k}_dr" in d.columns:
            dec = d[[f"decoded_{k}_dr", f"decoded_{k}_dc"]].to_numpy(float)
            belief = ((dec - before - disp) * (-u)).sum(1)
        for arm in sorted(d.arm.unique()):
            m = (d.arm == arm).to_numpy()
            if not (np.linalg.norm(s[m], axis=1) > 0).all():
                # the sham re-installs the agent's own position, so it logs no shift and "against the shift" is
                # undefined; a zero would read as a result. Any other arm with a zero shift is a broken file.
                if arm != "sham" or (np.linalg.norm(s[m], axis=1) > 0).any():
                    raise SystemExit(f"arm {arm}: rows without a logged shift; movement against it is undefined")
                rows.append({"step": k, "arm": arm, "walk": np.nan, "walk_lo": np.nan, "walk_hi": np.nan,
                             "belief": np.nan, "n": int(m.sum())})
                continue
            w, lo, hi, n = episode_interval(walk[m], d.episode.to_numpy()[m], rng, draws)
            rows.append({"step": k, "arm": arm, "walk": w, "walk_lo": lo, "walk_hi": hi,
                         "belief": float(np.nanmean(belief[m])), "n": n})
    return pd.DataFrame(rows)


def direction_free(d, rng, draws):
    measures = {}
    for k in (8, 16, 32):
        if f"dr_{k}" in d.columns:
            measures[f"moved_{k}"] = np.linalg.norm(d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float), axis=1)
    for column in ("drank", "ate", "steps_alive", "move_tv"):
        if column in d.columns:
            measures[column] = d[column].to_numpy(float)
    if "placebo" not in set(d.arm):
        raise SystemExit("no placebo arm to compare with")
    episodes, rows = d.episode.to_numpy(), []
    for name, values in measures.items():
        for arm in sorted(d.arm.unique()):
            m = (d.arm == arm).to_numpy()
            mean = float(np.nanmean(values[m]))
            diff = lo = hi = np.nan
            if arm != "placebo":
                p = (d.arm == "placebo").to_numpy()
                keep = m | p
                v, e, a = values[keep], episodes[keep], m[keep]
                ok = np.isfinite(v)
                v, e, a = v[ok], e[ok], a[ok]
                unique, index = np.unique(e, return_inverse=True)
                sums = np.stack([np.bincount(index, v * a, len(unique)), np.bincount(index, v * ~a, len(unique))])
                counts = np.stack([np.bincount(index, a, len(unique)), np.bincount(index, ~a, len(unique))])
                diff = v[a].mean() - v[~a].mean()
                boot = []
                for _ in range(draws):
                    w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                    boot.append((sums[0] @ w) / (counts[0] @ w) - (sums[1] @ w) / (counts[1] @ w))
                lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"measure": name, "arm": arm, "mean": mean, "minus_placebo": diff, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def goal_points(d):
    need = {"move_toward_injected", "move_toward_own"}
    if not need <= set(d.columns):
        return None
    d = d[d.arm == "treated"]
    o = d[["own_dr", "own_dc"]].to_numpy(float)
    i = d[["injected_dr", "injected_dc"]].to_numpy(float)
    s = o - i
    basis = np.stack([unit(i), unit(o)], 1)
    ok = np.abs(np.linalg.det(basis)) > 0.2
    rhs = np.stack([d.move_toward_injected.to_numpy(float), d.move_toward_own.to_numpy(float)], 1)
    delta = np.full_like(o, np.nan)
    delta[ok] = np.linalg.solve(basis[ok], rhs[ok][:, :, None])[:, :, 0]
    preds = {"against the shift": unit(-s)}
    for place in PLACES:
        if f"{place}_dr" in d.columns:
            off = d[[f"{place}_dr", f"{place}_dc"]].to_numpy(float)
            preds[f"toward {place} from the false position"] = unit(off - s) - unit(off)
    preds["toward the real water"] = unit(o)
    names = list(preds)
    idx = np.flatnonzero(ok)
    X = np.concatenate([np.stack([preds[n][idx, 0] for n in names], 1), np.stack([preds[n][idx, 1] for n in names], 1)])
    y = np.concatenate([delta[idx, 0], delta[idx, 1]])
    good = np.isfinite(X).all(1) & np.isfinite(y)
    coef = np.linalg.lstsq(X[good], y[good], rcond=None)[0]
    res = y[good] - X[good] @ coef
    return pd.DataFrame({"predictor": names, "coefficient": coef}), 1 - res @ res / (y[good] @ y[good]), len(idx)


SHARD_STRIDE = 10 ** 7


def pooled(paths):
    """Shards of one run as one frame, episodes re-keyed per shard; refuses shards of different runs or designs."""
    parts = []
    for k, path in enumerate(paths):
        d = pd.read_csv(path)
        if d.episode.max() >= SHARD_STRIDE:
            raise SystemExit(f"{path}: episode numbers reach the shard stride")
        parts.append(d.assign(episode=d.episode + k * SHARD_STRIDE))
    for column in ("run", "ckp", "hold_steps"):
        if column in parts[0].columns:
            values = {tuple(sorted(map(str, p[column].dropna().unique()))) for p in parts}
            if len(values) > 1:
                raise SystemExit(f"shards differ in {column} ({sorted(values)}); they are not one run")
    return pd.concat(parts, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--pool", action="store_true", help="the files are shards of one run: analyse them together")
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 200)
    frames = [("pooled: " + ", ".join(args.csvs), pooled(args.csvs))] if args.pool else \
        [(path, pd.read_csv(path)) for path in args.csvs]
    for name, d in frames:
        if set(d.experiment) != {"edit"} or set(d.edit_target) != {"position"}:
            raise SystemExit(f"{name}: expected position-edit rows only")
        print(f"{name}: {d.arm.value_counts().to_dict()}")
        print(release(d, rng, args.draws).round(3).to_string(index=False))
        print("\nmeasures without a direction (difference from placebo, episode interval)")
        print(direction_free(d, rng, args.draws).round(3).to_string(index=False))
        got = goal_points(d)
        if got is not None:
            table, r2, n = got
            print(f"\ngoal points, treated, {n} events, joint R2 {r2:.3f}")
            print(table.round(3).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
