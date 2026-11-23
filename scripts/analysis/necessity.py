"""Is the variable's content necessary? Replace a graded share of it and look for a dose-response.

    necessity.py <fade csv> [<fade csv> ...] [--steps 4,8,16]

Rows come from collection/intervene.py --experiment fade: each event has a share `alpha` of what the read-out sees
replaced by the value of the average state, with alpha in 0, 0.25, 0.5, 0.75, 1, plus a "blind" arm that writes the
dose of alpha = 1 into a rank-matched subspace of the read-out's complement and so removes nothing.

Why a dose-response rather than erase-against-a-control. Every comparison we have tried between an edit and a control
perturbation founders on the same problem: matched whitened dose and matched rank do not give matched damage, because
different subspaces reach the policy differently. Here every arm writes along the same axes with the same machinery
and differs only in alpha, so the comparison is within one construction. Damage from writing would have to imitate a
monotone curve in alpha to explain a result, and it has no reason to.

Reported per follow step and need:

  * toward_own, drank, ate and arrived at each alpha;
  * the slope of each outcome on alpha, with an episode-bootstrap interval - this is the necessity claim;
  * the blind arm next to alpha = 1, which says how much of the alpha = 1 effect is the writing rather than the
    removal. A slope that survives with the blind arm sitting at alpha = 0 is the strong version.
"""
import argparse

import numpy as np
import pandas as pd

from rlmt_repro.replay_events import agreed

DRAWS = 2000
REACH = {"water": 1, "foliage": 0}  # an agent drinks from a 4-neighbour but has to stand on foliage to eat


CONTRASTED = ("blind", "scramble")   # arms off the alpha ladder, each reported against alpha = 0
# Remembered water usually lies back along the recent path, and the water and path read-outs share most of their
# directions (B: a one-tile water edit moves the decoded 8-step path offset by 0.6-1.1 tiles). Only where the two
# offsets point apart can a fade's effect on heading toward the water be told from an effect on the path.
ALIGNMENT_BINS = (("apart", 0.0, 0.5), ("partly aligned", 0.5, 0.9), ("collinear", 0.9, 1.0 + 1e-9))


def path_alignment(d):
    """|cos| between the remembered resource's offset (own) and the 8-step path offset (past8) per event; NaN where
    either is zero or missing."""
    for column in ("own_dr", "own_dc", "past8_dr", "past8_dc"):
        if column not in d.columns:
            raise SystemExit(f"no {column} column: the alignment split needs the event offsets")
    a = d[["own_dr", "own_dc"]].to_numpy(float); b = d[["past8_dr", "past8_dc"]].to_numpy(float)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, np.abs((a * b).sum(1)) / norm, np.nan)


def alpha_of(arm):
    """The share removed by a fade arm; NaN for the arms that are not on the ladder. Raises on an arm it does not
    know, so a new arm cannot fall silently into the slope."""
    arm = str(arm)
    if arm.startswith("fade_"):
        return int(arm.split("_")[1]) / 100
    if arm in CONTRASTED:
        return np.nan
    raise ValueError(f"unknown fade arm {arm!r}")


def contrast(values, arms, episodes, arm, reference, rng, draws=DRAWS):
    """Mean of `arm` minus mean of `reference`, with an interval from resampling episodes."""
    keep = ~np.isnan(values) & np.isin(arms, (arm, reference))
    values, arms, episodes = values[keep], arms[keep], episodes[keep]
    a, r = arms == arm, arms == reference
    if a.sum() < 50 or r.sum() < 50:
        return None
    unique, index = np.unique(episodes, return_inverse=True)
    sums = [_episode_sums(np.where(m, values, 0.0), index, len(unique)) for m in (a, r)]
    counts = [_episode_sums(m.astype(float), index, len(unique)) for m in (a, r)]
    w = np.vstack([np.ones(len(unique)),
                   *[np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                     for _ in range(draws)]]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = (w @ sums[0]) / (w @ counts[0]) - (w @ sums[1]) / (w @ counts[1])
    lo, hi = np.nanpercentile(diff[1:], [2.5, 97.5])
    return float(diff[0]), float(lo), float(hi), int(a.sum())


# Behaviours the scramble arm is a floor for: a rotated value still points somewhere, so it removes approach to the
# true target but not, e.g., how straight the agent walks (on the path fade, straightness gives "shares" of 4-11 because
# scramble barely changes it; 2026-10-06). The share is reported only for these.
SHARE_METRICS = {"water_fade": ("toward_own", "arrived", "drank"), "path_fade": ("forward",)}


def share_accounted(values, arms, episodes, rng, floor="scramble", draws=DRAWS):
    """The share of a behaviour the faded content accounts for (agreed 2026-10-04, results tree II.4):

        share = (y(alpha = 0) - y(alpha = 1)) / (y(alpha = 0) - y(floor)),

    the alpha = 1 effect over the gap between natural behaviour and a floor - by default the scramble arm, which keeps
    the content's size and machinery but destroys its correspondence with the world. 1 means removing the content takes
    the behaviour all the way down to the floor; 0 means removal changes nothing. All three means share each bootstrap
    draw of episodes. Refused (None) when the gap's interval includes zero: the ratio is then not defined."""
    names = ("fade_000", "fade_100", floor)
    keep = ~np.isnan(values) & np.isin(arms, names)
    values, arms, episodes = values[keep], arms[keep], episodes[keep]
    masks = [arms == n for n in names]
    if min(m.sum() for m in masks) < 50:
        return None
    unique, index = np.unique(episodes, return_inverse=True)
    sums = [_episode_sums(np.where(m, values, 0.0), index, len(unique)) for m in masks]
    counts = [_episode_sums(m.astype(float), index, len(unique)) for m in masks]
    w = np.vstack([np.ones(len(unique)),
                   *[np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                     for _ in range(draws)]]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m0, m1, mf = ((w @ s_) / (w @ c_) for s_, c_ in zip(sums, counts))
        gap = m0 - mf
        share = (m0 - m1) / gap
    glo, ghi = np.nanpercentile(gap[1:], [2.5, 97.5])
    if glo <= 0 <= ghi:
        return None
    lo, hi = np.nanpercentile(share[1:], [2.5, 97.5])
    return float(share[0]), float(lo), float(hi), int(masks[1].sum())


def outcomes(d, k, resource):
    """Per-event outcomes at follow step k: heading, arrival at the remembered cell, and consumption."""
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    step = d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    norm_own = np.linalg.norm(own, axis=1, keepdims=True)
    unit = np.divide(own, norm_own, out=np.zeros_like(own), where=norm_own > 0)
    norm = np.linalg.norm(step, axis=1)
    toward = np.where(norm > 0, (step * unit).sum(1) / np.where(norm > 0, norm, 1), 0.0)
    # Manhattan, as NMMO harvests: water from one of its four neighbours, foliage standing on it (until 2026-10-04
    # this was Chebyshev, which counted a diagonal neighbour of water as arrived). Tiles are whole numbers; float
    # error must not decide an arrival.
    remaining = np.abs(own - step).sum(1) - 1e-9
    dead = np.isnan(step).any(1)
    out = {"toward_own": np.where(dead, np.nan, toward),
           "arrived": np.where(dead, np.nan, (remaining <= REACH[resource]).astype(float)),
           "drank": d.drank.to_numpy(float), "ate": d.ate.to_numpy(float)}
    return out


def reached(d, k, resource):
    """1 where the agent has stood within reach of the remembered cell (Manhattan, as outcomes) at any follow step up to
    k: first passage, so an agent that arrives, drinks and walks on still counts, and one whose life ends after
    arriving does too; 0 where it never arrives within k steps or dies before (as prereturn.reached, Fig. 4b, d;
    18 Oct, for the main-water fade of Fig. 3c)."""
    cols = [c for j in range(1, k + 1) for c in (f"dr_{j}", f"dc_{j}")]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise SystemExit(f"no per-step displacements {missing[:2]}...: cannot place the agent up to step {k}")
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    got = np.zeros(len(d), dtype=bool)
    for j in range(1, k + 1):
        step = d[[f"dr_{j}", f"dc_{j}"]].to_numpy(float)
        remaining = np.abs(own - step).sum(1) - 1e-9
        got |= ~np.isnan(step).any(1) & (remaining <= REACH[resource])
    return got.astype(float)


def _episode_sums(values, index, episodes):
    out = np.zeros(episodes)
    np.add.at(out, index, values)
    return out


def slope(values, alpha, episodes, rng, draws=DRAWS):
    """Least-squares slope of an outcome on alpha, with an episode-bootstrap interval."""
    keep = ~np.isnan(values) & ~np.isnan(alpha)
    values, alpha, episodes = values[keep], alpha[keep], episodes[keep]
    if len(values) < 50 or np.ptp(alpha) == 0:
        return None
    unique, index = np.unique(episodes, return_inverse=True)
    n = _episode_sums(np.ones_like(values), index, len(unique))
    sx, sy = _episode_sums(alpha, index, len(unique)), _episode_sums(values, index, len(unique))
    sxx, sxy = _episode_sums(alpha * alpha, index, len(unique)), _episode_sums(alpha * values, index, len(unique))
    w = np.vstack([np.ones(len(unique)),
                   *[np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                     for _ in range(draws)]]).astype(float)
    n_, x_, y_, xx_, xy_ = (w @ v for v in (n, sx, sy, sxx, sxy))
    var = n_ * xx_ - x_ * x_
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(var > 0, (n_ * xy_ - x_ * y_) / var, np.nan)
    lo, hi = np.nanpercentile(beta[1:], [2.5, 97.5])
    return float(beta[0]), float(lo), float(hi), int(len(values))


def removed(d):
    """How much of the agent's own remembered offset the write replaced, along the direction it originally pointed.

    "Removed" is a convenient name and a slightly wrong one. Nothing is erased: a two-dimensional read-out always
    decodes *some* direction, and alpha = 1 installs the average state's value, which is one fixed vector for every
    agent - the read-out still says something informative, it just says the same thing to everyone, and the agent
    follows it. What the dose-response shows is that the agent-specific *content* is required for the
    agent-specific behaviour, with the blind arm holding the writing fixed. That is necessity of the content, not
    ablation, and the paper should say so. The scramble arm is the clean version: a per-event random rotation
    leaves alignment with the true cell at a null of zero instead of a geometric constant.

    alpha is not a dose. Delivery saturates - on Structured Big the decoded offset falls 5.4 -> 3.3 and alpha = 0.75
    and alpha = 1 remove the same amount - so a slope on alpha compresses the top of the range. This is the amount
    actually taken out: the original length minus what survives along the original direction, in read-out units.
    """
    before = d[["decoded_before_dr", "decoded_before_dc"]].to_numpy(float)
    after = d[["decoded_after_dr", "decoded_after_dc"]].to_numpy(float)
    length = np.linalg.norm(before, axis=1)
    unit = np.divide(before, length[:, None], out=np.zeros_like(before), where=length[:, None] > 0)
    kept = (after * unit).sum(1)
    return np.where(length > 0, length - kept, np.nan)


def written(d):
    """The whitened length of the write itself, which is what a damage explanation would scale with."""
    return d.edit_whitened.to_numpy(float)


def _episode_blocks(x, y, index, episodes):
    """Per-episode X'X and X'y for the design [1, x1, x2], so a bootstrap is a weighted sum over episodes."""
    cols = [np.ones(len(y)), *x]
    xtx = np.zeros((episodes, len(cols), len(cols)))
    xty = np.zeros((episodes, len(cols)))
    for a in range(len(cols)):
        np.add.at(xty[:, a], index, cols[a] * y)
        for b in range(len(cols)):
            np.add.at(xtx[:, a, b], index, cols[a] * cols[b])
    return xtx, xty


def partial_slopes(values, predictors, episodes, rng, draws=DRAWS):
    """Coefficients of `values` on two predictors at once, with an episode-bootstrap interval.

    Across the fade arms the amount removed and the length of the write rise together, so neither alone separates
    "the memory was needed" from "writing hurts". The blind arm breaks that collinearity - it writes the alpha = 1
    dose and removes nothing - so fitting both together identifies each. The coefficient on removal, holding the
    write fixed, is the necessity claim; the coefficient on the write is the damage it has to survive.
    """
    keep = ~np.isnan(values)
    for p in predictors:
        keep &= ~np.isnan(p)
    values, episodes = values[keep], episodes[keep]
    predictors = [p[keep] for p in predictors]
    if len(values) < 50 or any(np.ptp(p) == 0 for p in predictors):
        return None
    unique, index = np.unique(episodes, return_inverse=True)
    xtx, xty = _episode_blocks(predictors, values, index, len(unique))
    w = np.vstack([np.ones(len(unique)),
                   *[np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                     for _ in range(draws)]]).astype(float)
    beta = np.full((len(w), len(predictors)), np.nan)
    for i, weights in enumerate(w):
        a, b = np.tensordot(weights, xtx, 1), weights @ xty
        try:
            beta[i] = np.linalg.solve(a, b)[1:]
        except np.linalg.LinAlgError:
            pass
    out = []
    for j in range(len(predictors)):
        lo, hi = np.nanpercentile(beta[1:, j], [2.5, 97.5])
        out.append((float(beta[0, j]), float(lo), float(hi), int(len(values))))
    return out


def summarise(d, steps, rng, path):
    if set(d.experiment) != {"fade"}:
        raise SystemExit(f"{path}: expected fade rows only")
    if "resource" not in d.columns:
        raise SystemExit(f"{path}: no resource column; this csv predates it and cannot say what was faded")
    resource = d.resource.iloc[0]
    if resource not in REACH:
        raise SystemExit(f"{path}: unknown resource {resource!r}")
    run = d.run.iloc[0].replace("pilot_", "").replace("_s1", "")
    alpha = np.array([alpha_of(a) for a in d.arm])
    rows = []
    for need, part in d.groupby("need"):
        mask = (d.need == need).to_numpy()
        for k in steps:
            got = outcomes(part, k, resource)
            for name, values in got.items():
                for arm, sub in part.groupby("arm"):
                    v = values[(part.arm == arm).to_numpy()]
                    v = v[~np.isnan(v)]
                    if len(v):
                        rows.append({"run": run, "resource": resource, "need": need, "step": k, "metric": name,
                                     "arm": arm, "alpha": alpha_of(arm), "value": float(v.mean()),
                                     "ci_low": np.nan, "ci_high": np.nan, "events": len(v)})
                fit = slope(values, alpha[mask], part.episode.to_numpy(), rng)
                if fit is not None:
                    point, lo, hi, n = fit
                    rows.append({"run": run, "resource": resource, "need": need, "step": k, "metric": name,
                                 "arm": "slope on alpha", "alpha": np.nan, "value": point,
                                 "ci_low": lo, "ci_high": hi, "events": n})
                arms = part.arm.to_numpy()
                for other in CONTRASTED:
                    fit = contrast(values, arms, part.episode.to_numpy(), other, "fade_000", rng)
                    if fit is not None:
                        point, lo, hi, n = fit
                        rows.append({"run": run, "resource": resource, "need": need, "step": k, "metric": name,
                                     "arm": f"{other} - fade_000", "alpha": np.nan, "value": point,
                                     "ci_low": lo, "ci_high": hi, "events": n})
                fit = (share_accounted(values, arms, part.episode.to_numpy(), rng)
                       if name in SHARE_METRICS["water_fade"] else None)
                if fit is not None:
                    point, lo, hi, n = fit
                    rows.append({"run": run, "resource": resource, "need": need, "step": k, "metric": name,
                                 "arm": "share accounted (scramble floor)", "alpha": np.nan, "value": point,
                                 "ci_low": lo, "ci_high": hi, "events": n})
                # The fit that separates the two: the ladder and blind on how much was actually removed and how hard
                # the write was. Blind writes the full dose and removes nothing, so the two come apart. Scramble is
                # left out: it rotates rather than removes, and "removed along the original direction" would count
                # a rotation as up to twice the length taken away.
                ladder = (arms != "scramble")
                both = partial_slopes(np.where(ladder, values, np.nan), [removed(part), written(part)],
                                      part.episode.to_numpy(), rng)
                if both is not None:
                    for label, (point, lo, hi, n) in zip(("slope on removed", "slope on written"), both):
                        rows.append({"run": run, "resource": resource, "need": need, "step": k, "metric": name,
                                     "arm": label, "alpha": np.nan, "value": point,
                                     "ci_low": lo, "ci_high": hi, "events": n})
    return rows


SHARD_STRIDE = 10 ** 7
ENDED_HOLDS = ("keep", "drop")


def ended_holds(d, mode, name):
    """Events whose hold ended because a held step would have exceeded the dose cap (intervene.py, hold_ended_at):
    the share per arm, and the frame with them kept or dropped. Arm-dependent, so results are read both ways."""
    if mode not in ENDED_HOLDS:
        raise ValueError(f"--ended-holds must be one of {ENDED_HOLDS}, got {mode!r}")
    if "hold_ended_at" not in d.columns:
        raise SystemExit(f"{name}: no hold_ended_at column; this csv predates the dose rule of 2026-10-04")
    ended = d.hold_ended_at.notna() & (d.hold_ended_at.astype(str) != "")
    share = ended.groupby(d.arm).mean().rename("ended_hold_share")
    return (d if mode == "keep" else d[~ended]), share


SHADOW_DRIFT = ("keep", "drop")
SHADOW_TOLERANCE = 1e-3     # collection/intervene.py SHADOW_TOLERANCE
SHADOW_FLAG_LIMIT = 0.05    # collection/intervene.py SHADOW_FLAG_LIMIT


def shadow_drift(d, mode, name):
    """Events whose unedited arm drifted from its shadow by more than the tolerance (intervene.py records the largest
    gap of every alpha = 0 / sigma = 0 event since 2026-10-07; rounding amplified along an unstable unit, about one
    event in 500 on B seed 2). Prints the count per arm; refuses when more than SHADOW_FLAG_LIMIT of the measured
    events are flagged, which a shadow running the wrong arithmetic would produce; with flagged events, the caller
    must say whether to keep or drop them. Only unedited arms can be measured, so read the results both ways."""
    if "shadow_gap_max" not in d.columns:
        print(f"{name}: no shadow_gap_max column (collected before 2026-10-07; drift then stopped the run)")
        return d
    gap = pd.to_numeric(d.shadow_gap_max, errors="coerce")
    measured, flagged = gap.notna(), gap > SHADOW_TOLERANCE
    counts = pd.DataFrame({"measured": measured.groupby(d.arm).sum(), "flagged": flagged.groupby(d.arm).sum()})
    print(f"{name}: unedited events drifting more than {SHADOW_TOLERANCE:g} from the shadow\n"
          f"{counts[counts.measured > 0].to_string()}\n")
    if measured.sum() and flagged.sum() / measured.sum() > SHADOW_FLAG_LIMIT:
        raise SystemExit(f"{name}: {flagged.sum()} of {measured.sum()} unedited events drift from their shadow - "
                         "more than rare rounding growth; the shadow does not run the network's arithmetic")
    if not flagged.any():
        return d
    if mode not in SHADOW_DRIFT:
        raise SystemExit(f"{name}: {flagged.sum()} events drift from their shadow; pass --shadow-drift keep or drop")
    return d if mode == "keep" else d[~flagged]


def pooled_runs(paths, agreed_only=True):
    """One frame per run, with every shard of that run pooled; of a replayed run only the events whose replay agreed
    with the unintervened run up to them (replay_events.agreed; 23 Nov 2026), unless agreed_only is False.

    Long runs are split into shards with their own collection seed, so one bad step no longer costs a day. Each
    shard numbers its episodes from 0, so episodes are re-keyed by shard before the bootstrap resamples them; and
    shards are only pooled when they ran the same experiment the same way.
    """
    frames = {}
    for shard, path in enumerate(paths):
        d = pd.read_csv(path)
        if d.episode.max() >= SHARD_STRIDE:
            raise SystemExit(f"{path}: episode numbers reach {d.episode.max()}, beyond the shard stride")
        frames.setdefault(d.run.iloc[0], []).append(d.assign(episode=d.episode + shard * SHARD_STRIDE, shard=path))
    out = []
    for run, parts in frames.items():
        for column in ("ckp", "experiment", "edit_target", "fade_hold", "resource", "need"):
            values = {tuple(sorted(map(str, p[column].dropna().unique()))) for p in parts if column in p.columns}
            if len(values) > 1:
                raise SystemExit(f"{run}: shards differ in {column} ({sorted(values)}); they are not one run")
        name, d = run if len(parts) > 1 else parts[0].shard.iloc[0], pd.concat(parts, ignore_index=True)
        out.append((name, agreed(d, name) if agreed_only else d))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--ended-holds", choices=ENDED_HOLDS, required=True,
                    help="keep or drop events whose hold was ended by the dose cap")
    ap.add_argument("--shadow-drift", choices=SHADOW_DRIFT, default=None,
                    help="keep or drop events whose unedited arm drifted from its shadow; required when there are any")
    ap.add_argument("--compact", type=int, default=None, metavar="STEP",
                    help="one line per run at this follow step instead of the full table")
    ap.add_argument("--split-alignment", action="store_true",
                    help="report every result separately by how aligned the remembered resource is with the 8-step "
                         "path offset (|cos| < 0.5, 0.5-0.9, >= 0.9)")
    args = ap.parse_args(argv)
    steps = [int(s) for s in args.steps.split(",") if s]
    rng = np.random.default_rng(0)
    frames = []
    for name, d in pooled_runs(args.csvs):
        d, share = ended_holds(d, args.ended_holds, name)
        print(f"{name}: share of events whose hold ended at the dose cap, by arm\n{share.round(4).to_string()}\n")
        d = shadow_drift(d, args.shadow_drift, name)
        if not args.split_alignment:
            frames.append(pd.DataFrame(summarise(d, steps, rng, name)).assign(file=name))
            continue
        align = path_alignment(d)
        print(f"{name}: events with a defined alignment {np.isfinite(align).sum()} of {len(d)}")
        for label, lo, hi in ALIGNMENT_BINS:
            part = d[(align >= lo) & (align < hi)]
            print(f"  {label} (|cos| {lo}-{min(hi, 1.0):g}): {len(part)} events, "
                  f"{part.episode.nunique()} episodes")
            if len(part):
                frames.append(pd.DataFrame(summarise(part, steps, rng, name)).assign(file=name, alignment=label))
    out = pd.concat(frames)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 800)
    if args.compact is not None:
        compact(out, args.compact)
        return
    print(out.round(3).to_string(index=False))


def compact(out, k):
    """One line per run (and need, and alignment if split) at follow step k: drinking and heading toward the remembered
    target at alpha 0 and 1, their slope on alpha, scramble against alpha 0, and the share accounted for."""
    o = out[out.step == k]
    if o.empty:
        raise SystemExit(f"no rows at step {k}; pass a step that is in --steps")
    keys = ["file", "need"] + (["alignment"] if "alignment" in o.columns else [])
    cell = lambda r: (f"{r.value:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if r.ci_low == r.ci_low
                      else f"{r.value:.3f}")
    o = o.assign(cell=o.apply(cell, axis=1))
    for metric in ("drank", "toward_own"):
        t = o[(o.metric == metric) & o.arm.isin(["fade_000", "fade_100", "slope on alpha", "scramble - fade_000",
                                                  "share accounted (scramble floor)"])]
        print(f"\n== {metric}, step {k}")
        cols = ["fade_000", "fade_100", "slope on alpha", "scramble - fade_000", "share accounted (scramble floor)"]
        # a share refused for this metric (gap to the floor includes zero) shows as NaN, not as a missing column
        print(t.pivot_table(index=keys, columns="arm", values="cell", aggfunc="first").reindex(columns=cols).to_string())


if __name__ == "__main__":
    main()
