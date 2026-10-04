"""Does an intervention change what the policy would do? Measured exactly, on recorded states, with no rollout.

The action head is a single linear map from the LSTM output h to five move logits (North, South, East, West, Stay),
so for an edit written to h the effect on the move distribution is arithmetic: no simulator, no episode variance,
no behavioural readout as coarse as a displacement over eight steps. That makes it the cheapest and by far the most
sensitive test of whether an intervention reaches the policy at all, and it runs on thousands of recorded states in
seconds.

Reported per target and steering route, against the matched placebo (a random edit of the same length in standard
deviations of the data) and, for erasure, against a random subspace of the same rank:

  * ``kl``        - KL(after || before) of the move distribution, how much the policy changes its mind at all;
  * ``toward``    - change in the probability mass on the moves pointing along the *installed* direction minus the
                    mass on those pointing along the agent's true one, which is what steering is supposed to do;
  * ``argmax``    - share of states whose most likely move changes.

The same decoding question is asked of the **critic's** read path as well as the move head's. That is the positive
control the battery needs: the reward is 0.01 * change in hit points with -1 on death, so the value of a state is
dominated by how close the agent is to dying, and the critic therefore *must* read hp, food and water. If the
method cannot find body state in the value read path, it has no power and its negatives mean nothing. Passability
is not usable as a control, incidentally, because the environment masks illegal moves for the policy.

An intervention that leaves ``kl`` at the placebo level never reached the policy, whatever the behaviour showed.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

import yaml

from .episode_data import VIEW_RADIUS, body_targets, load_records
from .memory_probes import MOVE_HEAD, N_MOVES, WATER
from .episode_probes import code_version, splits_of
from .linear_readout import (counterfactual, fit_ridge, mean_difference, state_covariance, steer, targets_of,
                             whitened_axes)
from ..collection.intervene import MOVES, erase_projector, random_edit, random_projector

ROUTES = ("whitened", "dim", "pinv")
# What to install in the decoded offset. Rotating asks whether the policy follows a false direction; scaling keeps
# the direction and changes only the magnitude, which is the test that separates "the policy does not use this
# direction" from "the read-out's sign convention is not the policy's": under use, amplifying must push the move
# distribution further along the decoded direction and shrinking must pull it back, monotonically.
SCALES = {"rotate90": None, "reverse": -1.0, "amplify2": 2.0, "amplify4": 4.0, "shrink": 0.5}
FIELDS = ["run", "ckp", "input", "target", "route", "manipulation", "arm", "stratum", "metric", "value", "ci_low",
          "ci_high", "n", "split_seed", "code_version", "timestamp"]
BOOTSTRAP_DRAWS = 400
# The two resources are reached differently (nmmo/systems/skill.py): water by `harvest_adjacent`, so an agent one
# cell away is already drinking and cannot step onto an impassable tile; foliage by `harvest`, standing on it, after
# which it depletes to scrub and the agent moves on. So "approach" stops being the right policy at distance 1 for
# water but only at distance 0 for foliage. `nearest_targets` already drops every record with that material in the
# 3x3 view, which excludes both arrival cases, so this stratum is expected to be redundant - it is reported to
# check that, not because the confound is thought to be live.
FAR = 2


def positive_controls(records):
    """Targets the policy provably uses, so a negative result elsewhere can be believed.

    Without these the whole battery is uninterpretable: a method that cannot detect a quantity the agent
    demonstrably acts on says nothing when it fails to detect one we are asking about.

      * ``ctrl_move_taken`` - the move the agent actually made, one-hot. The move logits *are* the action
        distribution, so this must be near-perfectly recoverable from the move subspace. It checks the plumbing.
      * ``ctrl_water_in_view`` - whether water lies in the 3x3 window the agent can see. Kept for the record, but
        it is **not** a usable control: the environment masks illegal moves, so the policy is handed passability
        and need not encode it, and pooling the window into a scalar discards the direction the move head works in.
      * ``ctrl_steps_remaining`` - how many ticks the agent has left to live, from its own trajectory. This is the
        control the critic must pass: the reward is 0.01 * change in hit points with -1 on death, so a state's
        value is dominated by how soon the agent dies. It is guaranteed by the reward structure rather than by our
        assumptions, it is not tautological, and unlike everything else here it has exact ground truth.
    """
    out = {}
    n = len(records.meta["row"])
    if records.actions is not None:
        moves = np.zeros((n, N_MOVES), dtype=np.float64)
        ok = np.zeros(n, dtype=bool)
        for i in range(n):
            life = (int(records.meta["episode"][i]), int(records.meta["agent"][i]))
            age, taken = int(records.meta["age"][i]), records.actions.get(life)
            if taken is not None and age < len(taken):
                moves[i, int(taken[age, MOVE_HEAD])] = 1.0
                ok[i] = True
        out["ctrl_move_taken"] = (moves, ok, "control")

    remaining = np.zeros((n, 1), dtype=np.float64)
    for i in range(n):
        life = (int(records.meta["episode"][i]), int(records.meta["agent"][i]))
        remaining[i, 0] = len(records.trajectories[life]) - 1 - int(records.meta["age"][i])
    out["ctrl_steps_remaining"] = (remaining, np.ones(n, bool), "control")

    seen = np.zeros((n, 1), dtype=np.float64)
    for i in range(n):
        e = int(records.meta["episode"][i])
        r, c = int(records.meta["row"][i]), int(records.meta["col"][i])
        window = records.tiles[e][max(r - VIEW_RADIUS, 0):r + VIEW_RADIUS + 1,
                                  max(c - VIEW_RADIUS, 0):c + VIEW_RADIUS + 1]
        seen[i, 0] = float((window == WATER).any())
    out["ctrl_water_in_view"] = (seen, np.ones(n, bool), "control")
    return out


def move_head(checkpoint):
    """Weights and bias of the linear layers that read the hidden state: the move logits and the critic's value."""
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = loaded.state_dict() if hasattr(loaded, "state_dict") else loaded
    grab = lambda suffix: next(v.numpy().astype(np.float64) for k, v in state.items() if k.endswith(suffix))
    return grab("move.weight"), grab("move.bias"), grab("value_head.weight"), grab("value_head.bias")


def intended_direction(p):
    """The direction the policy means to go: its move distribution read as a vector.

    This asks the question without writing anything at all. The move distribution is the policy's own output, so
    its alignment with each candidate quantity measures what the agent is steering by, free of the environment
    noise that makes a displacement over eight steps such a blunt readout - and free of the read-versus-write
    ambiguity that makes an edit along a probe direction hard to interpret.
    """
    return p @ MOVES


def move_mask(records, index):
    """Which of the five moves the environment allows, per record.

    The policy's move logits are masked before the softmax (`ActionDecoder.forward` fills illegal directions with
    -1e9 from `action_targets["Move"]["Direction"]`), so a distribution taken over the raw logits is not the one the
    agent acts on: it spreads mass over moves that cannot happen. Water and stone are impassable in NMMO, so the
    mask is reconstructed from the map - an approximation in that it ignores occupancy by another agent.
    """
    import nmmo.lib.material as material

    habitable = {m.index for m in material.Habitable.materials}
    mask = np.ones((len(index), N_MOVES), dtype=bool)
    for k, i in enumerate(index):
        e = int(records.meta["episode"][i])
        r, c = int(records.meta["row"][i]), int(records.meta["col"][i])
        tiles = records.tiles[e]
        for j, (dr, dc) in enumerate(MOVES[:4]):
            rr, cc = int(r + dr), int(c + dc)
            mask[k, j] = (0 <= rr < tiles.shape[0] and 0 <= cc < tiles.shape[1]
                          and int(tiles[rr, cc]) in habitable)
    return mask


def distribution(h, weight, bias, mask=None):
    logits = h @ weight.T + bias
    if mask is not None:
        logits = np.where(mask, logits, -1e9)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def unit(v):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 0)


def mass_toward(p, direction):
    """Probability mass on moves pointing along `direction`, weighting each move by how well it aligns."""
    return (p * np.clip(unit(direction) @ MOVES.T, 0, None)).sum(1)


def per_state_effects(before, after, installed, own):
    """Per-state KL, mass moved along the installed direction, that shift net of the true one, and argmax change."""
    kl = (after * np.log(np.clip(after, 1e-12, None) / np.clip(before, 1e-12, None))).sum(1)
    along = mass_toward(after, installed) - mass_toward(before, installed)
    toward = along - (mass_toward(after, own) - mass_toward(before, own))
    return {"kl": kl, "along": along, "toward": toward, "argmax": (after.argmax(1) != before.argmax(1)).astype(float)}


class EpisodeBootstrap:
    """95 % intervals that resample *episodes*: states recorded in one episode share a map, a population and a
    moment, so treating them as independent would make every interval too narrow. One weight matrix per state set is
    drawn once and reused for every metric, arm and stratum, so the intervals are cheap and mutually consistent."""

    def __init__(self, episodes, rng, draws=BOOTSTRAP_DRAWS):
        unique, self.index = np.unique(episodes, return_inverse=True)
        self.k = len(unique)
        self.weights = np.stack([np.bincount(rng.integers(0, self.k, self.k), minlength=self.k)
                                 for _ in range(draws)]).astype(float)

    def _sums(self, values, keep):
        return (np.bincount(self.index, weights=np.where(keep, values, 0.0), minlength=self.k),
                np.bincount(self.index, weights=keep.astype(float), minlength=self.k))

    def interval(self, values, keep):
        sums, counts = self._sums(values, keep)
        den = self.weights @ counts
        means = np.divide(self.weights @ sums, den, out=np.full(len(den), np.nan), where=den > 0)
        lo, hi = np.nanpercentile(means, [2.5, 97.5])
        return float(lo), float(hi)

    def ratio(self, numerator, denominator, keep):
        """Point estimate and interval of mean(numerator) / mean(denominator) over the same states."""
        num, _ = self._sums(numerator, keep)
        den, _ = self._sums(denominator, keep)
        b = self.weights @ den
        draws = np.divide(self.weights @ num, b, out=np.full(len(b), np.nan), where=b > 0)
        point = float(numerator[keep].sum() / denominator[keep].sum()) if denominator[keep].sum() > 0 else np.nan
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        return point, float(lo), float(hi)


def effects(before, after, installed, own):
    """Means over states of per_state_effects."""
    return {k: float(v.mean()) for k, v in per_state_effects(before, after, installed, own).items()}



def subspace_r2(x, y, sub, basis):
    """Test R^2 of a ridge read-out fitted on the state projected onto the orthonormalised row space of `basis`.

    Only the subspace a head reads is meaningful; its row norms and conditioning are not, and leaving them in makes
    the ridge penalty act in the projection's own coordinates, so the score would depend on the scaling of W rather
    than on its span.
    """
    projected = x @ np.linalg.qr(basis.T)[0]
    w, b, _ = fit_ridge(projected, y, sub)
    return r2(projected[sub["test"]] @ w + b, y[sub["test"]], y[sub["train"]])


def gaussian_null(x, y, sub, shape, rng, draws):
    return np.array([subspace_r2(x, y, sub, rng.standard_normal(shape)) for _ in range(draws)])


def action_subspace_decoding(x, y, sub, weight, rng, draws=400):
    """How well the target decodes from what a downstream head actually sees.

    The move logits are W h, so at a single step the agent's action depends on the 64-dimensional state only through
    that five-dimensional projection. Fitting the same read-out on W h asks not "does the policy use the direction we
    chose" but "of what the policy reads, how much is this quantity", against random projections of the same rank.
    The head is reported both as a z-score and as its empirical percentile in the null, since the null need not be
    normal.
    """
    w, b, _ = fit_ridge(x, y, sub)
    full = r2(x[sub["test"]] @ w + b, y[sub["test"]], y[sub["train"]])
    null = gaussian_null(x, y, sub, weight.shape, rng, draws)
    action = subspace_r2(x, y, sub, weight)
    z = float((action - null.mean()) / null.std()) if null.std() > 0 else np.nan
    return full, action, float(np.median(null)), float(np.percentile(null, 95)), z, float((null < action).mean())


INITS = ("gaussian", "torch_uniform", "orthogonal")


def fresh_head(shape, init, rng):
    """A newly initialised read-out head. The untrained checkpoints use PyTorch's nn.Linear default, which is
    U(-1/sqrt(fan_in), 1/sqrt(fan_in)) - not rotation-invariant, unlike the Gaussian null."""
    if init == "gaussian":
        return rng.standard_normal(shape)
    if init == "torch_uniform":
        bound = 1.0 / np.sqrt(shape[1])
        return rng.uniform(-bound, bound, size=shape)
    if init == "orthogonal":
        q, _ = np.linalg.qr(rng.standard_normal((shape[1], shape[0])))
        return q.T
    raise ValueError(f"unknown init {init!r}")


def head_calibration(x, y, sub, shape, rng, n_heads, draws=400):
    """z of many freshly initialised heads against the Gaussian null, per initialisation scheme.

    One untrained checkpoint scored z = 2.4 to 3.5 on the spatial targets even with orthonormal bases. Two
    explanations predict different things here. If it was one lucky draw, fresh heads of every init give z with
    mean about 0 and spread about 1. If the null is mis-specified - a Gaussian null is rotation-invariant, PyTorch's
    uniform init is not, and the LSTM's elementwise nonlinearities give individual units a privileged role - then
    uniform heads sit systematically above the null while Gaussian ones do not, and the null must be drawn from the
    init the network actually uses.
    """
    null = gaussian_null(x, y, sub, shape, rng, draws)
    mu, sd = null.mean(), null.std()
    return {init: np.array([(subspace_r2(x, y, sub, fresh_head(shape, init, rng)) - mu) / sd
                            for _ in range(n_heads)]) for init in INITS}


def real_difference_edit(delta, x_train, cov, rng, chol=None):
    """A placebo built from the data instead of from a Gaussian: the difference between two real states, rescaled
    to the treated edit's whitened length.

    Drawing the placebo as L g matches the *second-order* statistics of the states, which is not the same as being
    a step the data actually contains - h = o * tanh(c) is bounded in (-1, 1) per unit, and a Gaussian direction
    happily leaves that box. A difference of two real states cannot: it is by construction a displacement the
    distribution realises.
    """
    lengths = mahalanobis_rows(delta, cov)
    i, j = rng.integers(0, len(x_train), size=(2, len(delta)))
    diff = x_train[i] - x_train[j]
    scale = mahalanobis_rows(diff, cov)
    out = diff * np.divide(lengths, scale, out=np.zeros_like(scale), where=scale > 0)[:, None]
    _ = chol
    return out


def mahalanobis_rows(delta, cov):
    """Whitened length of each row."""
    return np.sqrt(np.maximum((delta * np.linalg.solve(cov, delta.T).T).sum(1), 0.0))


def manifold_stats(edited, reference, cov, rng, k=10, sample=1500):
    """How far a set of edited states sits outside the distribution the policy was trained on.

    Three checks, none of which needs a density model:
      * ``outside_box`` - the share of coordinates with |h| >= 1. The LSTM output is o * tanh(c) with o in (0, 1),
        so a real state can never leave that box; any edited coordinate that does is off-manifold with certainty.
      * ``neighbour_ratio`` - the distance to the k-th nearest real state, in whitened units, divided by the same
        statistic for real states. One means the edits sit among the data as tightly as the data sits among itself.
      * ``max_abs`` - the largest coordinate reached, which says how far past the box the worst edit goes.
    """
    idx = rng.choice(len(reference), size=min(sample, len(reference)), replace=False)
    ref = reference[idx]
    root = np.linalg.cholesky(np.linalg.inv(cov))
    white = lambda a: a @ root

    def knn(a, b, self_match):
        d = np.linalg.norm(white(a)[:, None, :] - white(b)[None, :, :], axis=2)
        d = np.sort(d, axis=1)
        return float(np.median(d[:, k if self_match else k - 1]))

    take = rng.choice(len(edited), size=min(sample, len(edited)), replace=False)
    baseline = knn(ref, ref, True)
    return {"outside_box": float((np.abs(edited) >= 1.0).mean()),
            "max_abs": float(np.abs(edited).max()),
            "neighbour_ratio": knn(edited[take], ref, False) / baseline if baseline > 0 else np.nan}


LOW, HIGH = 40.0, 70.0  # the need thresholds used by the intervention hook
MIN_STRATUM = 50


def interchange(x, y, index, projector, rng, opposite=True):
    """Replace a state's component in the read-out subspace with a *real* donor state's, instead of writing a
    synthesised value into it.

    Every value installed is one the distribution actually produces. That does **not** make the result exactly
    realisable - c - P (c - c_donor) mixes two in-box states through an oblique projector, and the mix can still
    overshoot |h| < 1 - but it overshoots far less than a synthesised edit does, and the installed *value* is real
    rather than invented. The box violation is measured rather than assumed, next to the synthetic arms.

    Donors are drawn with the opposite target direction (treated) or a similar one (placebo), matched on the
    distance to the target so the two arms differ in direction and not in how large a change they make.
    """
    unit_y = unit(y[index])
    bins = np.digitize(np.abs(y[index]).max(1), [3, 6, 11, 21])
    donor = np.full(len(index), -1)
    for b in np.unique(bins):
        here = np.flatnonzero(bins == b)
        if len(here) < 2:
            continue
        cos = unit_y[here] @ unit_y[here].T
        np.fill_diagonal(cos, np.nan)
        pick = np.nanargmin(cos, axis=1) if opposite else np.nanargmax(cos, axis=1)
        donor[here] = here[pick]
    ok = donor >= 0
    edited = x[index].copy()
    moved = x[index][donor[ok]] - x[index][ok]
    edited[ok] = x[index][ok] + moved @ projector.T
    return edited, ok, donor


def phase_lookback(target, default=8, path=2):
    """How far back approach_phase looks for a target. A past offset points at where the agent stood k steps ago, so a
    lookback of k or more finds every agent "departing" by construction (it stood on that cell at the window's start);
    for past_offset_k the phase asks whether it is heading back there now, over the last `path` steps."""
    if target.startswith("past_offset_"):
        k = int(target.rsplit("_", 1)[1])
        if path >= k:
            raise ValueError(f"{target}: a {path}-step lookback is not shorter than the offset's {k} steps")
        return path
    return default


def approach_phase(records, index, offsets, back=8, margin=0.5):
    """True where the agent is closing on the cell, False where it is leaving it, per record.

    The pooled dose-response on an offset target is dominated by agents that are *walking away* from the cell,
    because a sated agent is sated from having just drunk and is therefore beside its own water and departing.
    This splits the two phases directly instead of matching them on distance, which is the difference between
    controlling a confound and measuring it.
    """
    out = np.zeros(len(index), bool)
    known = np.zeros(len(index), bool)
    rows, cols = np.asarray(records.meta["row"]), np.asarray(records.meta["col"])
    for k, i in enumerate(index):
        age = int(records.meta["age"][i])
        if age < back:
            continue
        traj = records.trajectories[(int(records.meta["episode"][i]), int(records.meta["agent"][i]))]
        was = traj[age - back].astype(np.float64) - np.array([rows[i], cols[i]], dtype=np.float64)
        now = np.linalg.norm(offsets[k])
        then = np.linalg.norm(offsets[k] - was)        # distance to the same cell, `back` steps ago
        known[k], out[k] = True, now < then - margin
    return out, known


def strata_of(own, water=None, food=None, approaching=None, known=None):
    """The subsets each effect is reported on.

    "far" checks the arrival confound (see FAR). **"thirsty" and "sated" matter far more.** A thirsty agent should
    head for remembered water; a sated one has no reason to, and the swap experiment measured it going the other
    way (heading relative to its own water: +0.38 and +0.67 when thirsty, -0.31 and -0.51 when sated). Sated states
    outnumber thirsty ones by roughly ten to one in these collections, so a pooled analysis is dominated by agents
    that are *leaving* water - which on its own would make an amplified "water is over there" push the move
    distribution away from it. That is the leading explanation for the inverted dose-response, and it needs no
    read-versus-write mismatch at all.
    """
    out = [("all", np.ones(len(own), bool))]
    far = np.abs(own).max(1) >= FAR
    if far.any() and not far.all():
        out.append(("far", far))
    if water is not None and food is not None:
        thirsty, sated = (water <= LOW) & (food >= HIGH), water >= HIGH
        for name, mask in (("thirsty", thirsty), ("sated", sated)):
            if mask.sum() >= MIN_STRATUM:
                out.append((name, mask))
        # Need is not a clean manipulation: water only rises while the agent is adjacent to it, so a sated agent is
        # sated *because* it has just been drinking, and is therefore also close to its remembered water and
        # walking away from it. Matching the two classes on distance removes that part of the confound, and
        # equalising their sizes stops the ten-to-one majority from dictating the pooled number.
        both = matched_need(thirsty, sated, np.abs(own).max(1))
        if both is not None:
            out.append(("need_matched", both))
    if approaching is not None and known is not None:
        for name, mask in (("approaching", approaching & known), ("departing", ~approaching & known)):
            if mask.sum() >= MIN_STRATUM:
                out.append((name, mask))
    return out


def matched_need(thirsty, sated, distance, rng=None):
    """Thirsty and sated records paired within a distance bin, equal numbers of each; None if too few pairs."""
    rng = rng or np.random.default_rng(0)
    keep = np.zeros(len(thirsty), bool)
    bins = np.digitize(distance, [3, 6, 11, 21])
    for b in np.unique(bins):
        here = bins == b
        a, c = np.flatnonzero(here & thirsty), np.flatnonzero(here & sated)
        n = min(len(a), len(c))
        if n:
            keep[rng.choice(a, n, replace=False)] = True
            keep[rng.choice(c, n, replace=False)] = True
    return keep if keep.sum() >= 2 * MIN_STRATUM else None


def r2(pred, true, train_true):
    var = ((true - train_true.mean(0)) ** 2).sum(1).mean()
    return float(1 - ((pred - true) ** 2).sum(1).mean() / var) if var > 0 else np.nan


def run(args):
    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    map_size, map_center = env["map_size"], env["map_center"]
    records = load_records(args.episodes_dir, args.record_set, args.split_seed)
    x = records.inputs[args.input].astype(np.float64)
    weight, bias, value_w, value_b = move_head(args.checkpoint)
    if weight.shape[1] != x.shape[1]:
        raise SystemExit(f"the move head reads {weight.shape[1]} dimensions, {args.input} has {x.shape[1]}")
    splits = splits_of(records.meta["split"])
    targets = {**targets_of(records, map_size, map_center), **positive_controls(records)}
    rng = np.random.default_rng(args.seed)
    boot_rng = np.random.default_rng(args.seed + 1)  # its own stream, so intervals leave every estimate unchanged
    rows = []

    for name, (y, mask, kind) in targets.items():
        sub = {k: v[mask[v]] for k, v in splits.items()}
        if min(len(v) for v in sub.values()) < args.min_records:
            continue
        w, b, _ = fit_ridge(x, y, sub)
        if np.linalg.norm(w) == 0:
            continue
        te = sub["test"][:args.max_states]
        cov = state_covariance(x, sub["train"])
        mask = move_mask(records, te)
        boot = EpisodeBootstrap(records.meta["episode"][te], boot_rng)
        water_level, food_level = body_targets(records, "water")[te], body_targets(records, "food")[te]
        phase, phase_known = (approach_phase(records, te, y[te], back=phase_lookback(name))
                              if kind == "offset" else (None, None))
        before = distribution(x[te], weight, bias, mask)
        value_before = x[te] @ value_w.T + value_b
        decoded = x[te] @ w + b
        if kind == "offset":  # what is the policy steering by, with no intervention at all
            heading = unit(intended_direction(before))
            for label, vector in (("own", y[te]), ("decoded", decoded)):
                for stratum, keep in strata_of(y[te], water_level, food_level, phase, phase_known):
                    rows.append({"target": name, "route": "align", "manipulation": label, "arm": "",
                                 "stratum": stratum, "metric": "cos_intended",
                                 "value": float((heading[keep] * unit(vector[keep])).sum(1).mean()),
                                 "n": int(keep.sum())})
        own = y[te] if kind == "offset" else np.tile([1.0, 0.0], (len(te), 1))
        axes = {"whitened": whitened_axes(w, cov), "dim": mean_difference(x, y, sub), "pinv": "pinv"}
        mean = x[sub["train"]].mean(0)

        manipulations = {}
        for label, scale in SCALES.items():
            if kind != "offset":
                continue
            # The direction the agent should take if it acts on the edit is the counterfactual *value*, not the
            # change in it: for a 90 degree rotation the change points 135 degrees away from either.
            manipulations[label] = (counterfactual(y[te], kind, rng) if scale is None else decoded * scale)
        if kind == "level":
            manipulations["counterfactual"] = counterfactual(y[te], kind, rng)

        for label, value in manipulations.items():
            toward_dir = value if kind == "offset" else own
            for route in ROUTES:
                delta = steer(value - decoded, w, axes[route])
                if np.isnan(delta).all():
                    continue
                placebo = np.array([random_edit(d, cov, rng) for d in delta])
                real = real_difference_edit(delta, x[sub["train"]], cov, rng)
                per_state = {}
                for arm, d in (("treated", delta), ("placebo", placebo), ("placebo_real", real)):
                    after = distribution(x[te] + d, weight, bias, mask)
                    per_state[arm] = per_state_effects(before, after, toward_dir, own)
                    # the critic reads h too, and its output is a scalar with a clear meaning, so it is a second and
                    # independent read path for the same edit
                    per_state[arm]["value_shift"] = ((x[te] + d) @ value_w.T + value_b - value_before).reshape(len(te), -1).mean(1)
                for stratum, keep in strata_of(own, water_level, food_level, phase, phase_known):
                    base_row = {"target": name, "route": route, "manipulation": label, "stratum": stratum, "n": int(keep.sum())}
                    for arm, metrics in per_state.items():
                        for metric, values in metrics.items():
                            lo, hi = boot.interval(values, keep)
                            rows.append({**base_row, "arm": arm, "metric": metric, "value": float(values[keep].mean()),
                                         "ci_low": lo, "ci_high": hi})
                    # the contrasts themselves, over the same states, with episode-level intervals
                    for metric in per_state["treated"]:
                        diff = per_state["treated"][metric] - per_state["placebo"][metric]
                        lo, hi = boot.interval(diff, keep)
                        rows.append({**base_row, "arm": "treated_minus_placebo", "metric": metric,
                                     "value": float(diff[keep].mean()), "ci_low": lo, "ci_high": hi})
                    point, lo, hi = boot.ratio(per_state["treated"]["kl"], per_state["placebo"]["kl"], keep)
                    rows.append({**base_row, "arm": "treated_over_placebo", "metric": "kl", "value": point,
                                 "ci_low": lo, "ci_high": hi})

        if kind == "offset":
            projector = erase_projector(w, cov)  # the same oblique projector, used to swap rather than to remove
            for arm, opposite in (("treated", True), ("placebo", False)):
                edited, ok, donor = interchange(x, y, te, projector, rng, opposite)
                if ok.sum() < MIN_STRATUM:
                    continue
                after = distribution(edited, weight, bias, mask)
                vectors = per_state_effects(before, after, y[te][donor], own)
                for stratum, keep in strata_of(own, water_level, food_level, phase, phase_known):
                    sel = keep & ok
                    if sel.sum() < MIN_STRATUM:
                        continue
                    for metric, values in vectors.items():
                        lo, hi = boot.interval(values, sel)
                        rows.append({"target": name, "route": "interchange", "manipulation": "donor", "arm": arm,
                                     "stratum": stratum, "metric": metric, "value": float(values[sel].mean()),
                                     "ci_low": lo, "ci_high": hi, "n": int(sel.sum())})
                for metric, score in manifold_stats(edited[ok], x[sub["train"]], cov, rng).items():
                    rows.append({"target": name, "route": "manifold", "manipulation": "interchange", "arm": arm,
                                 "stratum": "all", "metric": metric, "value": score, "n": int(ok.sum())})

        # where each arm of the largest manipulation lands relative to the data the policy was trained on
        probe = manipulations.get("rotate90", manipulations.get("counterfactual"))
        if probe is not None:
            base = steer(probe - decoded, w, axes["whitened"])
            if not np.isnan(base).all():
                arms = (("treated", base), ("placebo", np.array([random_edit(q, cov, rng) for q in base])),
                        ("placebo_real", real_difference_edit(base, x[sub["train"]], cov, rng)))
                for arm, d in arms:
                    for metric, score in manifold_stats(x[te] + d, x[sub["train"]], cov, rng).items():
                        rows.append({"target": name, "route": "manifold", "manipulation": "rotate90", "arm": arm,
                                     "stratum": "all", "metric": metric, "value": score, "n": len(te)})
        for metric, score in manifold_stats(x[te], x[sub["train"]], cov, rng).items():
            rows.append({"target": name, "route": "manifold", "manipulation": "none", "arm": "real",
                         "stratum": "all", "metric": metric, "value": score, "n": len(te)})

        erased = -(x[te] - mean) @ erase_projector(w, cov).T
        control = -(x[te] - mean) @ random_projector(w.shape[1], cov, rng).T
        for arm, d in (("treated", erased), ("placebo", control)):
            after = distribution(x[te] + d, weight, bias, mask)
            for metric, score in effects(before, after, own, own).items():
                rows.append({"target": name, "route": "erase", "manipulation": "erase", "arm": arm,
                             "stratum": "all", "metric": metric, "value": score, "n": len(te)})

        if args.calibration_heads > 0:
            for init, zs in head_calibration(x, y, sub, weight.shape, rng, args.calibration_heads).items():
                for metric, score in (("z_mean", zs.mean()), ("z_sd", zs.std()), ("z_p95", np.percentile(zs, 95)),
                                      ("share_z_above_2", (zs > 2).mean())):
                    rows.append({"target": name, "route": "calibration", "manipulation": init, "arm": "",
                                 "stratum": "all", "metric": metric, "value": float(score), "n": len(zs)})
        if name == "ctrl_steps_remaining":
            # A subspace test on a one-dimensional read path has almost no power, so the critic is also checked
            # directly: does what it predicts track how long the agent really has left?
            predicted = (x[sub["test"]] @ value_w.T + value_b).reshape(-1)
            truth = y[sub["test"]].reshape(-1)
            rows.append({"target": name, "route": "decode", "manipulation": "critic_output", "arm": "",
                         "stratum": "all", "metric": "corr_value_vs_truth",
                         "value": float(np.corrcoef(predicted, truth)[0, 1]), "n": len(truth)})
        for label, basis in (("action_subspace", weight), ("value_subspace", value_w)):
            full, action, null, null95, z, pct = action_subspace_decoding(x, y, sub, basis, rng)
            for metric, score in (("r2_full_state", full), ("r2_action_subspace", action),
                                  ("r2_random_projection", null), ("r2_random_projection_p95", null95),
                                  ("z_vs_random_projection", z), ("percentile_vs_random_projection", pct)):
                rows.append({"target": name, "route": "decode", "manipulation": label, "arm": "",
                             "stratum": "all", "metric": metric, "value": score, "n": len(sub["test"])})

        print(f"{name}: done ({len(te)} states)", flush=True)

    base = {"run": args.run_id, "ckp": args.ckp, "input": args.input, "split_seed": args.split_seed,
            "code_version": code_version(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({**base, **row} for row in rows)
    print(f"{len(rows)} rows -> {args.out_csv}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Move-logit effect of the causal interventions, offline (plan P3d).")
    p.add_argument("--episodes-dir", required=True)
    p.add_argument("--config-path", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--input", default="h", help="the action head reads h; c is accepted to show it does not fit")
    p.add_argument("--record-set", default="sampled")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--max-states", type=int, default=4000)
    p.add_argument("--min-records", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibration-heads", type=int, default=0,
                   help="also score this many freshly initialised heads per init scheme against the null")
    p.add_argument("--out-csv", required=True)
    return p.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
