"""Causal interventions on the recurrent state during rollouts (plan P3c/P3d).

Two experiments share one hook in the rollout loop. Both act on agents that remember a water cell, have none in view
and are far enough from it, and both record what the agent does next, so the analysis can ask whether it moves the way
the installed state says rather than the way its own memory would.

  * **swap** (experiment E): exchange the recurrent states of two agents alive in the same episode at the same tick
    whose remembered water lies in opposite directions ("treated"), or in the same direction ("placebo": every side
    effect of a swap - the donor's position estimate, path, time alive, motor state - without the directional
    content). Only states the policy produced itself are used, so the manipulation stays on the state manifold.
  * **edit** (experiments A, B and D): install a counterfactual value with the minimum-norm edit of a linear read-out
    (`probing/linear_readout.py --save-readout`): c* = c + W^+ (y* - W c), against an edit of the same norm in a random
    direction ("placebo"). Three targets:
      - `water_offset` (A): the decoded offset to the remembered water, rotated by 90/180/270 degrees. If the policy
        reads it, movement follows the rotated direction.
      - `position` (D): the decoded position, shifted by `--shift-cells`. The observation carries no position, so
        nothing contradicts the false value; an agent navigating by it should head for its water *as if* it stood at
        the shifted place, i.e. along (own offset - shift).
      - `water_level` (B): the decoded water level, set to `--level-value`. The observation still states the true
        level, so this puts the encoded self-state in conflict with the perceived one: if behaviour follows the
        encoding, the recurrent body state is read; if it follows the observation, it is a copy the policy ignores -
        which is the "availability, not use" claim, and a publishable null.

Fictive displacement (``--eligibility home_trip --edit-target position``): the agent is on a trip, at least
`--min-distance` (Chebyshev) from its home water (rlmt_repro.drink_sites) with no water in view, and the edit tells it
it stands `--shift-cells` away in a random direction. An agent that returns by a path-integrated vector should then
head for where its home would be from the false position (own home offset - shift), as displaced ants do; the
placebo is a random edit of the same whitened length, logged with the shift it did not install. A held edit
re-installs the value set at the event moved by the agent's own displacement since then (held_target), so a false
position moves with the agent and a false offset to a place shrinks as it walks there; the placebo repeats its random
step. "held_whitened" logs the summed whitened length of the re-applications, so the arms' doses can be compared. The
event's "own" offset is then the home offset.

Moving a remembered oasis (``--eligibility oasis_departure --edit-target home_offset``): the agent's home water has
foliage within PATCH_RADIUS (an oasis) and the agent has just left it - the home was in view at the previous tick and
is not now. The edit rotates the decoded home-water offset (read-out ``home_water``, linear_readout.py
--extra-targets home_water) by `--rotation`; the "injected" offset is where the agent should look for its home if it
reads the edited memory. On dense unstructured maps agents stay by their oasis, so a later return towards the rotated
home rather than the real one is the test.

Targeted tests added 2026-09-17, because a whole-state swap transfers everything the state holds and cannot name the
variable that carries its effect:

  * **interchange**: pairs are formed as for the swap, but only the part of the state a linear read-out sees is
    exchanged ("subspace": a' = a - P (a - b), with P = A (W'A)^-1 W' for the read-out W on c and on h, A its steering
    axes - cov W, the LEACE subspace, with --steer whitened; the difference of means with --steer dim), or everything
    except it ("complement": a' = b - P (b - a)), or a subspace of the same rank drawn fresh per pair in the
    complement of the read-out ("random_subspace": the rank-matched control, which moves the state as much and the
    read-out's value not at all; without it a subspace effect could be about exchanging any two dimensions). If the read-out's variable carries the
    effect, the subspace mode reproduces the swap's directional effect, the random subspace does not, and the
    complement's effect says how much of it is redundantly encoded elsewhere. Needs read-outs of the same target on c
    (--readout) and h (--readout-h) with their state statistics;
  * **obs_patch**: the agent's own water value in its observation is overwritten for --patch-steps steps, shifted by a
    constant so that it keeps falling at the true rate (patched = true + --patch-value - true at the event, clipped to
    0-100). Arms: "treated" (water patched), "noop" (water written with its true value: the patching path alone) and
    "food" (food patched by the same rule: specificity). Need enters the policy through the observation at every step,
    and water level is r = -0.84 to -0.89 with the steps since the last drink, so this separates perceived thirst from
    time since drinking and route phase;
Arms of an edit (2026-09-18 on): "treated" installs the counterfactual value along the read-out's steering axes;
"placebo" installs a change of the same whitened length along a subspace of the same rank drawn in the read-out's
complement, so it is on the manifold and carries nothing about the target; "sham" (--sham-hold) re-installs the
agent's own true value. Until then the placebo was a random direction in all 64 dimensions, which is matched in
length only - on Structured Big it drove agents away from their own remembered water (-0.75 of a cosine) where the
treated rotation left them approaching it (+0.22), so every treated - placebo contrast from before that date carries
the difference between an on-manifold and an off-manifold edit.

  * **--cross-need** (swap, interchange): pairs join agents of the two requested need classes, so the recipient carries a state
    formed under the other need while it still observes its own water level;
  * **--replay**: every episode is run twice with the same seeds, first without any intervention. Each row then also
    carries the recipient's and the donor's displacement in that natural run from the event tick on ("cf_" and
    "donor_cf_"), with a check that the two runs agreed up to the event, so the recipient's path can be compared with
    the path the donor - and the recipient itself - would have taken. "prior_events" counts interventions made earlier
    in the episode, which can have changed what others did.

--freeze-actions (with --replay) drives the episode with the actions of its natural run, so the edited agent sees
exactly the observations it would have seen. Behaviour is then identical by construction and only the decoded curve
is informative: it separates what the recurrence keeps of an installed value from what the agent re-creates by acting
on it. The linearised dynamics put the per-step gain in c at 0.33-0.75, which cannot produce the 59 % of an installed
value that was still decodable 8 steps after a free-running edit.

Edit schemes (--edit-scheme, edit and interchange). "after_step" writes c_t after the LSTM step and recomputes
h_t = o_t * tanh(c_t) with this step's output gate - consistent at the step, but o_t and the gates before it were set
by the true history, so where a gate is closed the head sees the edit only partly and the next write pulls c back.
"prev_h_and_c" also edits h_{t-1} before the step (to the value the variable had one step earlier: the installed value
moved back by the agent's last move) with a read-out on h, so all gates of step t are computed from the edited context;
then c_t is set along the c read-out and h_t derived from it. Held edits repeat both writes at every step with the
moving target; interchange exchanges the h_{t-1} subspace before and the c_t subspace after the step. Needs read-outs
of the same target on c (--readout) and h (--readout-h) with their state statistics.

Each event row carries the agent's own remembered-water offset, the injected one, the need, the decoded value before
and after the intervention, and the displacement after each of the next steps. The cell state is edited (the memory);
the hidden state is swapped along with it in the swap experiment and left alone in the edit experiment.
"""
import argparse
from collections import deque
import csv
import json
import os
import time

import numpy as np
import torch

from ..drink_sites import DrinkMemory
from ..grid_paths import passable, target_geometry
from .collect import resolve_map_seed
from .collect_episodes import EPISODE_SEED_BLOCK, EpisodeCollector

WATER, VIEW_RADIUS = 1, 1
# The five move actions as displacements, in nmmo's Direction.edges order (North, South, East, West, Stay). With the
# move head's probabilities p, p @ MOVES is the displacement the policy intends this step - its own output, before
# the action is sampled and before the environment resolves it.
MOVES = np.array([(-1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.0, 0.0)])
NEEDS = ("thirsty", "hungry", "fed")
EDIT_TARGETS = {"water_offset": "nearest_water", "position": "position", "water_level": "water",
                "home_offset": "home_water", "foliage_offset": "nearest_foliage", "past_offset_8": "past_offset_8"}
# The path trace: where the agent stood 8 steps ago, relative to now. Not a resource, so no resource eligibility, no
# in-view veto and no availability; it is manipulated only by a relative fade (a pinned value would be meaningless,
# since the cell 8 steps back slides with every step) on agents that are actually walking (eligibility "walking").
PATH_TARGETS = ("past_offset_8",)
TRAIL_STEPS = 16   # the agent's own path before the event, logged so revisits onto it can be counted


def check_path_target(experiment, edit_target, eligibility, fade_hold, require_approach, max_path_collinearity):
    """The path trace goes with the walking eligibility, a relative fade, and none of the remembered-cell filters."""
    if (edit_target in PATH_TARGETS) != (eligibility == "walking"):
        raise ValueError("--edit-target past_offset_8 and --eligibility walking go together")
    if edit_target in PATH_TARGETS:
        if experiment != "fade" or fade_hold not in ("relative", "shadow"):
            raise ValueError("the path trace is manipulated by --experiment fade with --fade-hold relative or shadow "
                             "only")
        if require_approach or max_path_collinearity is not None:
            raise ValueError("--require-approach and --max-path-collinearity are about a remembered cell and do not "
                             "apply to the path trace")
# Which remembered resource a target is about: the eligibility, the in-view veto and the outcome follow it.
TARGET_RESOURCE = {"water_offset": "water", "home_offset": "water", "foliage_offset": "foliage"}
ROTATIONS = {90: np.array([[0.0, -1.0], [1.0, 0.0]]), 180: -np.eye(2), 270: np.array([[0.0, 1.0], [-1.0, 0.0]])}


INTERVENTION_TIMING = "before_head"  # recorded in every row; CSVs without the column used the lagged hook


class BeforeHead:
    """Forward hook on the policy's LSTM that edits (h, c) before the move head reads h.

    pufferlib's RecurrentWrapper passes the LSTM output straight to decode_actions, so an edit applied here reaches the
    action of the same step, and the edited state is what the next step starts from. The earlier hook edited the state
    the policy had already returned: that state had been read, so every intervention acted one tick late, and a held
    edit was recomputed by the LSTM (from the edited state and a new observation) before the head ever saw it.

    An edit to c alone would still reach the head a step late, because this step's h = o * tanh(c) was computed from
    the unedited c. `sync_h` recomputes h from the edited c with this step's output gate o, which the hook derives from
    the LSTM's own inputs and checks against the h the LSTM returned. Whole-state swaps and transplants are consistent
    by construction; erasures of h and c with their own read-outs deliberately are not (recomputing h from an erased c
    would put back what the h read-out removed).
    """

    def __init__(self, lstm):
        if not isinstance(lstm, torch.nn.LSTM) or lstm.num_layers != 1 or lstm.batch_first:
            raise ValueError(f"expected a one-layer, sequence-first torch.nn.LSTM, got {lstm!r}")
        self.edit = None
        self.pre_edit = None
        self.observe = None
        self.lstm = lstm
        self.last_x = None     # this step's LSTM input (agents, features), for the shadow states of a fade
        self.handle = lstm.register_forward_hook(self._hook)
        self.pre_handle = lstm.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, module, args):
        """Edit the previous state (h_{t-1}, c_{t-1}) before the LSTM step, so every gate of this step is computed from
        the edited context."""
        if self.pre_edit is None:
            return None
        x, previous = args
        if previous is None:
            raise ValueError("a pre-step edit needs a previous state")
        state = (previous[0].clone(), previous[1].clone())
        self.pre_edit(state)
        return x, state

    def _hook(self, module, inputs, output):
        if self.edit is None:
            return None
        seq, (h, c) = output
        if seq.shape[0] != 1:
            raise ValueError(f"the intervention hook edits single steps, got a sequence of {seq.shape[0]}")
        state = (h.clone(), c.clone())
        self.last_x = inputs[0][0]
        self.output_gate = self._output_gate(module, inputs)
        if not torch.allclose(self.output_gate * torch.tanh(c), h, atol=1e-5):
            raise RuntimeError("the output gate derived from the LSTM inputs does not reproduce its h")
        before = h.clone()
        self.edit(state)
        if self.observe is not None:
            # h as the move head would have read it, and as it will read it. Both are taken here because this is the
            # only point where the two exist together - after the edit the unedited h is gone.
            self.observe(before, state[0])
        seq = seq.clone()
        seq[-1] = state[0][-1]
        return seq, state

    @staticmethod
    def _output_gate(lstm, inputs):
        """o = sigmoid of the output-gate block of W_ih x + b_ih + W_hh h_prev + b_hh (PyTorch gate order i, f, g, o)."""
        x = inputs[0][0]
        prev = inputs[1] if len(inputs) > 1 else None
        h_prev = prev[0][0] if prev is not None else torch.zeros(x.shape[0], lstm.hidden_size, dtype=x.dtype,
                                                                  device=x.device)
        pre = x @ lstm.weight_ih_l0.T + h_prev @ lstm.weight_hh_l0.T
        if lstm.bias:
            pre = pre + lstm.bias_ih_l0 + lstm.bias_hh_l0
        return torch.sigmoid(pre[:, 3 * lstm.hidden_size:]).unsqueeze(0)

    def sync_h(self, state, index):
        """Recompute h of one agent (column index) from its edited c, so the head reads the edit in the same step."""
        state[0][:, index] = self.output_gate[:, index] * torch.tanh(state[1][:, index])

    def call(self, policy, obs, state, edit, pre_edit=None):
        """Run the policy once with `pre_edit(previous state)` applied before the LSTM step and `edit(state)` between the
        LSTM and the heads (None: no edit)."""
        self.edit, self.pre_edit = edit, pre_edit
        try:
            with torch.no_grad():
                return policy(obs, state)
        finally:
            self.edit = self.pre_edit = None


PATH_STEPS = (8, 16)   # past offsets logged for the direction-confound regression
CONTEXT_FIELDS = (tuple(f"past{k}_{axis}" for k in PATH_STEPS for axis in ("dr", "dc"))
                  + ("spawn_dr", "spawn_dc", "water_recency", "home_dr", "home_dc", "last_drink_dr", "last_drink_dc",
                     "home_bouts", "centre_dr", "centre_dc", "explored_dr", "explored_dc", "foliage_dr", "foliage_dc",
                     "since_drink", "foliage_recency")
                  + tuple(f"{r}_{k}" for r in ("water", "foliage") for k in ("n_seen", "second_gap", "detour")))


def direction_context(history, spawn, position, seen, tick, drinks, landmarks):
    """Directions a transplanted state carries besides the remembered water, logged for the swap's confound analysis.

    Remembered water direction is correlated with other directions the recurrent state holds - where the agent was a
    few steps ago (it walks away from water after drinking and towards it when thirsty) and where it started - so a
    swap moves all of them together. Recorded here, for recipient and donor, so they can enter the same regression:
    the offsets to the cells occupied PATH_STEPS ago (NaN when the agent is younger), the offset to the spawn cell,
    and the ticks since the nearest remembered water cell was last in view (NaN without one) - old sightings are
    where water direction and recent path decorrelate. Also the offsets to the home water and the last drink site of
    `drinks` (a drink_sites.DrinkMemory; NaN before the first drink) and the bouts at the home cell: agents on dense
    structured maps keep returning to one home water, which is not always the nearest remembered one.

    `landmarks` adds the directions still uncontrolled in the swap regressions (2026-09-17): "centre" (map centre
    cell), "explored" ((row sum, column sum, count) of the cells occupied so far) and "seen_foliage" (foliage cell ->
    tick last in view), logged as the offsets to the map centre, to the centroid of the occupied cells and to the
    nearest remembered foliage (NaN without one), plus the steps since the last drink (NaN before the first).
    """
    out = {}
    for k in PATH_STEPS:
        if len(history) > k:
            past = history[-1 - k]
            out[f"past{k}"] = (float(past[0] - position[0]), float(past[1] - position[1]))
        else:
            out[f"past{k}"] = (float("nan"), float("nan"))
    out["spawn"] = (float(spawn[0] - position[0]), float(spawn[1] - position[1]))
    offset, _ = nearest_remembered(seen, position)
    if offset is None:
        out["water_recency"] = float("nan")
    else:
        cell = (int(position[0] + offset[0]), int(position[1] + offset[1]))
        out["water_recency"] = float(tick - seen[cell])
    home = drinks.home()
    if home is None:
        out["home"] = out["last_drink"] = (float("nan"), float("nan"))
        out["home_bouts"] = 0
    else:
        site = drinks.last_site(position)
        out["home"] = (float(home[0][0] - position[0]), float(home[0][1] - position[1]))
        out["last_drink"] = (float(site[0] - position[0]), float(site[1] - position[1]))
        out["home_bouts"] = home[1]
    centre = landmarks["centre"]
    out["centre"] = (float(centre[0] - position[0]), float(centre[1] - position[1]))
    sum_r, sum_c, count = landmarks["explored"]
    out["explored"] = (sum_r / count - position[0], sum_c / count - position[1]) if count else (float("nan"),) * 2
    foliage, _ = nearest_remembered(landmarks["seen_foliage"], position)
    out["foliage"] = (float("nan"), float("nan")) if foliage is None else (float(foliage[0]), float(foliage[1]))
    out["since_drink"] = float("nan") if drinks.last_age is None else float(tick - drinks.last_age)
    if foliage is None:
        out["foliage_recency"] = float("nan")
    else:
        cell = (int(position[0] + foliage[0]), int(position[1] + foliage[1]))
        out["foliage_recency"] = float(tick - landmarks["seen_foliage"][cell])
    # How many cells of each resource are remembered, how much further the second-nearest is (-1 with one), and the
    # detour to the nearest - moves beyond its Manhattan bound around what the agent cannot enter (grid_paths).
    # "landmarks['free']" is the passable map; it is required, not defaulted.
    for name, remembered, adjacent in (("water", seen, True), ("foliage", landmarks["seen_foliage"], False)):
        if not remembered:
            out[f"{name}_n_seen"], out[f"{name}_second_gap"], out[f"{name}_detour"] = 0, -1, -1
            continue
        _, count, gap, detour = target_geometry(np.array(sorted(remembered)), position, landmarks["free"], adjacent)
        out[f"{name}_n_seen"], out[f"{name}_second_gap"], out[f"{name}_detour"] = count, gap, detour
    return out


def context_columns(context, prefix):
    """CSV columns of a direction_context, blank when none was recorded (experiments other than the swap)."""
    if context is None:
        return {prefix + field: "" for field in CONTEXT_FIELDS}
    row = {}
    for k in PATH_STEPS:
        row[f"{prefix}past{k}_dr"], row[f"{prefix}past{k}_dc"] = context[f"past{k}"]
    row[f"{prefix}spawn_dr"], row[f"{prefix}spawn_dc"] = context["spawn"]
    row[f"{prefix}water_recency"] = context["water_recency"]
    row[f"{prefix}home_dr"], row[f"{prefix}home_dc"] = context["home"]
    row[f"{prefix}last_drink_dr"], row[f"{prefix}last_drink_dc"] = context["last_drink"]
    row[f"{prefix}home_bouts"] = context["home_bouts"]
    for name in ("centre", "explored", "foliage"):
        row[f"{prefix}{name}_dr"], row[f"{prefix}{name}_dc"] = context[name]
    row[f"{prefix}since_drink"] = context["since_drink"]
    row[f"{prefix}foliage_recency"] = context["foliage_recency"]
    for r in ("water", "foliage"):
        for k in ("n_seen", "second_gap", "detour"):
            row[f"{prefix}{r}_{k}"] = context[f"{r}_{k}"]
    return row


def nearest_remembered(seen, position):
    """Offset to the nearest remembered cell and its Manhattan distance; (None, None) without one."""
    if not seen:
        return None, None
    cells = np.array(sorted(seen), dtype=np.int64)
    offsets = cells - np.asarray(position, dtype=np.int64)
    distances = np.abs(offsets).sum(1)
    best = int(np.argmin(distances))
    return offsets[best].astype(np.float64), int(distances[best])


ELIGIBILITY = ("nearest_water", "nearest_foliage", "home_trip", "oasis_departure", "pre_return", "walking", "on_trip",
               "trip_turn")
# on_trip (22 Nov 2026): home_trip's conditions, and the agent is on a trip from its main water as the Methods define
# it (Needs, Main Water and Trips) - probing.behaviour.excursions, the function behind the trips of Fig. 2, run on the
# agent's life so far, finds an open trip at this step. home_trip alone also admits agents that have drunk elsewhere
# since leaving the main water (for whom the trip has ended) and is kept unchanged for the runs collected with it.
TRIP_MIN_DISTANCE = 4   # a trip reaches 4 tiles (Chebyshev) from the main water (Methods; behaviour.py --min-distance 4)


def open_trip_start(track, vitals_track, tiles, min_distance=TRIP_MIN_DISTANCE):
    """(start age, main-water cell) of the trip the agent is on at the last age of its life so far, else None.

    track: positions per age from spawn; vitals_track: (health, food, water) per age. The trip is the last one
    behaviour.excursions finds on these ages, if it is still open there (outcome "ended" at the last age: neither back
    beside the main water nor drunk elsewhere). At ages at least min_distance (Chebyshev) from the main water this
    is the hindsight answer: whether a trip covers an age depends only on earlier ages."""
    from ..probing.behaviour import excursions   # imported here: only this rule needs it
    if any(p is None for p in track) or len(track) != len(vitals_track):
        raise ValueError("on_trip needs a position and vitals at every age of the life")
    trips, _ = excursions(np.asarray(track, dtype=np.int64), np.asarray(vitals_track, dtype=np.int64), tiles,
                          min_distance, 1, 10 ** 9)
    if not trips or trips[-1]["outcome"] != "ended" or trips[-1]["end"] != len(track) - 1:
        return None
    return trips[-1]["start"], (trips[-1]["home_row"], trips[-1]["home_col"])


# trip_turn (22 Nov 2026): the pre-return design on trips. pre_return fires lead_steps before natural_apex, the last
# farthest step (Manhattan) of the whole unintervened life from the main water it has at the end, which need not lie on
# a trip or start a return. trip_turn takes the trips probing.behaviour.excursions finds on the unintervened life - the
# trips of Fig. 2 and the Methods (Needs, Main Water and Trips) - and fires lead_steps before the turn of one returned
# trip, drawn at random per agent among the trips on which that step lies after the trip's start and admits an event.
# pre_return is kept unchanged for the runs collected with it.
TRIP_TURN_FIELDS = ("trip_start", "trip_apex", "trip_end", "trip_apex_distance", "trip_home_row", "trip_home_col",
                    "event_row", "event_col")   # logged with every trip_turn event (the trip; where the agent stood)   # logged with every trip_turn event
TRIP_TURN_STREAM = 7   # the stream of the per-episode generator that draws the trip (independent of self.rng)


def trip_turn_choice(track, vitals_track, tiles, lead_steps, admissible, rng):
    """(event age, trip) for one unintervened life, or None when no trip qualifies.

    The trips are those behaviour.excursions finds on the whole life (TRIP_MIN_DISTANCE, as everywhere); a trip
    qualifies when it returned beside its main water, the step lead_steps before its turn (the trip's apex) lies
    after its start - so the main water is out of view and the agent is on the trip - and admissible(age) holds
    there. One qualifying trip is drawn uniformly with rng. The main water is the trip's at every age of it
    (excursions ends a trip at any drink elsewhere); this is checked, not assumed."""
    from ..probing.behaviour import WATER, _home_track, excursions   # imported here: only the trip rules need them
    if lead_steps < 1:
        raise ValueError(f"trip_turn needs lead_steps >= 1, got {lead_steps}")
    if any(p is None for p in track) or len(track) != len(vitals_track):
        raise ValueError("trip_turn needs a position and vitals at every age of the life")
    traj, life = np.asarray(track, dtype=np.int64), np.asarray(vitals_track, dtype=np.int64)
    trips, _ = excursions(traj, life, tiles, TRIP_MIN_DISTANCE, 1, 10 ** 9)
    water = {(int(r), int(c)) for r, c in np.argwhere(tiles == WATER)}
    homes = _home_track(traj, life, water, np.flatnonzero(np.diff(life[:, 2]) > 0) + 1)   # as excursions reads them
    ok = [t for t in trips if t["outcome"] == "returned" and t["apex"] - lead_steps > t["start"]
          and admissible(t["apex"] - lead_steps)]
    for t in ok:
        home = homes[t["apex"] - lead_steps]
        if home is None or tuple(int(v) for v in home[0]) != (t["home_row"], t["home_col"]):
            raise RuntimeError(f"trip from {t['start']}: the main water at age {t['apex'] - lead_steps} is "
                               f"{None if home is None else home[0]}, not the trip's {(t['home_row'], t['home_col'])}")
    if not ok:
        return None
    trip = ok[int(rng.integers(len(ok)))]
    return trip["apex"] - lead_steps, trip
EXPERIMENTS = ("swap", "edit", "erase", "transplant", "interchange", "obs_patch", "fade", "body")
# How much of the read-out's value a fade arm removes, replacing it with the value of the average state.
FADE_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Doses for the body-state edit, in standard deviations of the training states - the dose is the independent
# variable and the change in decoded level is the measured one, which is the inverse of the first attempt. That one
# demanded an absolute level (10 or 95) and paid whatever it cost: 18 to 358 sigma, where the position edit that
# works sits at 4.5. Behaviour then ranked by dose rather than by need - at 57.9 sigma drinking fell 23 points and
# eating fell 42, which no thirst manipulation should do. Everything here stays inside what the policy sees.
# Calibrated on a smoke run: one sigma moves the decoded water level by about 34 points, so 2.4 sigma is roughly
# the 80-point swing the observation patch applies (90 down to 10) and the ladder covers that range in five steps.
# A larger top rung would ask for a decoded level below zero, which is not a body state whatever its whitened
# length - the guard at 10 sigma bounds the damage, not the meaning.
BODY_SIGMAS = (0.0, 0.6, 1.2, 1.8, 2.4)
# The marginal arm draws a level from the ones actually seen in this run; below this many it would be drawing from
# a handful of early agents rather than from the distribution.
LEVEL_POOL_MIN = 200
EDIT_SCHEMES = ("after_step", "prev_h_and_c")
# How a held fade is re-applied at each follow step (2026-10-04). "pinned" re-installs the event's value moved by the
# agent's own displacement, so every arm - alpha = 0 included - overrides the network's updates of the read-out, and
# on m64 structured that pinning alone cost 18 points of drinking against the blind arm. "relative" removes alpha of
# whatever the read-out says *now*, so alpha = 0 writes nothing and the arms differ in alpha only; scramble rotates
# the current value by the event's angle, and blind writes that step's alpha = 1 dose into a fresh rank-matched
# subspace of the read-out's complement instead of repeating one fixed write.
#
# "shadow" (2026-10-04) holds a level instead of a rate. Relative re-removes alpha at every step, so it compounds:
# (1 - alpha)^t of the value is left after t steps, minus what the network writes back, and alpha = 0.25 and 1 meet
# within a few steps; scramble re-rotates by its angle every step and keeps turning. Shadow steps a second, unedited
# copy of the agent's (h, c) on the observations the agent actually receives, and at every step sets the read-out
# to (1 - alpha) * shadow + alpha * mean value; scramble to the shadow's value rotated by the event's fixed angle;
# blind holds a fixed rank-matched displacement in the read-out's complement relative to the shadow, with its read-out
# kept on the shadow's value. alpha = 0 then
# writes nothing and keeps the state equal to its shadow, which is checked at every step.
FADE_HOLDS = ("pinned", "relative", "shadow")
# Largest |c - shadow c| / max(1, |shadow c|) an alpha = 0 arm may show. The shadow runs the module's own forward
# (hooks bypassed), but on one agent where the policy steps all agents at once, so float32 reductions differ; over a
# 16-step hold that reached 1.0-1.7e-4 on the pilots (2026-10-04). Cell units are unbounded - on B seed 2 at 2,000
# they reach 889 - and float32 keeps about seven digits, so an absolute bound fails on large units by rounding alone
# (1.5-2.2e-3 there, 2026-10-06): the gap is relative to the unit's size, floored at 1 so small units keep the
# absolute bound. A shadow fed the wrong input or state is off by orders more.
# Since 2026-10-07 the gap is recorded, not enforced: on B seed 2 a rounding difference of 1e-7 grew 2-3x per step along
# one unstable unit to 1.5e-3 by step 15 (about one event in 500; 99.9 % of checks below 3e-5), stopping whole shards.
# Every unedited arm's event now carries its largest gap (shadow_gap_max, shadow_gap_step); the analyses report the
# events over SHADOW_TOLERANCE per arm, need --shadow-drift keep|drop when there are any, and refuse when more than
# SHADOW_FLAG_LIMIT of the unedited events are flagged - what a shadow running the wrong arithmetic would produce.
SHADOW_TOLERANCE = 1e-3
SHADOW_FLAG_LIMIT = 0.05


def check_hold(experiment, hold_steps, fade_hold, edit_state):
    """How a held fade or body ladder is re-applied: --fade-hold is required there and only there."""
    if (experiment in ("fade", "body") and hold_steps > 0) != (fade_hold is not None):
        raise ValueError("--fade-hold is required with --experiment fade or body and --hold-steps > 0, "
                         "and only there")
    if fade_hold is not None and fade_hold not in FADE_HOLDS:
        raise ValueError(f"fade_hold must be one of {FADE_HOLDS}, got {fade_hold!r}")
    if experiment == "body" and fade_hold not in (None, "shadow"):
        # Until 2026-10-06 body events were never re-applied although --hold-steps was passed: every body ladder
        # was a single write at the event. A held level is held against an unedited shadow, as the fades are.
        raise ValueError("a held body ladder holds its level change against a shadow: use --fade-hold shadow")
    if fade_hold == "shadow" and experiment == "fade" and edit_state != "c":
        raise ValueError("--fade-hold shadow holds the read-out of c against a shadow c: use --edit-state c")


def lstm_step(lstm, x, h, c):
    """One step of a one-layer torch.nn.LSTM (gate order i, f, g, o) by hand, so it runs without the module's hooks.
    x (n, in), h and c (n, hidden); returns the new h, c."""
    pre = x @ lstm.weight_ih_l0.T + h @ lstm.weight_hh_l0.T
    if lstm.bias:
        pre = pre + lstm.bias_ih_l0 + lstm.bias_hh_l0
    i, f, g, o = pre.chunk(4, dim=-1)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    return torch.sigmoid(o) * torch.tanh(c), c


def blind_offset(full, weights, cov, rng, chol=None):
    """subspace_edit, also returning the projector of the drawn subspace, so a shadow hold can keep the displacement
    in that subspace fixed relative to the shadow state."""
    projector = blind_projector(weights, cov, rng)
    direction = projector @ random_edit(full, cov, rng, chol)
    length = mahalanobis(direction, cov)
    if length <= 0:
        raise ValueError("the drawn placebo subspace collapsed")
    return direction * (mahalanobis(full, cov) / length), projector
FOLIAGE, PATCH_RADIUS = 4, 2


def oasis_departure_target(drinks, previous, position, foliage):
    """(offset, Manhattan distance) to the home water of `drinks` when it has a foliage cell (a set) within
    PATCH_RADIUS (Chebyshev) and the agent has just left it: in view (Chebyshev <= 1) from `previous`, not from
    `position`; else (None, None)."""
    home = drinks.home()
    if home is None or previous is None:
        return None, None
    (hr, hc), _ = home
    if not any(abs(r - hr) <= PATCH_RADIUS and abs(c - hc) <= PATCH_RADIUS for r, c in foliage):
        return None, None
    if max(abs(previous[0] - hr), abs(previous[1] - hc)) > VIEW_RADIUS:
        return None, None
    if max(abs(position[0] - hr), abs(position[1] - hc)) <= VIEW_RADIUS:
        return None, None
    offset = np.array([hr - position[0], hc - position[1]], dtype=np.float64)
    return offset, int(np.abs(offset).sum())


def natural_apex(track, home, view_radius=VIEW_RADIUS):
    """The tick at which an agent is farthest from `home` before the home comes back into view; None if it never
    returns, or never leaves.

    This is the moment the agent turns around, read off a run in which nothing was done to it. It is what makes a
    "lower the water of an agent we know will come back" design possible at all: the selection and the reference
    both come from the natural run, so every arm picks the same agents at the same tick and the question is only
    whether the turn moves.

    The maximum is taken over Manhattan distance, because the move set is 4-connected and that is what the agent
    has to walk; the *last* tick achieving it is used, so an agent that lingers at its farthest point is triggered
    relative to its departure rather than its arrival.
    """
    if home is None:
        return None
    cells = [c for c in track if c is not None]
    if len(cells) < 3:
        return None
    dist = [abs(c[0] - home[0]) + abs(c[1] - home[1]) for c in cells]
    far = max(dist)
    if far <= view_radius:
        return None                                   # never left sight of home
    apex = len(dist) - 1 - dist[::-1].index(far)      # the LAST tick at the maximum
    after = [d for d in dist[apex + 1:]]
    if not after or min(after) > view_radius:
        return None                                   # never got the home back in view: not a return
    return apex


def home_trip_target(drinks, position, min_distance):
    """(offset, Manhattan distance) to the home water of `drinks` (a drink_sites.DrinkMemory) when the agent is at
    least `min_distance` (Chebyshev) from it, else (None, None)."""
    home = drinks.home()
    if home is None:
        return None, None
    offset = np.array([home[0][0] - position[0], home[0][1] - position[1]], dtype=np.float64)
    if np.abs(offset).max() < min_distance:
        return None, None
    return offset, int(np.abs(offset).sum())


OBS_BODY = {"hp": 6, "food": 7, "water": 8}  # offsets in an entity row (probing/episode_data.BODY_OFFSETS)
ENTITY_STRIDE = 15
PATCH_ARMS = ("treated", "noop", "food")
EDIT_ARMS = ("treated", "placebo")
INTERCHANGE_MODES = ("subspace", "complement", "random_subspace")


# How the held value follows the agent's own movement: a false position moves with it (+1), a false offset to a fixed
# place shrinks as it walks towards it (-1), a level does not depend on where it is (0).
HOLD_MOVEMENT_SIGN = {"position": 1.0, "water_offset": -1.0, "home_offset": -1.0, "foliage_offset": -1.0,
                      "water_level": 0.0, "past_offset_8": 0.0}   # the path target is only ever held relatively
# Targets whose value is an offset to a cell, so a random rotation destroys the direction exactly while keeping the
# distance exactly - the scramble arm. A level has no direction and a position is not an offset to a place; neither
# can be scrambled this way.
ROTATABLE = ("water_offset", "home_offset", "foliage_offset", "past_offset_8")


def held_target(event):
    """The value a held edit re-installs at the current follow step: the value installed at the event, moved by the
    agent's displacement since then as a consistent state would move it. (Until 2026-09-17 a held position edit was
    re-applied as a shift of the currently decoded position, which stacked: the decoded shift reached about 30 tiles
    after 8 steps for a 6-tile edit; held offset edits were re-installed unchanged while the agent moved.)"""
    target = np.asarray(event["hold_value"], dtype=np.float64)
    if not event["steps"] or event["hold_sign"] == 0.0:
        return target
    moved = np.asarray(event["steps"][-1], dtype=np.float64)
    return target + event["hold_sign"] * moved[:target.size]


def patch_own_obs(obs_row, agent_id, variable, value):
    """Write `value` to `variable` in the agent's own entity row of one flat observation (torch or numpy, in place);
    raises unless exactly one row carries the agent's id."""
    dim = int(obs_row.shape[-1])
    n, rest = divmod(dim - 20, 16)
    if rest or n < 1:
        raise ValueError(f"observation dimension {dim} does not fit 20 + 16 * player_n_obs")
    own_id, row0 = 9 + n, 11 + n
    if int(obs_row[own_id]) != agent_id:
        raise ValueError(f"observation column {own_id} holds {int(obs_row[own_id])}, not agent {agent_id}")
    hits = [k for k in range(n) if int(obs_row[row0 + ENTITY_STRIDE * k]) == agent_id]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} entity rows carry agent {agent_id}")
    obs_row[row0 + ENTITY_STRIDE * hits[0] + OBS_BODY[variable]] = value


def patched_value(true_now, true_at_event, patch_value):
    """The value shown: the true value shifted so that it equals `patch_value` at the event and then changes as the
    true value does, clipped to 0-100."""
    return int(min(100, max(0, true_now + patch_value - true_at_event)))


def pair_across_needs(infos, strata=None, arm_counts=None, needs=("thirsty", "fed")):
    """Pairs (an agent of needs[0], an agent of needs[1]) whose remembered directions fall in the ARMS windows, formed
    within a matching stratum and offered to the arm with the fewest pairs so far; infos: {aid: (need, offset)}.
    Returns {arm: [(i, j)]}."""
    units = {i: o / np.linalg.norm(o) for i, (_, o) in infos.items() if np.linalg.norm(o) > 0}
    strata = strata or {}
    counts = dict(arm_counts or {})
    names = [name for name, _, _ in ARMS]
    out, used = {name: [] for name in names}, set()
    treated = sorted(i for i in units if infos[i][0] == needs[0])
    reference = sorted(i for i in units if infos[i][0] == needs[1])
    for i in treated:
        for name, low, high in sorted(ARMS, key=lambda arm: (counts.get(arm[0], 0), names.index(arm[0]))):
            partner = next((j for j in reference if j not in used and strata.get(i) == strata.get(j)
                            and low <= float(units[i] @ units[j]) <= high), None)
            if partner is not None:
                out[name].append((i, partner))
                used.update((i, partner))
                counts[name] = counts.get(name, 0) + 1
                break
    return out


def interchange_states(a, b, projector, mode):
    """(a', b') for one tensor: "subspace" exchanges what the read-out behind `projector` sees, "complement" exchanges
    everything else, "random_subspace" exchanges a subspace of the same rank that carries no information about the
    target (its own projector is passed in). The projector is erase_projector's P, used as P @ v; W' P = W', so a'
    decodes like b in the subspace mode and like a in the complement mode."""
    if mode in ("subspace", "random_subspace"):
        return a - projector @ (a - b), b - projector @ (b - a)
    if mode == "complement":
        return b - projector @ (b - a), a - projector @ (a - b)
    raise ValueError(f"mode must be one of {INTERCHANGE_MODES}, got {mode!r}")


def need_class(vitals, low_level, high_level):
    """"thirsty" (water low, food high), "hungry" (food low, water high), "fed" (both high) or None.

    Until 2026-09-18 the classes were "thirsty" and "sated", and sated was defined on water alone - so it meant "not
    thirsty", not "no need". In the sampled states 31 % (m64 unstructured) to 67 % (Structured Big) of sated agents
    carried food at or below the threshold that defines thirst, median food as low as 28. Every thirsty-vs-sated
    contrast in the runs before that date compares thirsty against a mixture of hungry and fed agents, and the new
    "fed" arm is a different population: the two do not pool.
    """
    _, food, water = vitals
    if water <= low_level and food >= high_level:
        return "thirsty"
    if food <= low_level and water >= high_level:
        return "hungry"
    if water >= high_level and food >= high_level:
        return "fed"
    return None


# The first bin starts at 0, not at 3: --min-distance may now be as low as 2, because homing happens at
# 2-5 tiles (approach rate 18 % there against 2-4 % beyond), and a distance outside every bin used to
# raise StopIteration from inside a dict comprehension - an unreadable failure after eight minutes.
DISTANCE_BINS = ((0, 5), (6, 10), (11, 20), (21, 10 ** 6))
AGE_BINS = ((8, 20), (21, 60), (61, 10 ** 6))
ARMS = (("treated", -1.0, -0.5), ("orthogonal", -0.25, 0.25), ("placebo", 0.5, 1.0))


HEADING_STEPS = 4  # recent heading: displacement over this many ticks


def heading_bin(displacement):
    """Eight compass sectors of the recent displacement, or 8 when the agent has not moved.

    Remembered water direction correlates with the way the agent has been walking - it leaves water after drinking -
    so a swap between agents whose water lies in opposite directions also swaps agents walking in opposite
    directions. A transplanted motor plan then predicts the same effect as a read-out of the water memory, including
    the need-dependent sign flip, because donors share the recipient's need. Pairing within a heading sector holds
    the motor plan fixed across the arms and leaves the memory as the only thing that differs.
    """
    dr, dc = float(displacement[0]), float(displacement[1])
    if dr == 0 and dc == 0:
        return 8
    return int(np.floor(((np.arctan2(dr, dc) + np.pi / 8) % (2 * np.pi)) / (np.pi / 4))) % 8


TRANSPLANT_ARMS = ("treated", "placebo", "erased_random")


def age_bin(age):
    return next(k for k, (lo, hi) in enumerate(AGE_BINS) if lo <= age <= hi)


def pick_donor(need, age, donors, rng, max_bin_gap=1, exclude=None):
    """A donor for a recipient: same need class, age bin within `max_bin_gap`, drawn at random; None if none.

    Donors carry age and path correlates along with their memory. Everything a donor state carries is identical
    across the transplant arms by construction, so age matching only has to keep the recipient's body and
    surroundings plausible for the state it receives - and an exact bin starved the sated arm, where a young agent
    with a water memory to donate is rare. Both ages are recorded so the gap can be conditioned on offline.
    """
    candidates = sorted(d for d, info in donors.items() if d != exclude and info[0] == need
                        and abs(age_bin(info[3]) - age_bin(age)) <= max_bin_gap)
    return int(rng.choice(candidates)) if candidates else None


def match_bin(distance, age):
    """The stratum a candidate belongs to: pairs are only formed inside one, so the arms cannot differ in how far
    the remembered cell is or how long the agent has lived."""
    def bin_of(value, bins, what):
        for k, (lo, hi) in enumerate(bins):
            if lo <= value <= hi:
                return k
        raise ValueError(f"{what} {value} falls outside every bin in {bins}: widen them or raise the eligibility "
                         f"threshold, rather than letting the pairing drop the event")
    return bin_of(distance, DISTANCE_BINS, "distance"), bin_of(age, AGE_BINS, "age")


def pair_by_direction(offsets, strata=None, arm_counts=None):
    """Greedy pairs of indices whose remembered directions are opposite ("treated"), roughly perpendicular
    ("orthogonal") or similar ("placebo"), formed only within a matching stratum.

    The three arms give the contrast a shape rather than a single number. If the recipient reads the direction out
    of the transplanted state, the loss of its own heading should grow with the angle between the two, so
    orthogonal must fall between placebo and treated. If the swap merely randomises the heading, every arm that is
    not near-identical disrupts equally and orthogonal will sit with treated. Without the middle arm the two
    accounts predict the same thing, because a same-direction swap is close to a no-op whatever the mechanism.
    """
    units = {i: o / np.linalg.norm(o) for i, o in offsets.items() if np.linalg.norm(o) > 0}
    strata = strata or {}
    out, used = {name: [] for name, _, _ in ARMS}, set()
    if arm_counts is not None:
        # Balanced allocation. Filling the arms in a fixed order lets the first arm take every pair it can, which
        # starved the orthogonal arm to 25 events against 162 treated for thirsty agents on m64 - and the key test,
        # orthogonal at half the treated effect, is limited by its smallest arm. Each candidate is offered first to
        # the arm with the fewest pairs so far; the caller carries the counts across ticks. A rotating turn was
        # tried first and balanced treated against placebo but lifted the orthogonal arm only 1.35x, because its
        # angle window is narrow and a pair must fall inside it.
        counts = dict(arm_counts)
        names = [name for name, _, _ in ARMS]
        for i in sorted(units):
            if i in used:
                continue
            for name, low, high in sorted(ARMS, key=lambda arm: (counts.get(arm[0], 0), names.index(arm[0]))):
                partner = next((j for j in sorted(units) if j != i and j not in used
                                and strata.get(i) == strata.get(j) and low <= float(units[i] @ units[j]) <= high), None)
                if partner is not None:
                    out[name].append((min(i, partner), max(i, partner)))
                    used.update((i, partner))
                    counts[name] = counts.get(name, 0) + 1
                    break
        return out
    for name, low, high in ARMS:
        for i in sorted(units):
            if i in used:
                continue
            for j in sorted(units):
                if j <= i or j in used or strata.get(i) != strata.get(j):
                    continue
                if low <= float(units[i] @ units[j]) <= high:
                    out[name].append((i, j))
                    used.update((i, j))
                    break
    return out


def min_norm_edit(state, weights, bias, value, axes=None):
    """The smallest change of `state` that makes the linear read-out decode `value`. Without `axes` that is the
    Euclidean minimum, which is the wrong objective for an anisotropic state: pass the whitened or the
    difference-of-means axes (probing/linear_readout.py) to steer along directions the states actually use."""
    delta_y = value - (state @ weights + bias)
    if axes is None:
        return delta_y @ np.linalg.pinv(weights)
    gram = axes.T @ weights
    if np.linalg.matrix_rank(gram) < gram.shape[0]:
        raise ValueError("the steering axes do not span the read-out")
    return np.atleast_1d(np.linalg.solve(gram.T, np.atleast_1d(delta_y))) @ axes.T


def erase_projector(weights, cov):
    """The projector that removes everything a linear read-out can see, changing the state as little as possible in
    the metric the states actually live in. This is the LEACE eraser (Belrose et al., 2023) written out: their
    Sigma^1/2 P_{Sigma^-1/2 Sigma_xz} Sigma^-1/2 reduces, for read-out weights W whose cross-covariance is
    Sigma_xz = Sigma W, to

        P = A (W' A)^-1 W',   A = Sigma W,

    an oblique projector, not an orthogonal one: W' P = W', so W' (c - P (c - mean)) = W' mean for every state, while
    the state moves along the directions it actually varies on. Erasing orthogonally would leave the training
    distribution and a behavioural loss could not be attributed to the information removed.
    """
    axes = cov @ weights
    return axes @ np.linalg.solve(weights.T @ axes, weights.T)


def axes_projector(axes, weights):
    """P = A (W' A)^-1 W': moves a state only along the columns of `axes` and changes the read-out W exactly as the full
    difference does (W' P = W'). With A = cov W this is erase_projector; with difference-of-means axes it exchanges the
    read-out's value along those axes instead."""
    gram = weights.T @ axes
    if np.linalg.matrix_rank(gram) < gram.shape[0]:
        raise ValueError("the axes do not span the read-out")
    return axes @ np.linalg.solve(gram, weights.T)


def edit_geometry(readout, state_stats, readout_h, state_stats_h):
    """The read-out and state statistics an edit of h must use: h's own.

    The steering axes, the whitened dose and the placebo all come from these, so taking them from c while writing h
    steers along the wrong directions and measures the dose in the wrong metric. Until 2026-09-18 --edit-state h did
    exactly that.
    """
    if readout_h is None or state_stats_h is None:
        raise ValueError("--edit-state h needs --readout-h and the state statistics saved with it")
    return readout_h, state_stats_h


def blind_projector(weights, cov, rng):
    """A rank-matched subspace that carries none of the read-out's value: the control the interchange's subspace mode
    is read against. Drawing a random read-out instead (random_projector) is not enough - its subspace is oblique and
    in about a tenth of the draws it hands over as much of the target as the read-out's own axes do, which would put
    the control's own water transfer into the contrast.

    The axes are drawn in the orthogonal complement of W, so W' A = 0 and therefore W' P = 0: the exchange moves the
    state by as much as the read-out's own projector does, and moves what the read-out sees by exactly nothing."""
    q = np.linalg.svd(weights, full_matrices=True)[0][:, weights.shape[1]:]     # basis of the complement of W
    axes = q @ rng.standard_normal((q.shape[1], weights.shape[1]))
    dual = np.linalg.solve(cov, axes)
    gram = dual.T @ axes
    if np.linalg.matrix_rank(gram) < gram.shape[0]:
        raise ValueError("the drawn axes are degenerate")
    return axes @ np.linalg.solve(gram, dual.T)


def random_projector(rank, cov, rng):
    """The placebo for erasure: the same construction on a random read-out of the same rank, so it removes a
    comparable amount of the state in the same geometry while carrying no information about the target."""
    return erase_projector(rng.standard_normal((len(cov), rank)), cov)


def _project(shift, direction):
    """Signed component of an intended-displacement change along a logged direction, in tiles per step."""
    if direction is None:
        return ""
    d = np.asarray(direction, dtype=np.float64).reshape(-1)[:2]
    length = np.linalg.norm(d)
    return "" if length == 0 else float(np.asarray(shift, dtype=np.float64) @ (d / length))


def mahalanobis(delta, cov):
    """Length of `delta` in standard deviations of the training states: sqrt(delta' Sigma^-1 delta)."""
    return float(np.sqrt(max(float(delta @ np.linalg.solve(cov, delta)), 0.0)))


def subspace_edit(delta, weights, cov, rng, chol=None):
    """The placebo for a value install: a change of the same whitened length, confined to a subspace of the same rank
    as the read-out's and drawn in its complement, so it carries no information about the target.

    A random direction in all 64 dimensions (random_edit) is matched in length and in nothing else. Measured on
    Structured Big, a rotation of the water code left agents mildly approaching their own remembered water (+0.22 of
    a cosine at step 4) while a scatter placebo of the same whitened length sent them away from it (-0.75). The
    contrast between them is then mostly the difference between an on-manifold edit and an off-manifold one, which is
    not the comparison any of these experiments is about.
    """
    projector = blind_projector(weights, cov, rng)
    direction = projector @ random_edit(delta, cov, rng, chol)
    length = mahalanobis(direction, cov)
    if length <= 0:
        raise ValueError("the drawn placebo subspace collapsed")
    return direction * (mahalanobis(delta, cov) / length)


def random_edit(delta, cov, rng, chol=None):
    """The placebo for the edit experiment: a random direction of the same length as `delta` - measured in standard
    deviations of the training states, not in raw Euclidean length.

    Matching the Euclidean norm is wrong once the treated edit is steered along the whitened axes: a random
    direction of equal Euclidean length reaches much further out of the distribution, so the placebo becomes the
    more disruptive arm and the contrast flatters the treatment on every outcome. Drawing the placebo as L g, with
    L the Cholesky factor of the state covariance, gives it whitened length ||g||, which is then set to the treated
    edit's."""
    factor = np.linalg.cholesky(cov) if chol is None else chol
    g = rng.standard_normal(delta.shape)
    return factor @ g / np.linalg.norm(g) * mahalanobis(delta, cov)


class InterventionRollout(EpisodeCollector):
    """Rollouts with one intervention per agent and episode; writes one CSV row per intervened agent."""

    def __init__(self, experiment, follow_steps, min_distance, min_age, low_level, high_level, rotation, readout,
                 intervention_seed, intervene_prob, needs, edit_target="water_offset", shift_cells=5,
                 level_value=90.0, hold_steps=0, state_stats=None, edit_state="c", match_heading=False,
                 readout_h=None, state_stats_h=None, donor_age_bins=1, balance_arms=False, eligibility="nearest_water",
                 cross_need=False, patch_steps=0, patch_value=None, replay=False, edit_scheme="after_step",
                 fade_hold=None,
                 sham_hold=False, freeze_actions=False, max_whitened=10.0, body_sigmas=BODY_SIGMAS,
                 lead_steps=4, max_path_collinearity=None, require_approach=False, approach_margin=0.5,
                 max_distance=None, shadow_gap_log=None,
                 body_direction=-1.0, **kwargs):
        super().__init__(**kwargs)
        if self.memoryless:
            raise ValueError("a memoryless control carries no state between steps, so there is nothing to edit or "
                             "follow; it is probed and its behaviour read, not intervened on")
        if eligibility not in ELIGIBILITY:
            raise ValueError(f"eligibility must be one of {ELIGIBILITY}, got {eligibility!r}")
        if eligibility == "oasis_departure" and experiment != "edit":
            raise ValueError("--eligibility oasis_departure is implemented for the edit experiment only")
        if eligibility in ("home_trip", "on_trip") and experiment not in ("edit", "swap", "interchange", "obs_patch",
                                                                          "fade", "body"):
            raise ValueError(f"--eligibility {eligibility} is not implemented for {experiment}")
        if cross_need and (experiment not in ("swap", "interchange") or len(set(needs)) != 2):
            raise ValueError("--cross-need needs --experiment swap or interchange and exactly two --needs")
        if (experiment == "obs_patch") != (patch_steps > 0 and patch_value is not None):
            raise ValueError("--patch-steps (> 0) and --patch-value belong to --experiment obs_patch, and it needs both")
        if experiment == "interchange" and (readout is None or readout_h is None or state_stats is None
                                            or state_stats_h is None):
            raise ValueError("interchange needs read-outs of the same target on c (--readout) and h (--readout-h)")
        check_hold(experiment, hold_steps, fade_hold, edit_state)
        self.fade_hold = fade_hold
        self.shadow_gap_log = shadow_gap_log
        if shadow_gap_log is not None:
            if fade_hold != "shadow":
                raise ValueError("--shadow-gap-log records the checks of a shadow hold: it needs --fade-hold shadow")
            with open(shadow_gap_log, "w") as fh:
                fh.write("episode,agent,step,arm,gap,unit,shadow,cell,shadow_max_abs,abs_gap_max\n")
        self.skipped_events = 0   # fade events skipped for every arm because one arm's write would exceed the cap
        self.skipped_marginal = 0  # body events of the marginal arm skipped because the drawn level is over the cap
        if edit_scheme not in EDIT_SCHEMES:
            raise ValueError(f"edit_scheme must be one of {EDIT_SCHEMES}, got {edit_scheme!r}")
        if edit_scheme == "prev_h_and_c":
            if experiment not in ("edit", "interchange") or edit_state != "c":
                raise ValueError("--edit-scheme prev_h_and_c needs --experiment edit or interchange with --edit-state c")
            if readout_h is None or state_stats_h is None or readout_h[2] is None:
                raise ValueError("--edit-scheme prev_h_and_c needs --readout-h (same target, steer whitened or dim)")
        if sham_hold and (experiment != "edit" or hold_steps <= 0):
            raise ValueError("--sham-hold is an arm of the held edit experiment: it needs --experiment edit "
                             "and --hold-steps > 0")
        check_path_target(experiment, edit_target, eligibility, fade_hold, require_approach, max_path_collinearity)
        self.resource = None if edit_target in PATH_TARGETS else TARGET_RESOURCE.get(edit_target, "water")
        # pre_return reads whichever site memory the resource names (the drinks or the meals), so it takes either;
        # every other rule is tied to one resource.
        if eligibility != "pre_return" and (eligibility == "nearest_foliage") != (self.resource == "foliage"):
            raise ValueError("--eligibility nearest_foliage and --edit-target foliage_offset go together "
                             "(only pre_return takes either resource)")
        self.sham_hold = sham_hold
        if eligibility == "pre_return" and not replay:
            raise ValueError("--eligibility pre_return needs --replay: the apex comes from the unintervened run")
        if eligibility == "trip_turn":
            if not replay:
                raise ValueError("--eligibility trip_turn needs --replay: the trips come from the unintervened run")
            if self.resource != "water":
                raise ValueError("--eligibility trip_turn follows trips from the main water: it needs a water target")
            if max_distance is not None or require_approach or max_path_collinearity is not None:
                raise ValueError("--eligibility trip_turn fixes its event from the trip: --max-distance, "
                                 "--require-approach and --max-path-collinearity would drop drawn trips")
        if freeze_actions and not replay:
            raise ValueError("--freeze-actions replays the natural episode's actions: it needs --replay")
        if freeze_actions and experiment not in ("edit", "erase", "interchange"):
            raise ValueError("--freeze-actions is for the state experiments (edit, erase, interchange)")
        self.freeze_actions = freeze_actions
        if max_whitened <= 0:
            raise ValueError(f"--max-whitened must be positive, got {max_whitened}")
        self.max_whitened = max_whitened
        if max_path_collinearity is not None and not 0 < max_path_collinearity <= 1:
            raise ValueError(f"--max-path-collinearity must be in (0, 1], got {max_path_collinearity}")
        self.max_path_collinearity = max_path_collinearity
        self.require_approach = bool(require_approach)
        if approach_margin < 0:
            raise ValueError(f"--approach-margin must be >= 0, got {approach_margin}")
        self.approach_margin = float(approach_margin)
        # Homing has a range. At matched distance the approach rate is about 18 % within 5 tiles and falls to
        # 2-4 % beyond, on both a dense and a sparse pilot; even thirsty agents on the dense pilot drop from 0.587
        # (2-5 tiles) to 0.241 (5-9) to 0.016 (9-20). An edit fired outside that range is spent on an agent that
        # was never going to the cell anyway.
        if max_distance is not None and max_distance <= min_distance:
            raise ValueError(f"--max-distance {max_distance} must exceed --min-distance {min_distance}")
        self.max_distance = max_distance
        self.body_sigmas = tuple(float(v) for v in body_sigmas)
        self.body_direction = float(body_direction)
        self._level_pool = deque(maxlen=20000)
        if experiment == "body":
            if edit_target != "water_level":
                raise ValueError("the body experiment edits a decoded body level: use --edit-target water_level")
            if len(self.body_sigmas) < 2 or min(self.body_sigmas) != 0.0:
                raise ValueError("--body-sigmas needs at least two doses and must start at 0 (the untouched arm)")
            if sorted(self.body_sigmas) != list(self.body_sigmas):
                raise ValueError("--body-sigmas must be increasing, so the largest is the blind arm's dose")
            if self.body_direction == 0:
                raise ValueError("--body-direction must be non-zero: it is the sign of the level change")
        self._natural_actions, self._episode_actions = {}, {}
        self._natural_decoded, self._episode_decoded = {}, {}
        self.edit_scheme = edit_scheme
        self.state_cov_h = None if state_stats_h is None else state_stats_h[0]
        self.state_chol_h = None if self.state_cov_h is None else np.linalg.cholesky(self.state_cov_h)
        self._moves = {}
        self.cross_need, self.patch_steps, self.patch_value, self.replay = cross_need, patch_steps, patch_value, replay
        self.lead_steps, self._natural_apex, self._trip_turn = lead_steps, {}, {}
        self._record_only, self._natural_track, self._track = False, {}, {}
        # pre_return reads the main water as home_trip does (home_trip_target): the fade at the turn home (20 Oct)
        if edit_target == "home_offset" and eligibility not in ("oasis_departure", "home_trip", "pre_return", "on_trip",
                                                                "trip_turn"):
            raise ValueError("--edit-target home_offset needs --eligibility oasis_departure, home_trip, pre_return, "
                             "on_trip or trip_turn")
        if eligibility == "oasis_departure" and edit_target != "home_offset":
            raise ValueError("--eligibility oasis_departure needs --edit-target home_offset")
        self.eligibility = eligibility
        if eligibility == "on_trip" and min_distance < TRIP_MIN_DISTANCE:
            raise ValueError(f"--eligibility on_trip needs --min-distance >= {TRIP_MIN_DISTANCE}: nearer, an agent that "
                             f"has just left is on a trip in hindsight but not yet on its life so far")
        self._drinks, self._eats, self._previous, self.foliage_cells = {}, {}, {}, set()
        if experiment not in EXPERIMENTS:
            raise ValueError(f"experiment must be one of {EXPERIMENTS}, got {experiment!r}")
        if experiment == "transplant" and (readout_h is None or state_stats_h is None):
            raise ValueError("transplant erases the memory from both LSTM tensors: it needs --readout-h as well")
        if experiment in ("edit", "erase", "transplant", "fade", "body") and readout is None:
            raise ValueError(f"the {experiment} experiment needs --readout (probing/linear_readout.py --save-readout)")
        if experiment in ("erase", "edit", "transplant", "fade", "body") and state_stats is None:
            raise ValueError(f"{experiment} needs the state statistics saved with the read-out")
        self.experiment, self.follow_steps = experiment, follow_steps
        self.min_distance, self.min_age = min_distance, min_age
        self.low_level, self.high_level = low_level, high_level
        self.rotation = ROTATIONS[rotation]
        self.readout = readout
        self.rng = np.random.default_rng(intervention_seed)
        # Intervening at the first eligible tick catches agents early in life, when they are still sated: sample the
        # moment instead, so thirsty states (which appear later) are represented.
        self.intervene_prob = intervene_prob
        self.needs = needs
        self.last_ticks = 0
        self.edit_target, self.shift_cells, self.level_value = edit_target, shift_cells, level_value
        self.hold_steps = hold_steps
        self.match_heading = match_heading
        self.balance_arms = balance_arms
        self.arm_counts = {need: {name: 0 for name, _, _ in ARMS} for need in NEEDS + ("cross",)}  # per need class
        self.mode_counts = {mode: 0 for mode in INTERCHANGE_MODES}
        self.donor_age_bins = donor_age_bins
        # Interventions are written between the LSTM and the move head, not into the state the policy returns.
        self.before_head = BeforeHead(self.policy.policy.recurrent)
        # The action head reads the LSTM *output* h, not the cell state c (pufferlib RecurrentWrapper passes
        # `hidden` to decode_actions). Editing c can only reach behaviour at the next tick, through the forget gate
        # and through h = o * tanh(c), which saturates - so which tensor is written is not a detail.
        self.slot = {"h": 0, "c": 1, "both": 1}[edit_state]
        if edit_state == "h" and experiment in ("edit", "fade", "body"):
            readout, state_stats = edit_geometry(readout, state_stats, readout_h, state_stats_h)
        self.state_cov, self.state_mean = state_stats if state_stats is not None else (None, None)
        self.state_chol = None if self.state_cov is None else np.linalg.cholesky(self.state_cov)
        self.erase_projector = None if experiment != "erase" else erase_projector(readout[0], self.state_cov)
        if experiment == "transplant":
            # The memory has to be removed from both tensors: h is recomputed from c at every step, so erasing only
            # h would be undone at once, and erasing only c would leave the transplanted h driving the next action.
            self.slot = 1  # persistence of the installed memory is tracked in c, where it has to survive
            self.transplant_readouts = {0: (readout_h[0], state_stats_h[0], state_stats_h[1]),
                                        1: (readout[0], self.state_cov, self.state_mean)}
            self.memory_projectors = {slot: (erase_projector(w, cov), mean)
                                      for slot, (w, cov, mean) in self.transplant_readouts.items()}
        self.readout_h = readout_h
        if experiment == "interchange":
            # exchanged along the read-out's steering axes: whitened (cov W, the LEACE subspace) or the difference of
            # means saved with the read-out (--steer dim); pinv is not a subspace of the states' own geometry
            if readout[2] is None or readout_h[2] is None:
                raise ValueError("interchange needs --steer whitened or dim")
            self.interchange_projectors = {0: axes_projector(readout_h[2], readout_h[0]),
                                           1: axes_projector(readout[2], readout[0])}
        self.both_readouts = None
        if experiment == "erase" and edit_state == "both":
            # The regeneration experiment: erase what the linear read-outs see from h and c at once, without holding,
            # and watch whether the recurrence rebuilds it. Erasing one tensor would be refilled from the other at the
            # very next step and say nothing about the nonlinear residue.
            if readout_h is None or state_stats_h is None:
                raise ValueError("erasing from both tensors needs --readout-h as well")
            self.both_readouts = {0: (readout_h[0], state_stats_h[0], state_stats_h[1]),
                                  1: (readout[0], self.state_cov, self.state_mean)}
            self.memory_projectors = {slot: (erase_projector(w, cov), mean)
                                      for slot, (w, cov, mean) in self.both_readouts.items()}

    def _path_separable(self, offset, path):
        """Is the remembered cell in a different direction from where the agent came from?

        It usually is not. "The nearest water seen earlier in the life" is overwhelmingly a place the agent has
        already visited and left, so the offset to it points back along the recent path: on Structured Big the
        cosine between them has a median of 0.98 and exceeds 0.8 in 93 % of events. An edit along the water
        read-out's axes is then nearly an edit along the path code's, and the blind arm cannot separate them - it
        controls for how hard we wrote, not for which variable. Only about 1 % of events tell the two apart.

        With --max-path-collinearity the edit fires only where they do, which makes that 1 % the sample instead of
        drowning it. direction_context has said where to look since the start: old sightings are where water
        direction and recent path decorrelate.
        """
        if self.max_path_collinearity is None:
            return True
        if path is None or len(path) <= PATH_STEPS[0]:
            return False                      # too young to have a path: cannot show separation, so do not claim it
        back = np.asarray(path[-1 - PATH_STEPS[0]], dtype=np.float64) - np.asarray(path[-1], dtype=np.float64)
        o = np.asarray(offset, dtype=np.float64)
        n_back, n_o = np.linalg.norm(back), np.linalg.norm(o)
        if n_back == 0 or n_o == 0:
            return False                      # standing still, or standing on the cell: no directions to compare
        return abs(float(o @ back) / (n_back * n_o)) <= self.max_path_collinearity

    def _approaching(self, offset, path):
        """Is the agent currently closing on the remembered cell?

        Most events are the opposite: 73-81 % are departures, because the remembered cell is a place the agent has
        already left. Intervening there means the target is behind the agent and momentum carries it further away,
        so momentum and the memory predict the same thing and the blind arm cannot separate them.

        Conditioning on approach reverses that. The cell is ahead, so momentum predicts the agent keeps going
        towards it, and an edit that makes it lose the goal is working *against* momentum rather than riding on it.
        It is also the behaviour we actually care about: an agent heading somewhere on purpose.

        Where this is worth doing is not where the code is strongest. On the dense structured pilot thirst raises
        the approach rate from 5.4 % when fed to 22.4 %; on Structured Big, where the read-out is far stronger,
        thirst does not raise it at all (10.3 % against 11.3 % hungry) - those agents rarely return to water they
        remember, so there is no goal in progress to interrupt.
        """
        if not self.require_approach:
            return True
        if path is None or len(path) <= PATH_STEPS[0]:
            return False
        back = np.asarray(path[-1 - PATH_STEPS[0]], dtype=np.float64) - np.asarray(path[-1], dtype=np.float64)
        o = np.asarray(offset, dtype=np.float64)
        # `offset` is the cell relative to now; `offset - back` is the same cell relative to where the agent was
        return float(np.linalg.norm(o)) < float(np.linalg.norm(o - back)) - self.approach_margin

    def _target_available(self, event):
        """Does the cell this event is about still carry its resource? True for water, which never depletes."""
        if self.resource != "foliage":
            return True
        start, own = event.get("start"), event.get("own")
        if start is None or own is None or not np.all(np.isfinite(np.asarray(own, dtype=np.float64))):
            return False
        cell = (int(round(start[0] + own[0])), int(round(start[1] + own[1])))
        return cell not in self._depleted()

    def _draw_trip_turns(self, ep):
        """{agent: (event age, trip)} on the unintervened run just recorded (trip_turn_choice), one draw per agent in
        agent order from a generator seeded by the collection seed and the episode."""
        rng = np.random.default_rng([self.collection_seed, ep, TRIP_TURN_STREAM])
        out = {}
        for aid in sorted(self._track):
            track, life = self._track[aid], self._vitals_track.get(aid, [])
            chosen = trip_turn_choice(track, life, self._tiles, self.lead_steps,
                                      lambda age: self._admissible(track[age], life[age], age) is not None, rng)
            if chosen is not None:
                out[aid] = chosen
        return out

    def _admissible(self, position, vitals, age):
        """The agent's need class when every rule may intervene on it here, else None: a need class in --needs, at
        least --min-age, and the experiment's resource out of view (trip_turn checks its drawn step with it too)."""
        need = need_class(vitals, self.low_level, self.high_level)
        if need is None or need not in self.needs or age < self.min_age:
            return None
        if self.resource is not None:
            in_view = self.foliage_cells if self.resource == "foliage" else self.water_cells
            if any(abs(r - position[0]) <= VIEW_RADIUS and abs(c - position[1]) <= VIEW_RADIUS for r, c in in_view):
                return None  # the resource is in view: the agent does not need its memory
        return need

    def _eligible(self, aid, seen, position, vitals, age, heading=(0, 0), seen_foliage=None, path=None):
        """(need, offset, distance, age, heading) when the agent may be intervened on now, else None. The offset is to
        the nearest remembered cell of the experiment's resource - water by default, foliage with --eligibility
        nearest_foliage - or with --eligibility home_trip to the home water on a trip."""
        need = self._admissible(position, vitals, age)
        if need is None:
            return None
        if self.eligibility == "walking":
            # Where it stood 8 steps ago, for an agent that actually got somewhere: below --min-distance (Manhattan)
            # there is no trace worth removing, and standing agents would dilute every outcome.
            if path is None or len(path) < 9:
                return None
            offset = np.asarray(path[-9], dtype=np.float64) - np.asarray(path[-1], dtype=np.float64)
            distance = int(np.abs(offset).sum())
            if distance < self.min_distance:
                return None
        elif self.eligibility == "nearest_foliage":
            offset, distance = nearest_remembered(seen_foliage, position)
            if offset is None or distance < self.min_distance:
                return None
        elif self.eligibility in ("home_trip", "on_trip"):
            offset, distance = home_trip_target(self._drinks[aid], position, self.min_distance)
            if offset is None:
                return None
        elif self.eligibility == "pre_return":
            apex = getattr(self, "_natural_apex", {}).get(aid)
            if apex is None or age != apex - self.lead_steps:
                return None                            # fires once per agent, lead_steps before it turns around
            sites = self._eats if self.resource == "foliage" else self._drinks
            offset, distance = home_trip_target(sites[aid], position, 0)
            if offset is None:
                return None
        elif self.eligibility == "trip_turn":
            chosen = self._trip_turn.get(aid)
            if chosen is None or age != chosen[0]:
                return None                            # fires once per agent, lead_steps before its drawn trip turns
            # The main water read here is the replay's; it is the drawn trip's wherever the replay repeats the
            # unintervened run up to this step (replay_prefix_ok; the trip's cell is logged to check it).
            offset, distance = home_trip_target(self._drinks[aid], position, 0)
            if offset is None:
                return None
        elif self.eligibility == "oasis_departure":
            offset, distance = oasis_departure_target(self._drinks[aid], self._previous.get(aid), position,
                                                      self.foliage_cells)
            if offset is None:
                return None
        else:
            offset, distance = nearest_remembered(seen, position)
            if offset is None or distance < self.min_distance:
                return None
        if self.max_distance is not None and distance > self.max_distance:
            return None
        if not self._path_separable(offset, path):
            return None
        if not self._approaching(offset, path):
            return None
        if self.eligibility == "on_trip":   # last: the costliest check
            trip = open_trip_start(self._track[aid], self._vitals_track[aid], self._tiles)
            if trip is None:
                return None
            if trip[1] != tuple(self._drinks[aid].home()[0]):
                raise RuntimeError(f"agent {aid} at age {age}: the open trip's main water {trip[1]} is not the "
                                   f"current one {self._drinks[aid].home()[0]}")
            self._trip_start[aid] = trip[0]
        return need, offset, distance, age, heading

    def _pairs(self, eligible):
        """[(arm, i, j)]: direction-arm pairs within one need class, or across the two with --cross-need."""
        stratum = lambda info: match_bin(info[2], info[3]) + ((heading_bin(info[4]),) if self.match_heading else ())
        out = []
        if self.cross_need:
            arms = pair_across_needs({aid: (info[0], info[1]) for aid, info in eligible.items()},
                                     {aid: stratum(info) for aid, info in eligible.items()},
                                     self.arm_counts["cross"] if self.balance_arms else None,
                                     needs=tuple(self.needs))
            for arm, pairs in arms.items():
                self.arm_counts["cross"][arm] += len(pairs)
                out += [(arm, i, j) for i, j in pairs]
            return out
        for need in NEEDS:
            group = {aid: info[1] for aid, info in eligible.items() if info[0] == need}
            strata = {aid: stratum(info) for aid, info in eligible.items() if info[0] == need}
            arms = pair_by_direction(group, strata, self.arm_counts[need] if self.balance_arms else None)
            for arm, pairs in arms.items():
                self.arm_counts[need][arm] += len(pairs)
                out += [(arm, i, j) for i, j in pairs]
        return out

    def _pair_events(self, state, eligible, arm, i, j, **extra):
        """The two event dicts of one pair (each agent is the other's donor)."""
        return [{"agent": a, "arm": arm, "need": eligible[a][0], "donor_need": eligible[b][0], "own": eligible[a][1],
                 "injected": eligible[b][1], "distance": eligible[a][2], "donor": b,
                 "heading": eligible[a][4], "donor_heading": eligible[b][4],
                 "context": getattr(self, "_context", {}).get(a),
                 "donor_context": getattr(self, "_context", {}).get(b),
                 "edit_norm": float(np.linalg.norm(state[self.slot][:, a - 1].cpu().numpy()
                                                   - state[self.slot][:, b - 1].cpu().numpy())), **extra}
                for a, b in ((i, j), (j, i))]

    def _next_mode(self):
        """The least used interchange mode, so the modes stay balanced over a run."""
        mode = min(INTERCHANGE_MODES, key=lambda m: (self.mode_counts[m], INTERCHANGE_MODES.index(m)))
        self.mode_counts[mode] += 1
        return mode

    def _interchange_projector(self, slot, mode):
        """The projector whose subspace a pair exchanges: the read-out's own steering axes, or - for the rank-matched
        control - those of a random read-out, drawn fresh for every pair in the same geometry. Without this control a
        subspace effect could be about exchanging any two dimensions rather than about the target."""
        if mode != "random_subspace":
            return self.interchange_projectors[slot]
        weights = (self.readout_h if slot == 0 else self.readout)[0]
        cov = self.state_cov_h if slot == 0 else self.state_cov
        return blind_projector(weights, cov, self.rng)

    def _apply_interchange(self, state, eligible):
        """Exchange the read-out subspace (or its complement, or a random subspace of the same rank) of paired agents
        in h and c; returns event dicts."""
        events = []
        for arm, i, j in self._pairs(eligible):
            mode = self._next_mode()
            before = {a: (self._decode(state, a), self._decode_h(state, a)) for a in (i, j)}
            pair = self._pair_events(state, eligible, arm, i, j, mode=mode)
            # The state each agent had before any exchange, so the hybrid it ends up with can be checked against
            # the states the policy was trained on. A swap writes values the policy itself produced, but the
            # *combination* - this agent's 62 dimensions beside a donor's 2 - is one it may never have held.
            natural = {a: self._state_plausibility(state[self.slot][:, a - 1].cpu().numpy().reshape(-1)
                                                   .astype(np.float64)) for a in (i, j)}
            for slot in sorted(self.interchange_projectors):
                projector = self._interchange_projector(slot, mode)
                a = state[slot][:, i - 1].cpu().numpy().reshape(-1).astype(np.float64)
                b = state[slot][:, j - 1].cpu().numpy().reshape(-1).astype(np.float64)
                new_a, new_b = interchange_states(a, b, projector, mode)
                for aid, value in ((i, new_a), (j, new_b)):
                    state[slot][:, aid - 1] = torch.as_tensor(value.reshape(state[slot][:, aid - 1].shape),
                                                              dtype=state[slot].dtype, device=state[slot].device)
            for event in pair:
                a = event["agent"]
                event.update(decoded_before=before[a][0], decoded_h_before=before[a][1],
                             decoded_after=self._decode(state, a), decoded_h_after=self._decode_h(state, a),
                             natural_mahalanobis=natural[a],
                             state_mahalanobis=self._state_plausibility(
                                 state[self.slot][:, a - 1].cpu().numpy().reshape(-1).astype(np.float64)),
                             hold_value=None, hold_delta=None)
            events += pair
        return events

    # ------------------------------------------------------------------ edit scheme prev_h_and_c
    def _prev_target(self, event):
        """The value a held edit installs in h_{t-1}: the installed value at the previous follow step."""
        before = event["steps"][-2] if len(event["steps"]) >= 2 else (0, 0)
        return held_target({**event, "steps": [before]})

    def _write_h_prev(self, state, aid, value):
        state[0][:, aid - 1] = torch.as_tensor(value.reshape(state[0][:, aid - 1].shape), dtype=state[0].dtype,
                                               device=state[0].device)

    def _stage_edit_prev(self, previous, eligible):
        """Before the step: draw the arm, install the counterfactual in h_{t-1} (treated) or a random h edit of the same
        whitened length (placebo); returns staged events completed after the step."""
        w_h, b_h, axes_h = self.readout_h
        staged = []
        for aid, (need, offset, distance, _, _) in sorted(eligible.items()):
            h_prev = previous[0][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            decoded = h_prev @ w_h + b_h
            arm = "treated" if self.rng.random() < 0.5 else "placebo"
            target_prev, expected = self._counterfactual(decoded, offset)
            delta_h = min_norm_edit(h_prev, w_h, b_h, target_prev, axes_h)
            if arm == "placebo":
                delta_h = random_edit(delta_h, self.state_cov_h, self.rng, self.state_chol_h)
            self._write_h_prev(previous, aid, h_prev + delta_h)
            move = np.asarray(self._moves.get(aid, (0, 0)), dtype=np.float64)
            sign = HOLD_MOVEMENT_SIGN[self.edit_target]
            target = np.asarray(target_prev, dtype=np.float64) + sign * move[:np.size(target_prev)]
            pad = lambda v: np.asarray(v).reshape(-1)[:2] if np.asarray(v).size >= 2 else np.array([float(np.asarray(v)), np.nan])
            staged.append({"agent": aid, "arm": arm, "need": need, "own": offset, "injected": pad(expected),
                           "distance": distance, "donor": -1, "hold_sign": sign, "virtual_target": target,
                           "hold_value": target if arm == "treated" else None, "hold_delta_h": delta_h,
                           "decoded_h_before": pad(decoded), "edit_whitened_h": mahalanobis(delta_h, self.state_cov_h),
                           "context": getattr(self, "_context", {}).get(aid)})
        return staged

    def _complete_edit_after(self, state, staged):
        """After the step: set c_t along the c read-out (treated) or add a random c edit of the treated length (placebo),
        derive h_t from it."""
        weights, bias, axes = self.readout
        for event in staged:
            aid = event["agent"]
            cell = state[1][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            decoded = cell @ weights + bias
            delta = min_norm_edit(cell, weights, bias, event["virtual_target"], axes)
            if event["arm"] == "placebo":
                delta = random_edit(delta, self.state_cov, self.rng, self.state_chol)
            self._write(state, aid, cell + delta)
            pad = lambda v: np.asarray(v).reshape(-1)[:2] if np.asarray(v).size >= 2 else np.array([float(np.asarray(v)), np.nan])
            event.update(decoded_before=pad(decoded), decoded_after=pad((cell + delta) @ weights + bias),
                         decoded_h_after=self._decode_h(state, aid), edit_norm=float(np.linalg.norm(delta)),
                         edit_whitened=mahalanobis(delta, self.state_cov), hold_delta=delta)
        return staged

    def _reapply_prev(self, previous, event):
        """Held edit before the step: h_{t-1} to the previous follow step's installed value (placebo: its h step)."""
        w_h, b_h, axes_h = self.readout_h
        aid = event["agent"]
        h_prev = previous[0][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
        if event["hold_value"] is not None:
            delta_h = min_norm_edit(h_prev, w_h, b_h, self._prev_target(event), axes_h)
        else:
            delta_h = event["hold_delta_h"]
        step_dose_h = mahalanobis(delta_h, self.state_cov_h)
        self._check_step_dose("held_whitened_h", step_dose_h, event)
        event["held_whitened_h"] = event.get("held_whitened_h", 0.0) + step_dose_h
        self._write_h_prev(previous, aid, h_prev + delta_h)

    def _stage_interchange_prev(self, previous, eligible):
        """Before the step: pair the agents and exchange the h_{t-1} subspace (or its complement)."""
        staged = []
        for arm, i, j in self._pairs(eligible):
            mode = self._next_mode()
            a = previous[0][:, i - 1].cpu().numpy().reshape(-1).astype(np.float64)
            b = previous[0][:, j - 1].cpu().numpy().reshape(-1).astype(np.float64)
            new_a, new_b = interchange_states(a, b, self._interchange_projector(0, mode), mode)
            self._write_h_prev(previous, i, new_a)
            self._write_h_prev(previous, j, new_b)
            staged.append((arm, i, j, mode))
        return staged

    def _complete_interchange_after(self, state, eligible, staged):
        """After the step: exchange the c_t subspace (or complement) of the staged pairs and derive h_t from it."""
        events = []
        for arm, i, j, mode in staged:
            before = {a: self._decode(state, a) for a in (i, j)}
            pair = self._pair_events(state, eligible, arm, i, j, mode=mode)
            a = state[1][:, i - 1].cpu().numpy().reshape(-1).astype(np.float64)
            b = state[1][:, j - 1].cpu().numpy().reshape(-1).astype(np.float64)
            new_a, new_b = interchange_states(a, b, self._interchange_projector(1, mode), mode)
            self._write(state, i, new_a)
            self._write(state, j, new_b)
            for event in pair:
                agent = event["agent"]
                event.update(decoded_before=before[agent], decoded_after=self._decode(state, agent),
                             decoded_h_after=self._decode_h(state, agent), hold_value=None, hold_delta=None)
            events += pair
        return events

    def _obs_patch_events(self, eligible, vitals):
        """One event per eligible agent with a patch arm drawn in turn (fewest so far); the patch itself is written
        into the observation by the rollout loop."""
        events = []
        counts = self.__dict__.setdefault("patch_counts", {arm: 0 for arm in PATCH_ARMS})
        for aid, (need, offset, distance, _, heading) in sorted(eligible.items()):
            arm = min(PATCH_ARMS, key=lambda x: (counts[x], PATCH_ARMS.index(x)))
            counts[arm] += 1
            variable = "food" if arm == "food" else "water"
            true = vitals[aid][1] if variable == "food" else vitals[aid][2]
            value = true if arm == "noop" else self.patch_value
            events.append({"agent": aid, "arm": arm, "need": need, "own": offset, "injected": offset,
                           "distance": distance, "donor": -1, "edit_norm": 0.0, "heading": heading,
                           "context": getattr(self, "_context", {}).get(aid),
                           "patch": (variable, true, value), "hold_value": None, "hold_delta": None})
        return events

    def _apply_swap(self, state, eligible):
        """Swap the states of paired agents; returns event dicts."""
        events = []
        for arm, i, j in self._pairs(eligible):
            events += self._pair_events(state, eligible, arm, i, j)
            for tensor in state:
                first = tensor[:, i - 1].clone()
                tensor[:, i - 1] = tensor[:, j - 1]
                tensor[:, j - 1] = first
        return events

    def _apply_erase_both(self, state, eligible):
        """Erase the read-out subspace from h and c together (treated) or a random subspace of the same rank from each
        (placebo). With --hold-steps 0 this is applied once, and the follow window records how much of the target the
        linear read-outs recover again at every step, next to the true remembered offset."""
        events = []
        for aid, (need, offset, distance, _, _) in sorted(eligible.items()):
            arm = "treated" if self.rng.random() < 0.5 else "placebo"
            projectors = (self.memory_projectors if arm == "treated" else
                          {slot: (random_projector(w.shape[1], cov, self.rng), mean)
                           for slot, (w, cov, mean) in self.both_readouts.items()})
            before_c, before_h = self._decode(state, aid), self._decode_h(state, aid)
            self._erase_slots(state, aid, projectors)
            events.append({"agent": aid, "arm": arm, "need": need, "own": offset, "injected": offset,
                           "distance": distance, "donor": -1, "edit_norm": 0.0,
                           "decoded_before": before_c, "decoded_after": self._decode(state, aid),
                           "decoded_h_before": before_h, "decoded_h_after": self._decode_h(state, aid),
                           "hold_value": None, "hold_delta": None,
                           "transplant_projectors": projectors})  # re-erased only while --hold-steps lasts
        return events

    def _decode_h(self, state, aid):
        """The target decoded from h with the h read-out; NaN when no h read-out was given."""
        if self.readout_h is None:
            return (float("nan"), float("nan"))
        weights, bias, _ = self.readout_h
        value = np.atleast_1d(state[0][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64) @ weights + bias)
        return (float(value[0]), float(value[1])) if value.size >= 2 else (float(value[0]), float("nan"))

    def _apply_erase(self, state, eligible):
        """Remove the read-out subspace from the state (treated) or a random subspace of the same rank drawn in the
        same geometry (placebo). Necessity: does the policy still steer by a quantity it can no longer represent?"""
        if self.both_readouts is not None:
            return self._apply_erase_both(state, eligible)
        weights, _, _ = self.readout
        events = []
        for aid, (need, offset, distance, _, _) in sorted(eligible.items()):
            arm = "treated" if self.rng.random() < 0.5 else "placebo"
            projector = (self.erase_projector if arm == "treated"
                         else random_projector(weights.shape[1], self.state_cov, self.rng))
            cell = state[self.slot][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            delta = -(projector @ (cell - self.state_mean))
            self._write(state, aid, cell + delta)
            events.append({"agent": aid, "arm": arm, "need": need, "own": offset, "injected": offset,
                           "distance": distance, "donor": -1, "edit_norm": float(np.linalg.norm(delta)),
                           "edit_whitened": mahalanobis(delta, self.state_cov),
                           "decoded_before": self._pair(cell), "decoded_after": self._pair(cell + delta),
                           "hold_value": None, "hold_delta": None, "projector": projector})
        return events

    def _apply_transplant(self, state, eligible):
        """Give an agent that has never seen water the whole state of one that has, in three arms:

          * ``treated``       - the donor state intact;
          * ``placebo``       - the donor state with its water memory LEACE-erased from h and c;
          * ``erased_random`` - the donor state with a random subspace of the same rank erased instead.

        treated minus placebo is the effect of the memory beyond everything else a state carries - position frame,
        path, age, need and the motor plan - because all of that is transplanted identically in both arms. That is
        what separates a remembered-water read-out from a transplanted heading, which a swap between two agents
        cannot do. The recipient has no memory of its own to conflict with. erased_random against treated checks
        that erasure as such is not what changes behaviour.
        """
        naive, donors = eligible["naive"], eligible["donors"]
        snapshot = [tensor.clone() for tensor in state]  # donor states before any recipient is written this tick
        events = []
        for aid, (need, age, is_naive) in sorted(naive.items()):
            donor = pick_donor(need, age, donors, self.rng, self.donor_age_bins, exclude=aid)
            if donor is None:
                continue
            arm = TRANSPLANT_ARMS[int(self.rng.integers(len(TRANSPLANT_ARMS)))]
            for slot in (0, 1):
                state[slot][:, aid - 1] = snapshot[slot][:, donor - 1]
            projectors = None
            if arm == "placebo":
                projectors = self.memory_projectors
            elif arm == "erased_random":
                projectors = {slot: (random_projector(w.shape[1], cov, self.rng), mean)
                              for slot, (w, cov, mean) in self.transplant_readouts.items()}
            before = self._pair(state[1][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64))
            if projectors is not None:
                self._erase_slots(state, aid, projectors)
            _, offset, distance, donor_age, heading = donors[donor]
            events.append({"agent": aid, "arm": arm, "need": need, "own": np.zeros(2), "injected": offset,
                           "distance": distance, "donor": donor, "edit_norm": 0.0, "donor_heading": heading,
                           "recipient_naive": int(is_naive), "recipient_age": age, "donor_age": donor_age,
                           "decoded_before": before, "decoded_after": self._decode(state, aid),
                           "hold_value": None, "hold_delta": None, "transplant_projectors": projectors})
        return events

    def _erase_slots(self, state, aid, projectors):
        for slot, (projector, mean) in projectors.items():
            vec = state[slot][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            vec = vec - projector @ (vec - mean)
            state[slot][:, aid - 1] = torch.as_tensor(vec.reshape(state[slot][:, aid - 1].shape),
                                                      dtype=state[slot].dtype, device=state[slot].device)

    def _write(self, state, aid, cell):
        state[self.slot][:, aid - 1] = torch.as_tensor(cell.reshape(state[self.slot][:, aid - 1].shape),
                                               dtype=state[self.slot].dtype, device=state[self.slot].device)
        if self.slot == 1:  # an edit of c reaches the head in the same step only through h = o * tanh(c)
            self.before_head.sync_h(state, aid - 1)

    def _pair(self, cell):
        weights, bias, _ = self.readout
        value = np.atleast_1d(cell @ weights + bias)
        return (float(value[0]), float(value[1])) if value.size >= 2 else (float(value[0]), float("nan"))

    def _decode(self, state, aid):
        return self._pair(state[self.slot][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64))

    def _reapply(self, state, event):
        """Write the same edit again, so a held intervention is not undone by one recurrent update."""
        weights, bias, axes = self.readout
        if "transplant_projectors" in event:  # only the erased arms are held; the intact donor state is left alone
            if event["transplant_projectors"] is not None:
                self._erase_slots(state, event["agent"], event["transplant_projectors"])
            return
        cell = state[self.slot][:, event["agent"] - 1].cpu().numpy().reshape(-1).astype(np.float64)
        if "projector" in event:  # erasure is re-applied by projecting again, not by repeating a fixed step
            delta = -(event["projector"] @ (cell - self.state_mean))
        elif self.fade_hold == "relative" and "fade_arm" in event:
            delta = self._relative_fade_step(cell, event)
        elif self.fade_hold == "shadow" and "fade_arm" in event:
            delta = self._shadow_fade_step(cell, event)
        elif self.fade_hold == "shadow" and "body_arm" in event:
            delta = self._shadow_body_step(cell, event)
        elif event["hold_value"] is not None:
            delta = min_norm_edit(cell, weights, bias, held_target(event), axes)
        else:
            delta = event["hold_delta"]  # erasure arms without a value: repeat the step that removed the subspace
        step_dose = mahalanobis(delta, self.state_cov)
        if ("fade_arm" in event or "body_arm" in event) and step_dose > self.max_whitened:
            # A held fade step past the cap ends that event's hold, logged; the run goes on. Arm-dependent, so the
            # analyses report the share per arm and are run with these events kept and dropped (--ended-holds).
            event["hold_ended_at"] = len(event["steps"])
            return
        self._check_step_dose("held_whitened", step_dose, event)
        event["held_whitened"] = event.get("held_whitened", 0.0) + step_dose
        self._write(state, event["agent"], cell + delta)

    def _counterfactual(self, decoded, offset):
        """The value to install and the direction the agent should take if it reads the edited quantity."""
        if self.edit_target in ("water_offset", "home_offset", "foliage_offset"):
            target = decoded @ self.rotation.T
            return target, target
        if self.edit_target == "position":
            angle = self.rng.uniform(0, 2 * np.pi)
            shift = self.shift_cells * np.array([np.cos(angle), np.sin(angle)])
            # Believing it stands `shift` away would move it along offset - shift *if* the heading to a remembered
            # cell were recomputed from the position code. The cross-talk measurement says it is not (editing the
            # position leaves the decoded water offset at slope about -0.07, where a common frame requires +1), so
            # this expected direction has no backing in our own data: read experiment D on whether behaviour changes
            # at all, not on whether it follows `injected`.
            return decoded + shift, offset - shift
        return np.full_like(decoded, self.level_value), offset  # water_level: the direction is not what changes

    def _apply_fade(self, state, eligible):
        """Remove a fraction of what the read-out sees, replacing it with the value of the average state.

        Necessity by dose-response rather than by comparison with a control perturbation. Every arm writes along the
        same axes with the same machinery and differs only in alpha, so nothing has to be equated across subspaces -
        the comparison is within one construction. A confound would have to imitate a monotone dose-response, which
        damage from writing does not. The "blind" arm is the reference for that damage: the dose of alpha = 1 moved
        into a rank-matched subspace of the read-out's complement, which removes none of the value.
        """
        weights, bias, axes = self.readout
        mean_value = np.atleast_1d(self.state_mean @ weights + bias)
        events = []
        for aid, (need, offset, distance, _, _) in sorted(eligible.items()):
            cell = state[self.slot][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            decoded = np.atleast_1d(cell @ weights + bias)
            if self._fade_worst_dose(cell, decoded, mean_value) > self.max_whitened:
                # Skipped for every arm, before the arm is drawn: the rule depends on the state only, so it removes
                # the same events from each arm instead of letting one arm (scramble, on large values) lose them.
                self.skipped_events += 1
                continue
            arms = [f"fade_{int(100 * a):03d}" for a in FADE_ALPHAS] + ["blind"]
            if self.edit_target in ROTATABLE:
                arms = arms + ["scramble"]
            arm = arms[int(self.rng.integers(len(arms)))]
            angle = float("nan")
            shadow = None
            if self.fade_hold == "shadow":   # the unedited state this step, before anything is written
                shadow = (state[0][:, aid - 1].reshape(1, -1).clone(), state[1][:, aid - 1].reshape(1, -1).clone())
            blind = None
            if arm == "blind":
                full = min_norm_edit(cell, weights, bias, mean_value, axes)
                if self.fade_hold == "shadow":
                    delta, projector = blind_offset(full, weights, self.state_cov, self.rng, self.state_chol)
                    blind = (delta, projector)
                else:
                    delta = subspace_edit(full, weights, self.state_cov, self.rng, self.state_chol)
                target = None
            elif arm == "scramble":
                # The agent's own remembered distance, pointed somewhere unrelated to its world. alpha = 1 installs
                # the *average state's* value, which is one fixed vector for every agent - so the read-out still
                # says something informative, it just says the same thing to everyone, and the agent follows it.
                # Alignment with the true cell then falls to a geometric constant rather than to zero. A per-event
                # random rotation destroys the correspondence between representation and world while leaving the
                # magnitude, the subspace, the dose and the machinery untouched, so the null is exactly zero.
                angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
                c_, s_ = np.cos(angle), np.sin(angle)
                target = np.atleast_1d(decoded)[:2] @ np.array([[c_, s_], [-s_, c_]])
                delta = min_norm_edit(cell, weights, bias, target, axes)
            else:
                alpha = FADE_ALPHAS[arms.index(arm)]
                target = (1.0 - alpha) * decoded + alpha * mean_value
                delta = min_norm_edit(cell, weights, bias, target, axes)
            edited = cell + delta
            self._write(state, aid, edited)
            pad = lambda v: np.asarray(v).reshape(-1)[:2] if np.asarray(v).size >= 2 else np.array(
                [float(np.asarray(v)), np.nan])
            # What was installed, not what the agent had. Logging `offset` here made move_toward_injected an alias
            # for move_toward_own, which is harmless for the alpha ladder - fade scales the agent's own value, so
            # the two are collinear by construction - but wrong for the scramble arm, which installs a rotation.
            # blind writes into the read-out's complement and installs nothing, so its decoded value is unchanged.
            installed = offset if target is None else pad(target)
            events.append({"agent": aid, "arm": arm, "need": need, "own": offset, "injected": installed,
                           "distance": distance, "donor": -1, "edit_norm": float(np.linalg.norm(delta)),
                           "edit_whitened": mahalanobis(delta, self.state_cov),
                           "decoded_before": pad(decoded), "decoded_after": pad(edited @ weights + bias),
                           "natural_mahalanobis": self._state_plausibility(cell),
                           "state_mahalanobis": self._state_plausibility(edited),
                           "hold_value": target, "hold_delta": delta, "hold_sign": HOLD_MOVEMENT_SIGN[self.edit_target],
                           "scramble_angle": angle, "fade_arm": arm, "shadow": shadow, "blind": blind,
                           "context": getattr(self, "_context", {}).get(aid)})
        return events

    def _fade_worst_dose(self, cell, decoded, mean_value):
        """The largest event write any fade arm could need here, in standard deviations of the states: alpha = 1
        (blind writes the same whitened length) or, for an offset, scramble at its worst angle. The worst angle is not
        180 degrees in general: the metric is anisotropic, so a smaller rotation can cost more (11.5 sd at about 120
        degrees on m96 with 180 under the cap, 2026-10-04); every 5 degrees are checked."""
        weights, bias, axes = self.readout
        doses = [mahalanobis(min_norm_edit(cell, weights, bias, mean_value, axes), self.state_cov)]
        if self.edit_target in ROTATABLE:
            v = np.atleast_1d(decoded)[:2]
            for angle in np.deg2rad(np.arange(5, 360, 5)):
                c_, s_ = np.cos(angle), np.sin(angle)
                doses.append(mahalanobis(min_norm_edit(cell, weights, bias, v @ np.array([[c_, s_], [-s_, c_]]), axes),
                                         self.state_cov))
        return max(doses)

    def _relative_fade_step(self, cell, event):
        """One follow step of a relative fade: the same operation as at the event, on the state as it is now."""
        weights, bias, axes = self.readout
        mean_value = np.atleast_1d(self.state_mean @ weights + bias)
        decoded = np.atleast_1d(cell @ weights + bias)
        arm = event["fade_arm"]
        if arm == "blind":
            full = min_norm_edit(cell, weights, bias, mean_value, axes)
            return subspace_edit(full, weights, self.state_cov, self.rng, self.state_chol)
        if arm == "scramble":
            c_, s_ = np.cos(event["scramble_angle"]), np.sin(event["scramble_angle"])
            return min_norm_edit(cell, weights, bias, decoded[:2] @ np.array([[c_, s_], [-s_, c_]]), axes)
        alpha = FADE_ALPHAS[[f"fade_{int(100 * a):03d}" for a in FADE_ALPHAS].index(arm)]
        return min_norm_edit(cell, weights, bias, (1.0 - alpha) * decoded + alpha * mean_value, axes)

    def _step_shadow(self, event):
        """Step the event's unedited copy of (h, c) on this step's input; returns the edited tensor's shadow and what
        the read-out says on it, and logs the latter."""
        weights, bias, _ = self.readout
        x = self.before_head.last_x[event["agent"] - 1].reshape(1, -1)
        h_s, c_s = event["shadow"]
        with torch.no_grad():   # forward(), not __call__: the module's own kernel without the intervention hooks
            _, (h_s, c_s) = self.before_head.lstm.forward(x.to(h_s.dtype)[None], (h_s[None], c_s[None]))
            h_s, c_s = h_s[0], c_s[0]
        event["shadow"] = (h_s, c_s)
        shadow = (h_s, c_s)[self.slot].reshape(-1).cpu().numpy().astype(np.float64)
        natural = np.atleast_1d(shadow @ weights + bias)
        pad = lambda v: np.asarray(v).reshape(-1)[:2] if np.asarray(v).size >= 2 else np.array([float(v[0]), np.nan])
        event.setdefault("shadow_decoded", []).append(tuple(float(v) for v in pad(natural)))
        return shadow, natural

    def _check_shadow_gap(self, shadow, cell, arm, event=None):
        relative = np.abs(shadow - cell) / np.maximum(1.0, np.abs(shadow))
        gap = float(relative.max())
        if getattr(self, "shadow_gap_log", None) and event is not None:
            # Diagnosis (2026-10-06): every check of an unedited arm, so a failure can be read as growth over the hold
            # or a jump on one unit. One line per check; the guard below still stops the run.
            unit = int(relative.argmax())
            with open(self.shadow_gap_log, "a") as fh:
                fh.write(f"{event.get('episode', '')},{event['agent']},{len(event['steps'])},{arm},{gap:.6e},{unit},"
                         f"{float(shadow[unit]):.6e},{float(cell[unit]):.6e},{float(np.abs(shadow).max()):.6e},"
                         f"{float(np.abs(shadow - cell).max()):.6e}\n")
        if event is not None and gap > event.get("shadow_gap_max", -1.0):
            event["shadow_gap_max"], event["shadow_gap_step"] = gap, len(event["steps"])

    def _shadow_body_step(self, cell, event):
        """One follow step of a held body ladder: the read-out is set to the shadow's level plus the level change
        delivered at the event, so the dose stays fixed against the agent's own unedited course; marginal holds its
        drawn level; blind keeps its complement displacement relative to the shadow with the read-out on the
        shadow's value; sigma = 0 writes nothing and must track its shadow."""
        weights, bias, axes = self.readout
        shadow, natural = self._step_shadow(event)
        arm = event["body_arm"]
        if arm == "blind":
            offset, projector = event["blind"]
            moved = cell + projector @ (shadow + offset - cell)
            return moved - cell + min_norm_edit(moved, weights, bias, natural, axes)
        if arm == "marginal":
            return min_norm_edit(cell, weights, bias, event["body_target"], axes)
        if not np.any(event["body_change"]):
            self._check_shadow_gap(shadow, cell, arm, event)
        return min_norm_edit(cell, weights, bias, natural + event["body_change"], axes)

    def _shadow_fade_step(self, cell, event):
        """One follow step of a shadow fade: step the unedited copy on this step's input, then hold the arm's level
        relative to it."""
        weights, bias, axes = self.readout
        shadow, natural = self._step_shadow(event)
        arm = event["fade_arm"]
        if arm == "blind":
            # the complement displacement is held fixed relative to the shadow, and what it leaks into the read-out
            # through the recurrence is taken back out, so blind writes without removing anything at every step
            offset, projector = event["blind"]
            moved = cell + projector @ (shadow + offset - cell)
            return moved - cell + min_norm_edit(moved, weights, bias, natural, axes)
        if arm == "scramble":
            c_, s_ = np.cos(event["scramble_angle"]), np.sin(event["scramble_angle"])
            return min_norm_edit(cell, weights, bias, natural[:2] @ np.array([[c_, s_], [-s_, c_]]), axes)
        alpha = FADE_ALPHAS[[f"fade_{int(100 * a):03d}" for a in FADE_ALPHAS].index(arm)]
        if alpha == 0.0:
            self._check_shadow_gap(shadow, cell, arm, event)
        mean_value = np.atleast_1d(self.state_mean @ weights + bias)
        return min_norm_edit(cell, weights, bias, (1.0 - alpha) * natural + alpha * mean_value, axes)

    def _apply_body(self, state, eligible):
        """Move the decoded body level by a fixed whitened dose, and measure what level that buys.

        The experiment Act 3 needs and does not have: every causal result about need so far intervenes on the
        observation, which shows the body's signal is used, not that its representation is. The first internal
        attempt is void because it asked for an absolute level and paid 18 to 358 sigma for it. Here the dose is
        chosen and the level change is the outcome, so the write always stays inside the distribution the policy
        was trained on.

        min_norm_edit solves a linear constraint, so its delta is proportional to the level change asked for: one
        unit is priced once per event and then scaled to the dose. Arms are the doses themselves plus "blind",
        which writes the largest dose into a rank-matched subspace of the read-out's complement and so moves the
        decoded level by exactly zero - the same reference that works for fade.
        """
        weights, bias, axes = self.readout
        events = []
        for aid, (need, offset, distance, _, _) in sorted(eligible.items()):
            cell = state[self.slot][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            decoded = np.atleast_1d(cell @ weights + bias)
            arms = [f"sigma_{s:g}".replace(".", "p") for s in self.body_sigmas] + ["blind", "marginal"]
            arm = arms[int(self.rng.integers(len(arms)))]
            unit = min_norm_edit(cell, weights, bias, decoded + self.body_direction, axes)
            per_unit = mahalanobis(unit, self.state_cov)
            if per_unit <= 0:
                raise ValueError(f"the {self.edit_target} read-out has no whitened extent: a dose cannot be set")
            if arm == "marginal":
                # A level the policy does see, chosen independently of the one this agent actually has. The dose
                # arms install own + sigma * direction, which is a function of the agent's own value - the same
                # defect that made every rotation edit unidentifiable. Drawing from the levels observed in this
                # run destroys the correspondence between the representation and this agent's body while keeping
                # the value in distribution, which is what a scramble is for a scalar.
                if len(self._level_pool) < LEVEL_POOL_MIN:
                    continue          # not enough observed levels yet to draw one that means anything
                target = float(self._level_pool[int(self.rng.integers(len(self._level_pool)))])
                full = min_norm_edit(cell, weights, bias, np.atleast_1d(target), axes)
                sigma = float("nan")
                if mahalanobis(full, self.state_cov) > self.max_whitened:
                    # The drawn level is far from this agent's own, and where the read-out is shallow (B: 10-12
                    # sigma for a large jump) the write would leave the distribution. Skip the event and count it,
                    # as the fades do; the dose arms are bounded by --body-sigmas and never reach the cap.
                    self._level_pool.append(float(np.atleast_1d(decoded)[0]))
                    self.skipped_marginal += 1
                    continue
            else:
                sigma = self.body_sigmas[-1] if arm == "blind" else self.body_sigmas[arms.index(arm)]
                full = unit * (sigma / per_unit)
            shadow = blind = None
            if self.fade_hold == "shadow":   # the unedited state this step, before anything is written
                shadow = (state[0][:, aid - 1].reshape(1, -1).clone(), state[1][:, aid - 1].reshape(1, -1).clone())
            if arm == "blind" and self.fade_hold == "shadow":
                delta, projector = blind_offset(full, weights, self.state_cov, self.rng, self.state_chol)
                blind = (delta, projector)
            elif arm == "blind":
                delta = subspace_edit(full, weights, self.state_cov, self.rng, self.state_chol)
            else:
                delta = full
            self._level_pool.append(float(np.atleast_1d(decoded)[0]))   # every observed level feeds the marginal
            edited = cell + delta
            self._write(state, aid, edited)
            after = np.atleast_1d(edited @ weights + bias)
            pad = lambda v: np.asarray(v).reshape(-1)[:2] if np.asarray(v).size >= 2 else np.array(
                [float(np.asarray(v)), np.nan])
            events.append({"agent": aid, "arm": arm, "need": need, "own": offset, "injected": offset,
                           "distance": distance, "donor": -1, "edit_norm": float(np.linalg.norm(delta)),
                           "edit_whitened": mahalanobis(delta, self.state_cov),
                           "decoded_before": pad(decoded), "decoded_after": pad(after),
                           "natural_mahalanobis": self._state_plausibility(cell),
                           "state_mahalanobis": self._state_plausibility(edited),
                           "hold_value": None if arm == "blind" else after, "hold_delta": delta,
                           "hold_sign": HOLD_MOVEMENT_SIGN[self.edit_target],
                           "body_arm": arm, "body_change": after - decoded,
                           "body_target": np.atleast_1d(target) if arm == "marginal" else None, "shadow": shadow, "blind": blind,
                           "context": getattr(self, "_context", {}).get(aid)})
        return events

    def _apply_edit(self, state, eligible):
        """Install the counterfactual value (treated), move the state by the same norm in a random direction
        (placebo), or - with --sham-hold - re-install the agent's own true value every step (sham)."""
        weights, bias, axes = self.readout
        events = []
        for aid, (need, offset, distance, _, _) in sorted(eligible.items()):
            cell = state[self.slot][:, aid - 1].cpu().numpy().reshape(-1).astype(np.float64)
            decoded = cell @ weights + bias
            arms = EDIT_ARMS + (("sham",) if self.sham_hold else ())
            arm = arms[int(self.rng.integers(len(arms)))]
            target, expected = self._counterfactual(decoded, offset)
            if arm == "sham":  # the same writing, every held step, carrying the value the agent already has
                target, expected = np.asarray(decoded, dtype=np.float64).copy(), offset
            delta = min_norm_edit(cell, weights, bias, target, axes)
            if arm == "placebo":
                delta = subspace_edit(delta, weights, self.state_cov, self.rng, self.state_chol)
            edited = cell + delta
            self._write(state, aid, edited)
            after = edited @ weights + bias
            pad = lambda v: np.asarray(v).reshape(-1)[:2] if np.asarray(v).size >= 2 else np.array([float(np.asarray(v)), np.nan])
            event = {"agent": aid, "arm": arm, "need": need, "own": offset, "injected": pad(expected),
                     "distance": distance, "donor": -1, "edit_norm": float(np.linalg.norm(delta)),
                     "edit_whitened": mahalanobis(delta, self.state_cov),
                     "decoded_before": pad(decoded), "decoded_after": pad(after),
                     # Every arm is held the same way: by re-installing the value it put in, so a held step costs
                     # only what the recurrence decayed. Repeating the placebo's random step instead (until
                     # 2026-09-18) added the whole dose again at every step - with a per-step gain near 0.6 that is a
                     # geometric series, and the held placebo took 14.5 standard deviations over 8 steps against the
                     # treated arm's 4.5, which is why it wandered away from home and inflated every distance metric.
                     "hold_value": target if arm in ("treated", "sham") else after, "hold_delta": delta,
                     "context": getattr(self, "_context", {}).get(aid)}
            event["hold_sign"] = HOLD_MOVEMENT_SIGN[self.edit_target]
            events.append(event)
        return events

    def run(self, n_episodes, out_csv, first_episode=0):
        """Episodes first_episode .. n_episodes - 1. Every episode reseeds the environment and the policy from
        collection_seed and its index, so a shard stopped by the time limit is completed by a second job over the
        remaining episodes (--first-episode); only the stream that draws intervention moments and arms restarts."""
        if os.path.exists(out_csv):
            raise SystemExit(f"{out_csv} exists; choose a new file")
        if not 0 <= first_episode < n_episodes:
            raise SystemExit(f"--first-episode {first_episode} must lie in [0, --episodes {n_episodes})")
        fields = (["experiment", "timing", "edit_target", "run", "ckp", "episode", "agent", "donor", "tick", "arm", "need", "own_dr", "own_dc",
                   "injected_dr", "injected_dc", "distance", "edit_norm", "decoded_before_dr", "decoded_before_dc",
                   "decoded_after_dr", "decoded_after_dc", "decoded_h_before_dr", "decoded_h_before_dc",
                   "decoded_h_after_dr", "decoded_h_after_dc", "edit_whitened", "heading_dr", "heading_dc",
                   "donor_heading_dr", "donor_heading_dc", "recipient_naive", "recipient_age", "donor_age",
                   *CONTEXT_FIELDS, *[f"donor_{field}" for field in CONTEXT_FIELDS],
                   "steps_alive", "drank", "ate", "target_avail_start", "target_avail_frac",
                   "resource", "donor_need", "mode", "patch_variable", "patch_true",
                   "patch_value",
                   "prior_events", "replay_prefix_ok", "donor_replay_prefix_ok", "held_whitened", "edit_scheme",
                   "fade_hold", "hold_ended_at", "shadow_gap_max", "shadow_gap_step",
                   "edit_whitened_h", "held_whitened_h", "frozen_actions", "move_tv", "move_toward_injected",
                   "move_toward_own", "state_mahalanobis", "natural_mahalanobis",
                   "scramble_angle"]
                  + [f"d{axis}_{k}" for k in range(1, self.follow_steps + 1) for axis in ("r", "c")]
                  + [f"{vital}_gain_{k}" for k in range(1, self.follow_steps + 1) for vital in ("water", "food")]
                  + [f"back_d{axis}_{k}" for k in range(1, TRAIL_STEPS + 1) for axis in ("r", "c")]
                  + [f"decoded_{k}_d{axis}" for k in range(1, self.follow_steps + 1) for axis in ("r", "c")]
                  + [f"decoded_h_{k}_d{axis}" for k in range(1, self.follow_steps + 1) for axis in ("r", "c")]
                  + [f"true_{k}_d{axis}" for k in range(1, self.follow_steps + 1) for axis in ("r", "c")]
                  + [f"shadow_{k}_d{axis}" for k in range(1, self.follow_steps + 1) for axis in ("r", "c")]
                  + [f"nat_decoded_{k}_d{axis}" for k in range(1, self.follow_steps + 1) for axis in ("r", "c")]
                  + [f"{who}cf_d{axis}_{k}" for who in ("", "donor_") for k in range(1, self.follow_steps + 1)
                     for axis in ("r", "c")]
                  + (["trip_start"] if self.eligibility == "on_trip" else [])   # the age the trip began (on_trip)
                  + (list(TRIP_TURN_FIELDS) if self.eligibility == "trip_turn" else []))
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        written = 0
        # One episode's rows are written and dropped before the next begins: a long interchange run with 16 follow
        # steps carries ~700 columns per row, and keeping every row to the end cost more memory than the job had.
        with open(out_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for ep in range(first_episode, n_episodes):
                start = time.time()
                if self.replay:  # the natural run of the same episode first: same seeds, no intervention
                    self._record_only = True
                    self._intervene_episode(ep)
                    self._natural_track = {aid: list(track) for aid, track in self._track.items()}
                    sites = self._eats if self.resource == "foliage" else self._drinks
                    self._natural_apex = {
                        aid: natural_apex(track, (sites[aid].home() or (None,))[0])
                        for aid, track in self._natural_track.items() if aid in sites}
                    self._natural_home = {aid: (sites[aid].home() or (None,))[0]
                                          for aid in self._natural_apex if aid in sites}
                    if self.eligibility == "trip_turn":
                        self._trip_turn = self._draw_trip_turns(ep)
                    self._natural_actions = dict(self._episode_actions)
                    self._natural_decoded = self._episode_decoded
                    self._episode_decoded = {}
                    self._record_only = False
                rows = self._intervene_episode(ep)
                writer.writerows(rows)
                fh.flush()
                written += len(rows)
                if self.debug:
                    print(f"episode {ep}: {written} events so far ({time.time() - start:.1f} s, "
                          f"{self.last_ticks} ticks)", flush=True)
        print(f"{written} events -> {out_csv}")
        if self.experiment == "body":
            with open(out_csv + ".skipped.json", "w") as fh:
                json.dump({"skipped_marginal": self.skipped_marginal, "max_whitened": self.max_whitened}, fh)
            print(f"{self.skipped_marginal} marginal-arm events skipped (drawn level over {self.max_whitened} sd)")
        if self.experiment == "fade":
            with open(out_csv + ".skipped.json", "w") as fh:
                json.dump({"skipped_events": self.skipped_events, "max_whitened": self.max_whitened}, fh)
            print(f"{self.skipped_events} fade events skipped for every arm (worst-case write over "
                  f"{self.max_whitened} sd)")

    def _intervene_episode(self, ep):
        env_seed = self.collection_seed * EPISODE_SEED_BLOCK + ep
        torch.manual_seed(env_seed)
        obs, _ = self.env.reset(seed=env_seed)
        tiles = np.asarray(self.realm.map.repr)
        self._tiles, self._vitals_track, self._trip_start = tiles, {}, {}   # on_trip, trip_turn: the life so far
        self.water_cells = [tuple(int(v) for v in cell) for cell in np.argwhere(tiles == WATER)]
        self.foliage_cells = {tuple(int(v) for v in cell) for cell in np.argwhere(tiles == FOLIAGE)}
        self.free = passable(tiles)
        self._previous = {}
        water_set = set(self.water_cells)
        obs_tensor = torch.from_numpy(np.array(list(obs.values())).reshape(self.n_agents, -1)).to(self.device)
        with torch.no_grad():
            actions, _, _, _, state = self.policy(obs_tensor, None)
        seen = {aid: {} for aid in range(1, self.n_agents + 1)}  # remembered water cell -> tick last in view
        seen_foliage = {aid: {} for aid in range(1, self.n_agents + 1)}
        explored = {aid: [0, 0, 0] for aid in range(1, self.n_agents + 1)}
        centre = (tiles.shape[0] // 2, tiles.shape[1] // 2)
        self._track = {}
        drinks = {aid: DrinkMemory() for aid in range(1, self.n_agents + 1)}
        eats = {aid: DrinkMemory(on_tile=True) for aid in range(1, self.n_agents + 1)}   # same bout rule, on the tile
        self._drinks, self._eats = drinks, eats
        positions, vitals, done_at = {}, {}, {}
        pending, events, tick = [], [], 0
        trail, history, spawn = {}, {}, {}
        for aid in sorted(self.realm.players):
            player = self.realm.players[aid]
            positions[aid] = (int(player.row.val), int(player.col.val))
            trail[aid] = deque([positions[aid]], maxlen=HEADING_STEPS + 1)
            history[aid] = deque([positions[aid]], maxlen=PATH_STEPS[-1] + 1)
            spawn[aid] = positions[aid]
            vitals[aid] = self._vitals(aid)
            self._update_seen(seen[aid], positions[aid], 0)
            self._update_seen_foliage(seen_foliage[aid], positions[aid], 0)
            explored[aid] = [positions[aid][0], positions[aid][1], 1]
            self._track[aid] = [positions[aid]]
            if self.eligibility in ("on_trip", "trip_turn"):
                self._vitals_track[aid] = [vitals[aid]]
        apply = {"swap": self._apply_swap, "edit": self._apply_edit, "erase": self._apply_erase,
                 "transplant": self._apply_transplant, "interchange": self._apply_interchange,
                 "fade": self._apply_fade, "body": self._apply_body}
        self._episode_actions, self._episode_decoded = {}, {}
        while True:
            obs_tensor = self._env_step(actions)
            tick += 1
            self.group.update(self.env.env.env.game_state)
            alive = sorted(self.group.alive_agents)
            rows_, cols_ = np.asarray(self.group.row).reshape(-1), np.asarray(self.group.col).reshape(-1)
            for k, aid in enumerate(alive):
                previous, water_before, food_before = positions[aid], vitals[aid][2], vitals[aid][1]
                self._previous[aid] = previous
                self._moves[aid] = (int(rows_[k]) - previous[0], int(cols_[k]) - previous[1])
                positions[aid] = (int(rows_[k]), int(cols_[k]))
                trail.setdefault(aid, deque(maxlen=HEADING_STEPS + 1)).append(positions[aid])
                history.setdefault(aid, deque(maxlen=PATH_STEPS[-1] + 1)).append(positions[aid])
                spawn.setdefault(aid, positions[aid])
                vitals[aid] = self._vitals(aid)
                if vitals[aid][2] > water_before:  # drank from next to where it stood before this step
                    drinks[aid].drink(tick, previous, water_set)
                if vitals[aid][1] > food_before:   # ate: the same rule, on foliage cells
                    eats[aid].drink(tick, previous, self.foliage_cells)
                self._update_seen(seen[aid], positions[aid], tick)
                self._update_seen_foliage(seen_foliage[aid], positions[aid], tick)
                explored[aid][0] += positions[aid][0]
                explored[aid][1] += positions[aid][1]
                explored[aid][2] += 1
                track = self._track.setdefault(aid, [])
                track.extend([None] * (tick - len(track)))  # an agent missing from earlier ticks (never expected)
                track.append(positions[aid])
                if self.eligibility in ("on_trip", "trip_turn"):
                    life = self._vitals_track.setdefault(aid, [])
                    life.extend([None] * (tick - len(life)))
                    life.append(vitals[aid])
            held, followed = [], []
            for event in pending:  # follow the intervened agents
                aid = event["agent"]
                if aid in alive and len(event["steps"]) < self.follow_steps:
                    start = event["start"]
                    event["steps"].append((positions[aid][0] - start[0], positions[aid][1] - start[1]))
                    # Whether the remembered cell still holds its resource. A foliage tile that has been eaten is
                    # still a location but no longer worth going to, so "the agent dwelt near it" and "it was worth
                    # dwelling near" are otherwise confounded - the objection that makes the food half of a
                    # dwell-time comparison unreadable. Water never depletes, so this is constant 1 there.
                    event.setdefault("target_avail", []).append(int(self._target_available(event)))
                    event["drank"] = event["drank"] or vitals[aid][2] > event["water_before"]
                    event["ate"] = event.get("ate", 0) or vitals[aid][1] > event["food_before"]
                    # water and food gained on this follow step (the rise of the vital, 0 without drinking or eating),
                    # so consumption can be read within the patched or held steps and against the noop replay of the
                    # same event, not only as "ever, within the window" (12 October 2026)
                    event.setdefault("water_gain", []).append(max(0.0, float(vitals[aid][2] - event["water_before"])))
                    event.setdefault("food_gain", []).append(max(0.0, float(vitals[aid][1] - event["food_before"])))
                    event["water_before"], event["food_before"] = vitals[aid][2], vitals[aid][1]
                    followed.append(event)
                    if self.experiment in ("edit", "erase", "transplant", "fade", "body") \
                            and len(event["steps"]) <= self.hold_steps \
                            and "hold_ended_at" not in event:
                        held.append(event)  # written again before the head reads this step's state
            busy = {e["agent"] for e in pending} | {e["agent"] for e in events if e["episode"] == ep}
            candidates = [] if self.env.done or self._record_only else alive
            eligible = {}
            if self.experiment == "transplant":
                naive, donors = {}, {}
                for aid in candidates:
                    heading = (trail[aid][-1][0] - trail[aid][0][0], trail[aid][-1][1] - trail[aid][0][1])
                    got = self._eligible(aid, seen[aid], positions[aid], vitals[aid], tick, heading,
                                         seen_foliage[aid], history[aid])
                    if got is not None:
                        donors[aid] = got  # donors are only read, never written, so a busy donor is fine
                    # A whole-state transplant overwrites everything the recipient remembers; only its location
                    # and the observations still to come persist. So the recipient need not be naive - it must
                    # only not see water yet - and naivety is recorded as a stratum instead of used as a filter.
                    in_view = any(abs(r - positions[aid][0]) <= VIEW_RADIUS and abs(c - positions[aid][1]) <= VIEW_RADIUS
                                  for r, c in self.water_cells)
                    if aid not in busy and tick >= self.min_age and not in_view:
                        need = need_class(vitals[aid], self.low_level, self.high_level)
                        if need in self.needs and self.rng.random() < self.intervene_prob:
                            naive[aid] = (need, tick, not seen[aid])
                if naive and donors:
                    eligible = {"naive": naive, "donors": donors}
            self._context = {}
            for aid in ([] if self.experiment == "transplant" else candidates):
                if aid in busy:
                    continue
                heading = (trail[aid][-1][0] - trail[aid][0][0], trail[aid][-1][1] - trail[aid][0][1])
                got = self._eligible(aid, seen[aid], positions[aid], vitals[aid], tick, heading,
                                     seen_foliage[aid], history[aid])
                if got is not None and self.rng.random() < self.intervene_prob:
                    eligible[aid] = got
                    self._context[aid] = direction_context(
                        history[aid], spawn[aid], positions[aid], seen[aid], tick, drinks[aid],
                        {"centre": centre, "explored": tuple(explored[aid]), "seen_foliage": seen_foliage[aid],
                         "free": self.free})
            new = []
            if self.experiment == "obs_patch":
                if eligible:
                    new.extend(self._obs_patch_events(eligible, vitals))
                    eligible = {}
                # agents that died since their event have no observation of their own left to patch
                for event in [e for e in pending if len(e["steps"]) < self.patch_steps and e["agent"] in alive] + new:
                    variable, true_at_event, value = event["patch"]
                    aid = event["agent"]
                    true_now = vitals[aid][1] if variable == "food" else vitals[aid][2]
                    patch_own_obs(obs_tensor[aid - 1], aid, variable, patched_value(true_now, true_at_event, value))

            staged = []
            two_hooks = self.edit_scheme == "prev_h_and_c"

            def pre_edit(previous):
                for event in held:
                    self._reapply_prev(previous, event)
                if eligible:
                    stage = self._stage_edit_prev if self.experiment == "edit" else self._stage_interchange_prev
                    staged.extend(stage(previous, eligible))

            def edit(state):
                for event in held:
                    self._reapply(state, event)
                if eligible and two_hooks:
                    new.extend(self._complete_edit_after(state, staged) if self.experiment == "edit"
                               else self._complete_interchange_after(state, eligible, staged))
                elif eligible:
                    new.extend(apply[self.experiment](state, eligible))

            active = bool(held or eligible)
            self._move_shift = None
            self.before_head.observe = self._record_move_shift if active else None
            actions, _, _, _, state = self.before_head.call(self.policy, obs_tensor, state, edit if active else None,
                                                            pre_edit if active and two_hooks else None)
            if self._move_shift is not None:
                # attach to the events written this tick; the shift is computed inside the hook, after the edit
                for event in new:
                    shift = self._move_shift["intent"][event["agent"] - 1]
                    event["move_tv"] = float(self._move_shift["tv"][event["agent"] - 1])
                    event["move_toward_injected"] = _project(shift, event.get("injected"))
                    event["move_toward_own"] = _project(shift, event.get("own"))
            self._episode_actions[tick] = actions.detach().clone()
            if self.replay and self._record_only and self.readout is not None:
                # What the read-out saw at this tick without any intervention: the baseline an installed value decays
                # towards, recorded once per episode and written next to each event's own curve. One float32 array
                # per tick, not a dict of tuples per agent: on m96 the dict form reached tens of megabytes per
                # episode and an interchange run with --replay was killed for memory after five hours.
                row = np.full((self.n_agents, 2), np.nan, dtype=np.float32)
                for aid in alive:
                    row[aid - 1] = self._decode(state, aid)
                self._episode_decoded[tick] = row
            if self.freeze_actions and not self._record_only:
                # The whole episode is driven by the actions of the natural run, so every agent sees exactly the
                # observations it would have seen. The edit still enters the state and the decoded curve still
                # records it, but the agent cannot act on it - what is left of the installed value is what the
                # recurrence itself kept, with no help from a trajectory the edit created.
                natural = self._natural_actions.get(tick)
                if natural is None:
                    raise ValueError(f"tick {tick} has no natural actions; the replay pass ended earlier")
                actions = natural
            if self.experiment in ("edit", "erase", "transplant", "interchange", "fade", "body"):
                # Decoded from the state the head read at this step: after any held re-application, or - without
                # holding - the recurrence's own update of the edited state, so the curve shows whether it survives.
                for event in followed:
                    aid = event["agent"]
                    event["decoded"].append(self._decode(state, aid))
                    event.setdefault("decoded_h", []).append(self._decode_h(state, aid))
                    if self.edit_target in PATH_TARGETS:       # the real path offset, which the fade competes with
                        path = history[aid]
                        true_offset = (None if len(path) < 9 else
                                       np.asarray(path[-9], dtype=np.float64) - np.asarray(path[-1], dtype=np.float64))
                    else:   # the nearest remembered cell of the experiment's own resource, not always water
                        memory = seen_foliage[aid] if self.resource == "foliage" else seen[aid]
                        true_offset, _ = nearest_remembered(memory, positions[aid])
                    event.setdefault("true", []).append((float("nan"), float("nan")) if true_offset is None
                                                        else (float(true_offset[0]), float(true_offset[1])))
            done = [e for e in pending if len(e["steps"]) >= self.follow_steps or e["agent"] not in alive]
            events += [self._row(e, ep) for e in done]
            pending = [e for e in pending if e not in done]
            for event in new:
                # `trail` already names the heading tracker in this loop; the pre-event path gets its own name.
                behind = list(history.get(event["agent"], []))[:-1][::-1][:TRAIL_STEPS]   # 1, 2, ... steps back
                here = positions[event["agent"]]
                event["trail"] = [(p[0] - here[0], p[1] - here[1]) for p in behind]
                event.update(tick=tick, start=positions[event["agent"]], steps=[], drank=False, ate=False, decoded=[],
                             water_before=vitals[event["agent"]][2], food_before=vitals[event["agent"]][1], episode=ep,
                             prior_events=sum(1 for e in events + pending if e["tick"] < tick))
                if self.eligibility == "on_trip":
                    event["trip_start"] = self._trip_start[event["agent"]]
                if self.eligibility == "trip_turn":
                    trip = self._trip_turn[event["agent"]][1]
                    event.update({f"trip_{k}": trip[k] for k in ("start", "apex", "end", "apex_distance", "home_row",
                                                                  "home_col")},
                                 event_row=event["start"][0], event_col=event["start"][1])
            pending += new
            if self.env.done:
                break
        events += [self._row(e, ep) for e in pending]
        self.last_ticks = tick
        return events

    def _env_step(self, actions):
        """Advance the environment only; the policy is called separately, with the intervention hook armed."""
        actions_dict = {i + 1: np.array(actions[i].to("cpu")) for i in range(self.n_agents)}
        obs, _, _, _, _ = self.env.step(actions_dict)
        return torch.from_numpy(np.array(list(obs.values())).reshape(self.n_agents, -1)).to(self.device)

    def _update_seen(self, seen, position, tick):
        for r, c in self.water_cells:
            if abs(r - position[0]) <= VIEW_RADIUS and abs(c - position[1]) <= VIEW_RADIUS:
                seen[(r, c)] = tick

    def _update_seen_foliage(self, seen, position, tick):
        for dr in range(-VIEW_RADIUS, VIEW_RADIUS + 1):
            for dc in range(-VIEW_RADIUS, VIEW_RADIUS + 1):
                cell = (position[0] + dr, position[1] + dc)
                if cell in self.foliage_cells:
                    seen[cell] = tick

    def _replay_columns(self, event):
        """Displacements of the recipient and the donor in the natural run from the event tick on, and whether the
        natural run agreed with this one up to the event (blank without --replay)."""
        row = {}
        for who, aid in (("", event["agent"]), ("donor_", event["donor"])):
            natural = self._natural_track.get(aid) if self.replay and aid > 0 else None
            real = self._track.get(aid, [])
            t = event["tick"]
            ok = natural is not None and len(natural) > t and natural[:t + 1] == real[:t + 1]
            if who == "":
                row["replay_prefix_ok"] = int(ok) if natural is not None else ""
            else:
                row["donor_replay_prefix_ok"] = int(ok) if natural is not None else ""
            for k in range(1, self.follow_steps + 1):
                if natural is not None and len(natural) > t + k and natural[t + k] is not None and natural[t] is not None:
                    value = (natural[t + k][0] - natural[t][0], natural[t + k][1] - natural[t][1])
                else:
                    value = ("", "")
                row[f"{who}cf_dr_{k}"], row[f"{who}cf_dc_{k}"] = value
        return row

    def _move_distribution(self, h):
        """The move head's probabilities over the five move actions, for every agent, from the h it reads."""
        head = self.policy.policy.policy.action_decoder.layers["move"]
        with torch.no_grad():
            return torch.softmax(head(h[-1]), dim=-1).cpu().numpy().astype(np.float32)

    def _record_move_shift(self, before, after):
        """What the edit did to the policy's intended movement, at the step it was made.

        The outcome every other design reads - where the agent ended up k steps later, or whether it drank - lies
        two links further down a chain that adds action sampling, walls, other agents, and for consumption the
        coincidence of standing beside an undepleted resource. On the Structured Big fade that cost an order of
        magnitude: the direction slope was +0.089 on 12,747 events where the drinking slope was +0.007 on 13,685.

        This reads the policy's own response instead, at the one step where the write is a single in-distribution
        write and nothing has accumulated - so it also needs no holding, and the dose cannot pile up.

          tv     - total variation between the two action distributions: a manipulation check, unsigned.
          intent - the change in intended displacement, p @ MOVES. Projected at event time onto the installed
                   direction, this is signed and in tiles per step: it says whether the policy moved the way the
                   edit predicted, not merely that something changed.
        """
        p, q = self._move_distribution(before), self._move_distribution(after)
        self._move_shift = {"tv": 0.5 * np.abs(q - p).sum(1), "intent": (q - p) @ MOVES}

    def _state_plausibility(self, edited):
        """How far the edited state sits from the centre of the training states, in their own metric.

        --max-whitened bounds the *change*; this bounds the *result*. A one-dimensional constraint in a 64-dimensional
        space can be ordinary in its own direction and unprecedented in combination - a fed agent whose water-level
        direction reads 8 while everything else still says fed. Logged next to the natural distance of the state
        before the edit, so a run can be checked against the states the policy was actually trained on.
        """
        if self.state_cov is None or self.state_mean is None:
            return np.nan
        return mahalanobis(np.asarray(edited, dtype=np.float64) - self.state_mean, self.state_cov)

    def _check_step_dose(self, what, dose, event):
        """One held re-application, checked as it is made - the sum over steps is not a dose."""
        if dose > self.max_whitened:
            raise ValueError(
                f"a single {what} re-application is {dose:.1f} standard deviations for arm {event['arm']!r} on "
                f"--edit-target {self.edit_target}, over --max-whitened {self.max_whitened}. Scale the edit, or "
                f"raise --max-whitened deliberately if an out-of-distribution write is the point of the run.")

    def _check_dose(self, event):
        """Refuse a write far outside the states the policy was trained on.

        Four results have been lost to an unchecked dose: a placebo drawn across all 64 dimensions against a value
        installed in 2; a held placebo at 14.5 sigma against its treated arm's 4.5; --edit-target foliage_offset
        installing a water level at 29 sigma; and the body-state level edits at 18 to 358 sigma, whose behaviour
        ranked by dose rather than by need. Every one of them was logged in edit_whitened and none was looked at.
        The experiments that produced real results sit at 2 to 5 sigma, so a cap of 10 blocks none of them.

        Only single writes are checked here. held_whitened sums the top-ups over every held step, so it is not a
        dose at all: on the Structured Big fade run it reaches 24 to 74 while no individual write exceeds 4.6, and
        checking the total against a per-write cap refused a run whose every write was well inside the
        distribution. Each held re-application is checked where it is made instead.
        """
        for column in ("edit_whitened", "edit_whitened_h"):
            dose = event.get(column, "")
            if dose != "" and float(dose) > self.max_whitened:
                raise ValueError(
                    f"{column} is {float(dose):.1f} standard deviations for arm {event['arm']!r} on --edit-target "
                    f"{self.edit_target}, over --max-whitened {self.max_whitened}. A write this far outside the "
                    f"training distribution damages the policy instead of manipulating it: scale the edit, or raise "
                    f"--max-whitened deliberately if an out-of-distribution write is the point of the run.")

    def _row(self, event, ep):
        self._check_dose(event)
        patch = event.get("patch", ("", "", ""))
        row = {"experiment": self.experiment, "timing": INTERVENTION_TIMING,
               "edit_target": self.edit_target if self.experiment in ("edit", "erase", "interchange", "fade") else "",
               "donor_need": event.get("donor_need", ""), "mode": event.get("mode", ""),
               "patch_variable": patch[0], "patch_true": patch[1], "patch_value": patch[2],
               "prior_events": event.get("prior_events", ""), **self._replay_columns(event),
               **({"trip_start": event["trip_start"]} if self.eligibility == "on_trip" else {}),
               **({k: event[k] for k in TRIP_TURN_FIELDS} if self.eligibility == "trip_turn" else {}),
               "held_whitened": event.get("held_whitened", ""), "edit_scheme": self.edit_scheme,
               "fade_hold": self.fade_hold or "", "hold_ended_at": event.get("hold_ended_at", ""),
               "shadow_gap_max": event.get("shadow_gap_max", ""), "shadow_gap_step": event.get("shadow_gap_step", ""),
               "frozen_actions": int(self.freeze_actions),
               "edit_whitened_h": event.get("edit_whitened_h", ""), "held_whitened_h": event.get("held_whitened_h", ""),
               "move_tv": event.get("move_tv", ""),
               "move_toward_injected": event.get("move_toward_injected", ""),
               "move_toward_own": event.get("move_toward_own", ""),
               "state_mahalanobis": event.get("state_mahalanobis", ""),
               "scramble_angle": event.get("scramble_angle", ""),
               "natural_mahalanobis": event.get("natural_mahalanobis", ""),
               "run": self.run_name, "ckp": self.ckp, "episode": ep,
               "agent": event["agent"], "donor": event["donor"], "tick": event["tick"], "arm": event["arm"],
               "need": event["need"], "own_dr": event["own"][0], "own_dc": event["own"][1],
               "injected_dr": event["injected"][0], "injected_dc": event["injected"][1],
               "distance": event["distance"], "edit_norm": event["edit_norm"],
               "edit_whitened": event.get("edit_whitened", ""),
               "heading_dr": event.get("heading", ("", ""))[0], "heading_dc": event.get("heading", ("", ""))[1],
               "donor_heading_dr": event.get("donor_heading", ("", ""))[0],
               "donor_heading_dc": event.get("donor_heading", ("", ""))[1],
               "recipient_naive": event.get("recipient_naive", ""), "recipient_age": event.get("recipient_age", ""),
               "donor_age": event.get("donor_age", ""),
               **context_columns(event.get("context"), ""), **context_columns(event.get("donor_context"), "donor_"),
               "steps_alive": len(event["steps"]), "drank": int(event["drank"]), "ate": int(event.get("ate", 0)),
               "target_avail_start": (event.get("target_avail") or [""])[0],
               "target_avail_frac": (float(np.mean(event["target_avail"])) if event.get("target_avail") else ""),
               "resource": self.resource, "episode_": ep}
        for name in ("decoded_before", "decoded_after", "decoded_h_before", "decoded_h_after"):
            value = event.get(name)
            row[f"{name}_dr"], row[f"{name}_dc"] = (value[0], value[1]) if value is not None else ("", "")
        trail = event.get("trail", [])
        for k in range(1, TRAIL_STEPS + 1):
            row[f"back_dr_{k}"], row[f"back_dc_{k}"] = trail[k - 1] if k <= len(trail) else ("", "")
        for k in range(1, self.follow_steps + 1):
            dr, dc = event["steps"][k - 1] if k <= len(event["steps"]) else ("", "")
            row[f"dr_{k}"], row[f"dc_{k}"] = dr, dc
            for vital in ("water", "food"):
                gains = event.get(f"{vital}_gain", [])
                row[f"{vital}_gain_{k}"] = gains[k - 1] if k <= len(gains) else ""
            decoded = event.get("decoded", [])
            dec = decoded[k - 1] if k <= len(decoded) else ("", "")
            row[f"decoded_{k}_dr"], row[f"decoded_{k}_dc"] = dec
            for key, source in (("decoded_h", "decoded_h"), ("true", "true"), ("shadow", "shadow_decoded")):
                seq = event.get(source, [])
                row[f"{key}_{k}_dr"], row[f"{key}_{k}_dc"] = seq[k - 1] if k <= len(seq) else ("", "")
            natural = self._natural_decoded.get(event["tick"] + k)
            value = None if natural is None else natural[event["agent"] - 1]
            row[f"nat_decoded_{k}_dr"], row[f"nat_decoded_{k}_dc"] = \
                ("", "") if value is None or np.isnan(value).any() else (float(value[0]), float(value[1]))
        row.pop("episode_")
        return row


def load_readout(path, target="nearest_water", steer="whitened"):
    """Weights, bias and the axes the edit runs along: "pinv" the Euclidean minimum (axes None), "whitened" the
    minimum in standard deviations of the training states, "dim" the difference of means saved with the read-out."""
    data = np.load(path)
    w, b = data[f"{target}_weights"], data[f"{target}_bias"]
    if steer == "pinv":
        return w, b, None
    if steer == "whitened":
        return w, b, data["state_cov"] @ w
    return w, b, data[f"{target}_dim"]


def load_state_stats(path):
    """Covariance and mean of the training states, saved with the read-out; erasure and the matched placebo need
    both."""
    data = np.load(path)
    return data["state_cov"], data["state_mean"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Causal interventions on the recurrent state during rollouts (P3c/P3d).")
    p.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    p.add_argument("--cross-need", action="store_true",
                   help="swap / interchange: pair agents of the two need classes given to --needs")
    p.add_argument("--lead-steps", type=int, default=4,
                   help="pre_return: how many steps before the natural apex the intervention fires")
    p.add_argument("--patch-steps", type=int, default=0, help="obs_patch: steps the observed value is overwritten")
    p.add_argument("--patch-value", type=int, default=None, help="obs_patch: value shown at the event (0-100)")
    p.add_argument("--edit-scheme", choices=EDIT_SCHEMES, default="after_step",
                   help="edit / interchange: write c_t after the step (and derive h_t), or also h_{t-1} before it")
    p.add_argument("--body-sigmas", default="0,1,2,4",
                   help="doses for --experiment body, in standard deviations of the training states; increasing and "
                        "starting at 0, and the largest is also what the blind arm writes")
    p.add_argument("--body-direction", type=float, default=-1.0,
                   help="sign of the level change: negative installs a lower decoded water level (thirst), "
                        "positive a higher one (satiety)")
    p.add_argument("--max-distance", type=float, default=None,
                   help="skip events where the remembered cell is further than this. Homing has a range: the "
                        "approach rate is about 18 %% within 5 tiles and 2-4 %% beyond, on both a dense and a "
                        "sparse pilot, so an edit fired outside it is spent on an agent that was not going there")
    p.add_argument("--require-approach", action="store_true",
                   help="intervene only while the agent is closing on the remembered cell. Most events are the "
                        "opposite - 73 to 81 %% are departures - and there the target is behind the agent, so "
                        "momentum and the memory predict the same thing; on approach momentum predicts the agent "
                        "keeps going, so losing the goal is evidence against it rather than with it")
    p.add_argument("--approach-margin", type=float, default=0.5,
                   help="tiles the distance must have fallen by over the last 8 steps to count as approaching")
    p.add_argument("--max-path-collinearity", type=float, default=None, metavar="C",
                   help="intervene only where the remembered cell is not in the direction the agent came from: "
                        "|cos(offset, past-8 displacement)| <= C. Without it the two are collinear at a median of "
                        "0.98 and an edit along the read-out's axes is nearly an edit along the path code's")
    p.add_argument("--max-whitened", type=float, default=10.0,
                   help="refuse any write longer than this many standard deviations of the training "
                        "states; the experiments that produced results sit at 2-5, and every dose bug "
                        "so far was 14 or more")
    p.add_argument("--replay", action="store_true",
                   help="run every episode first without interventions and log the natural displacements")
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--maps-dir", required=True)
    p.add_argument("--config-path", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--map-seed", type=int, default=None)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--first-episode", type=int, default=0,
                   help="start at this episode index: completes a shard stopped by the time limit (same seeds as the "
                        "episodes the original job did not reach; write to a new --out-csv)")
    p.add_argument("--collection-seed", type=int, required=True)
    p.add_argument("--follow-steps", type=int, default=8)
    p.add_argument("--min-distance", type=int, default=3,
                   help="the remembered cell is at least this far (Manhattan; home_trip: Chebyshev from the home water)")
    p.add_argument("--eligibility", choices=ELIGIBILITY, default="nearest_water",
                   help="which offset makes an agent eligible and is logged as its own: the nearest remembered water, "
                        "or the home water on a trip (fictive displacement with --edit-target position)")
    p.add_argument("--min-age", type=int, default=8, help="no intervention before this age")
    p.add_argument("--balance-arms", action="store_true",
                   help="swap: offer each pair to the arm with the fewest pairs so far, so the arms fill evenly")
    p.add_argument("--match-heading", action="store_true",
                   help="swap pairs must also share the compass sector of their recent displacement")
    p.add_argument("--low-level", type=int, default=40)
    p.add_argument("--high-level", type=int, default=70)
    p.add_argument("--edit-target", choices=sorted(EDIT_TARGETS), default="water_offset",
                   help="quantity the edit installs: the remembered-water offset (A), the position (D), the water level (B) or the "
                        "home-water offset (oasis_departure)")
    p.add_argument("--shift-cells", type=float, default=5.0, help="position edit: how far the false position sits")
    p.add_argument("--level-value", type=float, default=90.0, help="water-level edit: the level the state is told")
    p.add_argument("--rotation", type=int, choices=sorted(ROTATIONS), default=90,
                   help="90 keeps 'towards the injected direction' orthogonal to 'away from the agent's own'")
    p.add_argument("--intervene-prob", type=float, default=0.1, help="chance of intervening at an eligible tick")
    p.add_argument("--needs", default="thirsty,fed",
                   help="need classes that may be intervened on: thirsty (water low, food high), hungry (food low, "
                        "water high) or fed (both high). Before 2026-09-18 the classes were thirsty and 'sated', "
                        "which was water only and held 31-67 %% hungry agents; those arms do not pool with fed ones")
    p.add_argument("--readout", default=None, help="npz written by linear_readout.py --save-readout (edit experiment)")
    p.add_argument("--donor-age-bins", type=int, default=1,
                   help="transplant: largest allowed difference between donor and recipient age bins")
    p.add_argument("--readout-h", default=None,
                   help="read-out fitted on h (transplant erases the memory from both h and --readout's c)")
    p.add_argument("--edit-state", choices=("c", "h", "both"), default="c",
                   help="which LSTM tensor the edit is written to; the action head reads h, the probes read c")
    p.add_argument("--steer", choices=("whitened", "pinv", "dim"), default="whitened",
                   help="axes the edit runs along: whitened is minimal in standard deviations of the states")
    p.add_argument("--hold-steps", type=int, default=0, help="re-apply the edit for this many follow steps")
    p.add_argument("--fade-hold", choices=FADE_HOLDS, default=None,
                   help="fade with --hold-steps: re-pin the event's value (pinned), re-remove alpha of the current "
                        "read-out each step (relative), or hold (1 - alpha) times the value of an unedited shadow "
                        "state plus alpha times the mean value (shadow); body with --hold-steps: shadow only, the "
                        "level change of the event held against an unedited shadow; required there and only there")
    p.add_argument("--freeze-actions", action="store_true",
                   help="replay the natural episode's actions instead of the policy's, so an edited agent sees "
                        "exactly the observations of the unedited run: what survives is the recurrence's own memory, "
                        "not a value the agent re-created by acting on it (needs --replay)")
    p.add_argument("--sham-hold", action="store_true",
                   help="held edits: add a third arm that re-installs the agent's own true value every step, so the "
                        "act of writing is controlled for with true information as well as with a random direction")
    p.add_argument("--intervention-seed", type=int, default=0)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--shadow-gap-log", default=None,
                   help="diagnosis: write every shadow-gap check of an unedited arm (alpha 0, sigma 0) to this csv")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    map_seed = resolve_map_seed(args.config_path, args.map_seed)
    rollout = InterventionRollout(
        experiment=args.experiment, follow_steps=args.follow_steps, min_distance=args.min_distance,
        min_age=args.min_age, low_level=args.low_level, high_level=args.high_level, rotation=args.rotation,
        readout=None if args.readout is None else load_readout(args.readout, EDIT_TARGETS[args.edit_target],
                                                               args.steer),
        edit_target=args.edit_target, shift_cells=args.shift_cells, level_value=args.level_value,
        hold_steps=args.hold_steps, edit_state=args.edit_state, match_heading=args.match_heading,
        donor_age_bins=args.donor_age_bins, balance_arms=args.balance_arms, eligibility=args.eligibility,
        cross_need=args.cross_need, patch_steps=args.patch_steps, patch_value=args.patch_value, replay=args.replay,
        lead_steps=args.lead_steps,
        edit_scheme=args.edit_scheme, fade_hold=args.fade_hold,
        sham_hold=args.sham_hold, freeze_actions=args.freeze_actions,
        max_whitened=args.max_whitened,
        max_path_collinearity=args.max_path_collinearity,
        require_approach=args.require_approach, approach_margin=args.approach_margin,
        max_distance=args.max_distance,
        body_sigmas=tuple(float(v) for v in args.body_sigmas.split(",") if v),
        body_direction=args.body_direction, shadow_gap_log=args.shadow_gap_log,
        readout_h=None if args.readout_h is None else load_readout(args.readout_h, EDIT_TARGETS[args.edit_target],
                                                                   args.steer),
        state_stats_h=None if args.readout_h is None else load_state_stats(args.readout_h), state_stats=None if args.readout is None else load_state_stats(args.readout),
        intervention_seed=args.intervention_seed, intervene_prob=args.intervene_prob,
        needs=tuple(n for n in args.needs.split(",") if n),
        states_per_life=1, collection_seed=args.collection_seed, fixed_ages=[1], obs_history=1,
        run_name=args.run_id, base_path=args.runs_dir, config_path=args.config_path,
        save_dir=os.path.join(os.path.dirname(os.path.abspath(args.out_csv)), "rollout"),
        maps_path=os.path.join(args.maps_dir, args.run_id, "pool"), debug=args.debug, mode="pool",
        ckp=args.ckp, map_seed=map_seed, device=args.device,
    )
    rollout.run(args.episodes, args.out_csv, first_episode=args.first_episode)


if __name__ == "__main__":
    main()
