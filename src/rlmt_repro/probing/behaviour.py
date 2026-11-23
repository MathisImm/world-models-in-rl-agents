"""Behavioural use of remembered resources: do agents move towards water (food) they saw earlier when they need it?

Five designs (--design).

single: one resource at a time. For every age t of every life in a protocol-v3 collection at which
  * no cell of the resource is in the agent's 3x3 view, and
  * at least one was seen earlier in the life (remembered) and at least one was never seen,
take the nearest remembered cell R and the nearest never-seen cell U at age t (Manhattan distance, moves are
4-neighbourhood) and follow the agent for the next `horizon` steps (states whose life ends earlier are dropped).
Outcomes: the change of the distance to R and to U (fixed target cells), whether the agent got closer, and whether it
drank (ate) within the horizon. States are split by the agent's level of that resource at t (need: low <= low_level,
sated >= high_level) and by how long ago R was last in view (1-8 steps, 9+ steps): an agent that just drank walks away
from the water it used, so returns to water seen a while ago are the clearer test. If memory is used, the approach to
R is stronger when the need is high than when sated, and stronger than the approach to U, which the agent cannot know.
The chance of getting closer to a fixed cell depends on its distance (a near cell is left by almost any move, a far one
is approached by chance about as often as left), and R is usually nearer than U, so the outcomes are also reported per
bin of the target's own distance at t; compare R and U, and low and sated, within one bin. Caveat: agents head for
unexplored ground, so U is no neutral reference.

crossed: two remembered targets under crossed needs (protocol v3 with depletion events). For every age t at which
  * no water cell and no foliage cell holding food is in the 3x3 view, and
  * a water cell and a foliage cell were seen earlier in the life (foliage rule "held_food_when_seen": only foliage
    that held food when it was last in view; "any": any foliage, eaten cells regrow),
take the nearest such water cell W and foliage cell F and follow the agent for `horizon` steps. States are grouped by
need: thirsty (water <= low_level and food >= high_level) and hungry (food <= low_level and water >= high_level).
Both targets are remembered, so exploration of unseen ground and whatever else distinguishes thirsty from hungry
movement act on both; need-directed use of memory predicts that thirsty agents approach W more than hungry ones do and
hungry agents approach F more than thirsty ones do. The statistic is the interaction
    [closer to W | thirsty - closer to W | hungry] - [closer to F | thirsty - closer to F | hungry]
(> 0 for got_closer, < 0 for distance_change), computed within bins of each target's own distance and recency (steps
since it was last in view) and pooled over the distance bins with weights min(n states) of the four groups ("matched").
Walking back: an agent that retraces its path returns to whatever it saw last, whatever its need, and a thirsty and
fed agent has often just eaten. States are therefore also split by which target was in view more recently; within
one split, retracing favours the same target in both need groups and cancels in the interaction.
Never-seen control: on the same states (and the same recency and more-recent splits, which refer to the remembered
targets), the same interaction for the nearest water and foliage cells never in view so far ("unseen_water-food").
An agent cannot remember those, so a non-zero control interaction reveals need-directed movement that does not need
memory (map regularities the policy learned, e.g. water-rich regions); "remembered-unseen" is the difference.
Place control: need also changes how agents move relative to ground they walked, whatever lies there (on sparse maps
thirsty agents approach remembered water exactly as often as visited grass at the same distance). For each remembered
target, a matched place is taken on the same state: a cell the agent occupied, with no water or foliage tile within
its 3x3 view (depleted or not), out of the current view, at a Manhattan distance within 1 of the target's, and last
occupied no later than the target was last in view - so it is at least as old a memory. Among candidates the closest
distance wins, then the smallest gap between the two ages, then row-major order. "water-place" and "food-place" are
the need effect on a target minus the need effect on its place (> 0 and < 0 when need-directed use is about the
resource, not the ground), "place_water-food" the crossed interaction of the places and "remembered-place" the
interaction of the targets minus it. States without a place drop out of the place targets only.

routes: how agents get back. A return event starts at an age t0 at which a remembered cell R of the resource is at
least `min_distance` away and not in view, and ends at the first age t1 <= t0 + `max_steps` at which R is in view;
events do not overlap. Each event is scored by
  * efficiency: the distance at t0 divided by the steps taken (1 = a straight line, lower = a detour),
  * novelty: the share of steps on cells the agent had never occupied before t0,
  * outbound overlap: the share of steps on the path the agent took from R to t0 (retracing).
First arrivals at cells the agent had never seen are collected the same way and serve as the search baseline: they
cannot be memory-guided. A direct, novel route to a remembered cell is the cognitive-map signature; retracing the
outbound path is route memory.

eaten_foliage: memory of when food was taken. Foliage regrows with a constant chance per tick, so a cell the agent
ate from long ago is likely to hold food again and one it ate from recently is not (m64 structured 63: still depleted
72 % of the time 1-8 steps after eating, 7 % after 65-128). For every age t at which no foliage holding food is in
view, take the nearest cell the agent ate from at most `recent_max` steps ago (R) and the nearest it ate from at least
`old_min` steps ago (O), both out of view (a food rise at age s is credited to the foliage cell the agent stood on at
s - 1; a rise off foliage raises), and follow the agent for `horizon` steps. States are grouped by food level (hungry
<= low_level, fed >= high_level). A hungry agent that keeps track of when it ate goes to O rather than R; the
statistic is closer to O minus closer to R on states where both lie in the same distance bin ("matched" pools the
bins, weighted by states), and its hungry - fed difference. Both targets were visited, so retracing and a preference
for known ground act on both; which one was visited more recently does not, so rows are also split by that
("old_seen_more_recently": O was in view more recently than R, where retracing favours O less than usual).

excursions: trips away from the home water (rules in rlmt_repro.drink_sites) and the choices made on them. The view is
3x3, so any return from a distance needs memory; which memory is the question.
  * trips: a trip starts at the last age t0 at which the home is in view before the agent reaches a Chebyshev distance
    of `min_distance` from it, and ends at the first of: beside the home
    again (one of its four neighbours, where it drinks from it; "returned"), a drink elsewhere
    ("drank_elsewhere"; a drink elsewhere before min_distance means there is no trip), or the end of the life
    ("ended"). Returned trips are described by their route from the apex (the turn: the last age at the largest
    Manhattan distance from the home): return steps, efficiency ((Manhattan distance at the apex - 1) / return steps; 1 = straight),
    and the shares of return steps on cells of the outbound leg (retracing) and on cells never occupied before the
    apex (a new route). Outcome shares are not split by anything seen at the apex: the apex of a trip that ends at
    another water lies next to it by construction;
  * choices: prospective states on trips, every `choice_every` ages. At age t the home is at least `min_distance`
    away, no water is in view, and a water cell seen earlier in the life (not the home, not within 1 of it, out of
    view) lies at least `margin` closer (Manhattan) than the home: the nearest such cell N. Outcome: what happens
    first after t - beside the home, a drink at N, a drink at any other water, or the end of the life. An agent heading
    for the nearest remembered water reaches N first; one going home passes it by. States are split by whether N was
    in view since the trip started ("n_seen_this_trip": retracing the outbound leg leads past N, so going home first
    works against retracing) or only before it ("n_seen_before_trip"), and by thirst at t (water <= low_level).
Rows: outcome shares per apex-distance bin (trips) or home-distance bin (choices), split and thirst, and the route
metrics of returned trips, averaged over lives with a bootstrap interval. Trips and choice states are written to
<out-csv stem>_trips.csv and <out-csv stem>_choices.csv.

Summaries average over lives first (states of one life are correlated) and report a bootstrap interval over lives.
"""
import argparse
import csv
import os

import numpy as np

from .episode_data import VIEW_RADIUS, first_seen_map, load_records
from ..drink_sites import DrinkMemory, drinking_cells
from .memory_probes import depletion_state

RESOURCES = {"water": (1, 2), "food": (4, 1)}  # material, vitals column
WATER, FOLIAGE = RESOURCES["water"][0], RESOURCES["food"][0]
RESULT_FIELDS = ["run", "ckp", "resource", "need", "target_recency", "target_distance", "target", "metric", "value",
                 "ci_low", "ci_high", "n_states", "n_lives", "horizon"]
CROSSED_FIELDS = ["run", "ckp", "foliage_rule", "target", "target_recency", "target_distance", "more_recent", "need",
                  "metric", "value", "ci_low", "ci_high", "n_states", "n_lives", "horizon", "low_level", "high_level"]
RECENCY_GROUPS = (("all", 1, 10 ** 9), ("seen_1-8_steps_ago", 1, 8), ("seen_9+_steps_ago", 9, 10 ** 9))
# Manhattan distance of the target cell at t; out of view means at least 2
DISTANCE_BINS = (("all", 0, 10 ** 9), ("2-3", 2, 3), ("4-6", 4, 6), ("7-12", 7, 12), ("13+", 13, 10 ** 9))
TARGET_COLUMNS = (("remembered", (2, 3)), ("never_seen", (4, 5)))  # distance at t, distance at t + horizon
FOLIAGE_RULES = ("held_food_when_seen", "any")
# crossed rows: age, food, water, remembered W (distance at t, at t + horizon, recency), remembered F (same), drank,
# ate, never-seen W (distance at t, at t + horizon), never-seen F (same), place matched to W (distance at t, at
# t + horizon), place matched to F (same); NaN where no never-seen cell is left or no place matches
CROSSED_COLUMNS = 19
# target: (distance at t, distance at t + horizon, recency column that selects the states)
CROSSED_TARGETS = (("water", (3, 4, 5)), ("food", (6, 7, 8)), ("water_unseen", (11, 12, 5)), ("food_unseen", (13, 14, 8)),
                   ("water_place", (15, 16, 5)), ("food_place", (17, 18, 8)))
CROSSED_PAIRS = (("water-food", "water", "food"), ("unseen_water-food", "water_unseen", "food_unseen"),
                 ("place_water-food", "water_place", "food_place"), ("water-place", "water", "water_place"),
                 ("food-place", "food", "food_place"))
CROSSED_INTAKE = (("drank_within_horizon", 9), ("ate_within_horizon", 10))
NEEDS = ("thirsty", "hungry")
ROUTE_FIELDS = ["run", "ckp", "resource", "need", "target", "target_recency", "metric", "value", "ci_low", "ci_high",
                "n_events", "n_lives", "min_distance", "max_steps"]
ROUTE_METRICS = (("efficiency", 5), ("novelty", 6), ("outbound_overlap", 7), ("steps", 4))
MORE_RECENT = ("any", "water", "food")  # which remembered target was in view more recently (ties only in "any")
EXCURSION_FIELDS = ["run", "ckp", "unit", "distance", "split", "thirst", "metric", "value", "ci_low", "ci_high", "n",
                    "n_lives", "min_distance", "margin", "choice_every", "low_level"]
TRIP_FIELDS = ["episode", "agent", "start", "apex", "end", "outcome", "home_row", "home_col", "home_bouts",
               "apex_distance", "water_at_apex", "return_steps", "efficiency", "retrace_share", "novel_share"]
CHOICE_FIELDS = ["episode", "agent", "age", "trip_start", "home_distance", "nearer_distance", "water",
                 "n_seen_this_trip", "first"]
APEX_BINS = (("all", 0, 10 ** 9), ("4-7", 4, 7), ("8-15", 8, 15), ("16+", 16, 10 ** 9))  # Chebyshev / Manhattan
EATEN_FIELDS = ["run", "ckp", "need", "target_distance", "split", "metric", "value", "ci_low", "ci_high", "n_states",
                "n_lives", "horizon", "recent_max", "old_min", "low_level", "high_level"]
# eaten_foliage rows: age, food, d_R, d_R later, since R eaten, R last in view, d_O, d_O later, since O eaten,
# O last in view, O holds food now (1) or not (0)
EATEN_COLUMNS = 11


# ---------------------------------------------------------------------------------------------------- single design
def approach_states(traj, vitals, tiles, material, column, horizon):
    """Rows (age, level, d_R(t), d_R(t+h), d_U(t), d_U(t+h), intake within h, steps since R was in view) for one life;
    see the module text."""
    cells = np.argwhere(tiles == material)
    if len(cells) == 0:
        return np.zeros((0, 8))
    first = first_seen_map(traj, tiles.shape)[cells[:, 0], cells[:, 1]]
    values = vitals[:, column].astype(np.int64)
    rows = []
    for t in range(len(traj) - horizon):
        pos = traj[t]
        d = np.abs(cells - pos).sum(1)
        if (np.abs(cells - pos) <= VIEW_RADIUS).all(1).any():
            continue
        seen = first <= t
        if not seen.any() or seen.all():
            continue
        r = np.flatnonzero(seen)[np.argmin(d[seen])]
        u = np.flatnonzero(~seen)[np.argmin(d[~seen])]
        later = traj[t + horizon]
        intake = bool((np.diff(values[t:t + horizon + 1]) > 0).any())
        in_view = (np.abs(traj[:t + 1] - cells[r]) <= VIEW_RADIUS).all(1)
        recency = t - int(np.flatnonzero(in_view)[-1])
        rows.append((t, values[t], d[r], np.abs(cells[r] - later).sum(), d[u], np.abs(cells[u] - later).sum(), intake,
                     recency))
    return np.array(rows, dtype=np.float64).reshape(-1, 8)


def life_bootstrap(per_life, rng, n_boot=2000):
    """Mean over lives of per-life means, with a percentile bootstrap interval over lives."""
    per_life = np.asarray(per_life, dtype=np.float64)
    if len(per_life) == 0:
        return np.nan, np.nan, np.nan
    boots = per_life[rng.integers(len(per_life), size=(n_boot, len(per_life)))].mean(1)
    return float(per_life.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _select(states_by_life, mask_fn):
    """{life: rows[mask_fn(rows)]} without the lives left empty."""
    groups = {life: rows[mask_fn(rows)] for life, rows in states_by_life.items()}
    return {life: rows for life, rows in groups.items() if len(rows)}


def summarise(states_by_life, low_level, high_level, rng):
    """Metric rows (need, recency group of R, distance bin of the target, target, metric, mean, ci_low, ci_high,
    n_states, n_lives) from {life: approach_states rows}."""
    out = []
    for need, keep in (("low", lambda lv: lv <= low_level), ("sated", lambda lv: lv >= high_level)):
        for group, lo, hi in RECENCY_GROUPS:
            base = _select(states_by_life, lambda r: keep(r[:, 1]) & (r[:, 7] >= lo) & (r[:, 7] <= hi))
            for dist, d_lo, d_hi in DISTANCE_BINS:
                for target, (a, b) in TARGET_COLUMNS:
                    groups = _select(base, lambda r: (r[:, a] >= d_lo) & (r[:, a] <= d_hi))
                    n_states = int(sum(len(r) for r in groups.values()))
                    change = [float((r[:, b] - r[:, a]).mean()) for r in groups.values()]
                    closer = [float((r[:, b] < r[:, a]).mean()) for r in groups.values()]
                    for metric, per_life in (("distance_change", change), ("got_closer", closer)):
                        out.append((need, group, dist, target, metric, *life_bootstrap(per_life, rng), n_states,
                                    len(groups)))
            intake = [float(r[:, 6].mean()) for r in base.values()]
            out.append((need, group, "all", "any", "intake_within_horizon", *life_bootstrap(intake, rng),
                        int(sum(len(r) for r in base.values())), len(base)))
    return out


# --------------------------------------------------------------------------------------------------- crossed design
def crossed_states(traj, vitals, tiles, events, horizon, foliage_rule):
    """Rows (see CROSSED_COLUMNS) for one life; see the module text. events: the episode's (tick, row, col, depleted
    flag) depletion events; the food state of a foliage cell at age t is its state at tick t."""
    if foliage_rule not in FOLIAGE_RULES:
        raise ValueError(f"foliage_rule must be one of {FOLIAGE_RULES}, got {foliage_rule!r}")
    n_ages = len(traj) - horizon
    if n_ages <= 0:
        return np.zeros((0, CROSSED_COLUMNS))
    ages = np.arange(len(traj))
    targets = []
    for material in (WATER, FOLIAGE):
        cells = np.argwhere(tiles == material)
        if len(cells) == 0:
            return np.zeros((0, CROSSED_COLUMNS))
        offset = np.abs(traj[:, None, :] - cells[None, :, :])  # (ages, cells, 2)
        in_view = (offset <= VIEW_RADIUS).all(2)
        dist = offset.sum(2)
        last = np.maximum.accumulate(np.where(in_view, ages[:, None], -1), axis=0)  # last age in view up to t
        usable = last >= 0
        visible = in_view
        if material == FOLIAGE:
            t_idx, c_idx = np.nonzero(in_view)
            depleted = np.zeros(in_view.shape, dtype=bool)
            depleted[t_idx, c_idx] = depletion_state(events, cells[c_idx, 0], cells[c_idx, 1], t_idx,
                                                     tiles.shape[0]) == 1
            if foliage_rule == "held_food_when_seen":
                usable &= ~depleted[np.maximum(last, 0), np.arange(len(cells))[None, :]]
            visible = in_view & ~depleted
        targets.append((visible.any(1), dist, last, usable))
    # place control: every cell the agent occupied, when it last did so up to each age, and whether it is open ground
    places, visit = np.unique(traj, axis=0, return_inverse=True)  # row-major
    occupied = np.zeros((len(traj), len(places)), dtype=bool)
    occupied[ages, visit.reshape(-1)] = True
    last_visit = np.maximum.accumulate(np.where(occupied, ages[:, None], -1), axis=0)
    resources = np.argwhere(np.isin(tiles, (WATER, FOLIAGE)))
    open_ground = ~(np.abs(places[:, None, :] - resources[None, :, :]) <= VIEW_RADIUS).all(2).any(1)
    place_offset = np.abs(traj[:, None, :] - places[None, :, :])
    place_dist, place_in_view = place_offset.sum(2), (place_offset <= VIEW_RADIUS).all(2)
    order = np.arange(len(places))
    food, water = vitals[:, 1].astype(np.int64), vitals[:, 2].astype(np.int64)
    rows = []
    for t in range(n_ages):
        if targets[0][0][t] or targets[1][0][t]:
            continue
        row, unseen, matched = [t, food[t], water[t]], [], []
        for _, dist, last, usable in targets:
            ok = usable[t]
            if not ok.any():
                break
            j = np.flatnonzero(ok)[np.argmin(dist[t, ok])]
            row += [dist[t, j], dist[t + horizon, j], t - last[t, j]]
            never = last[t] < 0
            if never.any():
                k = np.flatnonzero(never)[np.argmin(dist[t, never])]
                unseen += [dist[t, k], dist[t + horizon, k]]
            else:
                unseen += [np.nan, np.nan]
            gap = np.abs(place_dist[t] - dist[t, j])
            candidates = (open_ground & (last_visit[t] >= 0) & (last_visit[t] <= last[t, j]) & ~place_in_view[t]
                          & (gap <= 1))
            if candidates.any():
                c = np.flatnonzero(candidates)
                k = c[np.lexsort((order[c], last[t, j] - last_visit[t, c], gap[c]))[0]]
                matched += [place_dist[t, k], place_dist[t + horizon, k]]
            else:
                matched += [np.nan, np.nan]
        if len(row) < 9:
            continue
        drank = bool((np.diff(water[t:t + horizon + 1]) > 0).any())
        ate = bool((np.diff(food[t:t + horizon + 1]) > 0).any())
        rows.append(row + [drank, ate] + unseen + matched)
    return np.array(rows, dtype=np.float64).reshape(-1, CROSSED_COLUMNS)


def _percentiles(reps):
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        return np.nan, np.nan
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))


def summarise_crossed(states_by_life, low_level, high_level, rng, n_boot=1000):
    """Metric rows (target, recency group, distance bin, more recent target, need, metric, mean, ci_low, ci_high,
    n_states, n_lives) from {life: crossed_states rows}: per need group; need effect thirsty - hungry per target;
    interactions of the need effects (CROSSED_PAIRS) and remembered - unseen; need effects and interactions pooled
    over the distance bins ("matched")."""
    lives = [life for life, rows in states_by_life.items() if len(rows)]
    if not lives:
        raise ValueError("no crossed-need states")
    rows = np.concatenate([states_by_life[life] for life in lives])
    life_of = np.concatenate([np.full(len(states_by_life[life]), i) for i, life in enumerate(lives)])
    n_lives = len(lives)
    mult = np.stack([np.bincount(d, minlength=n_lives) for d in rng.integers(n_lives, size=(n_boot, n_lives))])
    mult = mult.astype(np.float64)
    need_mask = {"thirsty": (rows[:, 2] <= low_level) & (rows[:, 1] >= high_level),
                 "hungry": (rows[:, 1] <= low_level) & (rows[:, 2] >= high_level)}
    recent_mask = {"any": np.ones(len(rows), dtype=bool), "water": rows[:, 5] < rows[:, 8], "food": rows[:, 8] < rows[:, 5]}

    def group_mean(mask, per_state):
        counts = np.bincount(life_of[mask], minlength=n_lives)
        has = counts > 0
        per_life = np.bincount(life_of[mask], weights=per_state[mask], minlength=n_lives) / np.maximum(counts, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (mult @ per_life) / (mult @ has)
        point = float(per_life[has].mean()) if has.any() else np.nan
        return point, reps, int(counts.sum()), int(has.sum())

    def combine(parts, signs):
        point = sum(s * p[0] for s, p in zip(signs, parts))
        reps = sum(s * p[1] for s, p in zip(signs, parts))
        return point, reps, min(p[2] for p in parts), min(p[3] for p in parts)

    def pooled(results):  # {distance bin: (point, reps, n_states, n_lives)}, weighted by min(n states) of the groups
        weights = {d: r[2] for d, r in results.items() if np.isfinite(r[0]) and r[2] > 0}
        if not weights:
            return np.nan, np.full(n_boot, np.nan), 0, 0
        total = sum(weights.values())
        point = sum(w * results[d][0] for d, w in weights.items()) / total
        stacked = np.stack([results[d][1] for d in weights])
        w = np.array(list(weights.values()), dtype=np.float64)[:, None] * np.isfinite(stacked)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = np.nansum(w * np.nan_to_num(stacked), 0) / w.sum(0)
        return point, reps, int(total), min(results[d][3] for d in weights)

    out = []
    emit = lambda key, got: out.append((*key, got[0], *_percentiles(got[1]), got[2], got[3]))
    for need in NEEDS:
        for metric, column in CROSSED_INTAKE:
            emit(("any", "all", "all", "any", need, metric), group_mean(need_mask[need], rows[:, column]))
    groups = {}  # group means with their bootstrap replicates, for the need effects and interactions below
    with np.errstate(invalid="ignore"):  # NaN distances (no never-seen cell) fall out of every distance bin
        for recent in MORE_RECENT:
            for target, (a, b, rc) in CROSSED_TARGETS:
                metrics = (("got_closer", (rows[:, b] < rows[:, a]).astype(np.float64)),
                           ("distance_change", rows[:, b] - rows[:, a]))
                for group, lo, hi in RECENCY_GROUPS:
                    for dist, d_lo, d_hi in DISTANCE_BINS:
                        where = (recent_mask[recent] & (rows[:, rc] >= lo) & (rows[:, rc] <= hi) & (rows[:, a] >= d_lo)
                                 & (rows[:, a] <= d_hi))
                        for need in NEEDS:
                            for metric, per_state in metrics:
                                key = (target, group, dist, recent, need, metric)
                                groups[key] = group_mean(where & need_mask[need], per_state)
                                emit(key, groups[key])
    for recent in MORE_RECENT:
        for group, _, _ in RECENCY_GROUPS:
            for metric in ("got_closer", "distance_change"):
                effects = {target: {} for target, _ in CROSSED_TARGETS}
                interactions = {pair: {} for pair, _, _ in CROSSED_PAIRS}
                for dist, _, _ in DISTANCE_BINS:
                    parts = {}
                    for target, _ in CROSSED_TARGETS:
                        parts[target] = combine([groups[(target, group, dist, recent, "thirsty", metric)],
                                                 groups[(target, group, dist, recent, "hungry", metric)]], (1, -1))
                        emit((target, group, dist, recent, "thirsty-hungry", metric), parts[target])
                        effects[target][dist] = parts[target]
                    for pair, first, second in CROSSED_PAIRS:
                        interactions[pair][dist] = combine([parts[first], parts[second]], (1, -1))
                        emit((pair, group, dist, recent, "thirsty-hungry", metric), interactions[pair][dist])
                    emit(("remembered-unseen", group, dist, recent, "thirsty-hungry", metric),
                         combine([interactions["water-food"][dist], interactions["unseen_water-food"][dist]], (1, -1)))
                    emit(("remembered-place", group, dist, recent, "thirsty-hungry", metric),
                         combine([interactions["water-food"][dist], interactions["place_water-food"][dist]], (1, -1)))
                binned = lambda results: {d: r for d, r in results.items() if d != "all"}
                for target, results in effects.items():
                    emit((target, group, "matched", recent, "thirsty-hungry", metric), pooled(binned(results)))
                matched = {pair: pooled(binned(results)) for pair, results in interactions.items()}
                for pair, got in matched.items():
                    emit((pair, group, "matched", recent, "thirsty-hungry", metric), got)
                emit(("remembered-unseen", group, "matched", recent, "thirsty-hungry", metric),
                     combine([matched["water-food"], matched["unseen_water-food"]], (1, -1)))
                emit(("remembered-place", group, "matched", recent, "thirsty-hungry", metric),
                     combine([matched["water-food"], matched["place_water-food"]], (1, -1)))
    return out


# ------------------------------------------------------------------------------------------------ excursion design
def _home_track(traj, vitals, water, rises):
    """Home water cell and its bouts at every age (None before the first drink)."""
    memory, k, homes = DrinkMemory(), 0, []
    for t in range(len(traj)):
        while k < len(rises) and rises[k] <= t:
            memory.drink(int(rises[k]), traj[rises[k] - 1], water)
            k += 1
        home = memory.home()
        homes.append(None if home is None else (np.array(home[0]), home[1]))
    return homes


def excursions(traj, vitals, tiles, min_distance, margin, choice_every):
    """(trips, choices) for one life, lists of dicts (TRIP_FIELDS / CHOICE_FIELDS without episode and agent)."""
    if min_distance < 2 or margin < 1 or choice_every < 1:
        raise ValueError(f"need min_distance >= 2, margin >= 1 and choice_every >= 1, got {min_distance}, {margin}, "
                         f"{choice_every}")
    water_cells = np.argwhere(tiles == WATER)
    if len(water_cells) == 0:
        return [], []
    water = {(int(r), int(c)) for r, c in water_cells}
    index = {cell: k for k, cell in enumerate(sorted(water))}
    water_cells = np.array(sorted(water), dtype=np.int64)
    levels = vitals[:, 2].astype(np.int64)
    rises = np.flatnonzero(np.diff(levels) > 0) + 1
    T = len(traj)
    in_view = (np.abs(traj[:, None, :] - water_cells[None, :, :]) <= VIEW_RADIUS).all(2)  # (ages, cells)
    first_seen = np.where(in_view.any(0), np.argmax(in_view, axis=0), T)
    drink_cells = {int(u): [index[c] for c in drinking_cells(water, traj[u - 1])] for u in rises}
    homes = _home_track(traj, vitals, water, rises)
    trips, choices, t = [], [], 0
    while t < T:
        if homes[t] is None:
            t += 1
            continue
        home, bouts = homes[t]
        cheb = np.abs(traj - home).max(1)
        # A trip starts at the last age the home is in view before t_away and ends beside the home: on one of its four
        # neighbours, where the agent drinks from it (drink_sites; 22 Nov 2026, before, back in view, which counted
        # passing it diagonally as a return).
        beside = np.abs(traj - home).sum(1) == 1
        if cheb[t] > VIEW_RADIUS:
            t += 1
            continue
        away = np.flatnonzero(cheb[t:] >= min_distance)
        t_away = t + int(away[0]) if len(away) else T
        # The main water is the trip's at every age of it (23 Nov 2026). A drink before t_away that changes it - at
        # another water, or one counted for two cells of one water body - restarts the search at that age with the new
        # main water, also when the agent never gets min_distance from the old one; before, the trip kept the main water
        # of the age the search started from, and the search stopped there. A trip is thus decided by the ages up to its
        # t_away, as on_trip (collection/intervene.py) decides it on the life so far.
        changed = [u for u in range(t + 1, t_away) if not np.array_equal(homes[u][0], home)]
        if changed:
            t = changed[0]
            continue
        if len(away) == 0:
            break
        t0 = t_away - 1 - int(np.argmax(cheb[t:t_away][::-1] <= VIEW_RADIUS))  # last age with the home in view
        home_index = index[(int(home[0]), int(home[1]))]
        # A drink at another water ends a trip from its start (22 Nov 2026; before, only from t_away): one before the
        # agent is min_distance out ends it before it was ever that far, so there is no trip, and the search resumes
        # there. The main water is therefore the same at every age of a trip.
        elsewhere = [u for u in range(t0 + 1, t_away) if u in drink_cells and home_index not in drink_cells[u]]
        if elsewhere:
            t = elsewhere[0]
            continue
        end, outcome = T - 1, "ended"
        for u in range(t_away, T):
            if u in drink_cells and home_index not in drink_cells[u]:
                end, outcome = u, "drank_elsewhere"
                break
            if beside[u]:
                end, outcome = u, "returned"
                break
        if any(not np.array_equal(homes[u][0], home) for u in range(t0, end)):
            raise RuntimeError(f"trip from age {t0}: the main water {tuple(home)} changes before its end at {end}")
        # The turn: the last age at the largest walking (Manhattan) distance from the main water, after which the agent
        # is never as far again on this trip (22 Nov 2026; before, the first age at the largest Chebyshev distance).
        manh = np.abs(traj[t0:end + 1] - home).sum(1)
        apex = t0 + len(manh) - 1 - int(np.argmax(manh[::-1]))
        d_apex = int(manh[apex - t0])
        trip = {"start": t0, "apex": apex, "end": end, "outcome": outcome, "home_row": int(home[0]),
                "home_col": int(home[1]), "home_bouts": bouts, "apex_distance": int(cheb[apex]),
                "water_at_apex": int(levels[apex]), "return_steps": np.nan, "efficiency": np.nan,
                "retrace_share": np.nan, "novel_share": np.nan}
        if outcome == "returned" and end > apex:
            outbound = {(int(r), int(c)) for r, c in traj[t0:apex + 1]}
            before = {(int(r), int(c)) for r, c in traj[:apex + 1]}
            inbound = [(int(r), int(c)) for r, c in traj[apex + 1:end + 1]]
            trip.update(return_steps=end - apex, efficiency=(d_apex - 1) / (end - apex),
                        retrace_share=float(np.mean([cell in outbound for cell in inbound])),
                        novel_share=float(np.mean([cell not in before for cell in inbound])))
        trips.append(trip)
        others = np.abs(water_cells - home).max(1) > VIEW_RADIUS
        for u in range(t_away, end, choice_every):
            if cheb[u] < min_distance or in_view[u].any():
                continue
            d_home = int(np.abs(traj[u] - home).sum())
            d = np.abs(water_cells - traj[u]).sum(1)
            candidates = np.flatnonzero(others & (first_seen <= u) & (d <= d_home - margin))
            if len(candidates) == 0:
                continue
            n = int(candidates[np.argmin(d[candidates])])
            first = "ended"
            for v in range(u + 1, T):
                if v in drink_cells:
                    if n in drink_cells[v]:
                        first = "drank_at_nearer"
                        break
                    if home_index not in drink_cells[v]:
                        first = "drank_elsewhere"
                        break
                if beside[v]:
                    first = "home"
                    break
            choices.append({"age": u, "trip_start": t0, "home_distance": d_home, "nearer_distance": int(d[n]),
                            "water": int(levels[u]), "n_seen_this_trip": bool(in_view[t0:u + 1, n].any()),
                            "first": first})
        t = end + 1
    return trips, choices


def _shares(groups, key, values, rng, label):
    """Rows of the share of each value of `key` per life, over lives."""
    rows = []
    n = sum(len(v) for v in groups.values())
    for value in values:
        per_life = [float(np.mean([x[key] == value for x in v])) for v in groups.values()]
        rows.append((*label, f"share_{value}", *life_bootstrap(per_life, rng), n, len(groups)))
    return rows


def summarise_excursions(trips_by_life, choices_by_life, low_level, rng):
    """Metric rows (unit, distance bin, split, thirst, metric, mean, ci_low, ci_high, n, n_lives)."""
    thirsts = {"all": lambda level: True, "thirsty": lambda level: level <= low_level,
               "not_thirsty": lambda level: level > low_level}
    out = []
    for bin_name, lo, hi in APEX_BINS:
        for thirst, keep in thirsts.items():
            groups = {life: [tr for tr in v if lo <= tr["apex_distance"] <= hi and keep(tr["water_at_apex"])]
                      for life, v in trips_by_life.items()}
            groups = {life: v for life, v in groups.items() if v}
            out += _shares(groups, "outcome", ("returned", "drank_elsewhere", "ended"), rng,
                           ("trips", bin_name, "all", thirst))
            returned = {life: [tr for tr in v if tr["outcome"] == "returned" and np.isfinite(tr["efficiency"])]
                        for life, v in groups.items()}
            returned = {life: v for life, v in returned.items() if v}
            for metric in ("return_steps", "efficiency", "retrace_share", "novel_share"):
                per_life = [float(np.mean([tr[metric] for tr in v])) for v in returned.values()]
                out.append(("trips", bin_name, "all", thirst, metric, *life_bootstrap(per_life, rng),
                            sum(len(v) for v in returned.values()), len(returned)))
    splits = {"all": lambda ch: True, "n_seen_this_trip": lambda ch: ch["n_seen_this_trip"],
              "n_seen_before_trip": lambda ch: not ch["n_seen_this_trip"]}
    for bin_name, lo, hi in APEX_BINS:
        for split, keep_split in splits.items():
            for thirst, keep in thirsts.items():
                groups = {life: [ch for ch in v if lo <= ch["home_distance"] <= hi and keep_split(ch)
                                 and keep(ch["water"])] for life, v in choices_by_life.items()}
                groups = {life: v for life, v in groups.items() if v}
                out += _shares(groups, "first", ("home", "drank_at_nearer", "drank_elsewhere", "ended"), rng,
                               ("choices", bin_name, split, thirst))
    return out


# -------------------------------------------------------------------------------------------- eaten-foliage design
def eaten_foliage_states(traj, vitals, tiles, events, horizon, recent_max, old_min):
    """Rows (see EATEN_COLUMNS) for one life; see the module text."""
    if not 0 < recent_max < old_min:
        raise ValueError(f"need 0 < recent_max < old_min, got {recent_max} and {old_min}")
    food = vitals[:, 1].astype(np.int64)
    rises = np.flatnonzero(np.diff(food) > 0) + 1
    for s_ in rises:
        if tiles[traj[s_ - 1][0], traj[s_ - 1][1]] != FOLIAGE:
            raise ValueError(f"food rose at age {s_} off foliage, at {tuple(traj[s_ - 1])}")
    foliage = np.argwhere(tiles == FOLIAGE)
    if len(foliage) == 0 or len(rises) == 0:
        return np.zeros((0, EATEN_COLUMNS))
    ages = np.arange(len(traj))
    offset = np.abs(traj[:, None, :] - foliage[None, :, :])
    in_view = (offset <= VIEW_RADIUS).all(2)
    t_idx, c_idx = np.nonzero(in_view)
    depleted_seen = np.zeros(in_view.shape, dtype=bool)
    depleted_seen[t_idx, c_idx] = depletion_state(events, foliage[c_idx, 0], foliage[c_idx, 1], t_idx,
                                                  tiles.shape[0]) == 1
    food_in_view = (in_view & ~depleted_seen).any(1)
    last_view = np.maximum.accumulate(np.where(in_view, ages[:, None], -1), axis=0)
    index = {(int(r), int(c)): k for k, (r, c) in enumerate(foliage)}
    last_eat = np.full((len(traj), len(foliage)), -1)
    for s_ in rises:
        last_eat[s_:, index[(int(traj[s_ - 1][0]), int(traj[s_ - 1][1]))]] = s_
    rows = []
    for t in range(len(traj) - horizon):
        if food_in_view[t]:
            continue
        eaten = last_eat[t] >= 0
        since = t - last_eat[t]
        out = ~in_view[t]
        pick = []
        for mask in (eaten & out & (since <= recent_max), eaten & out & (since >= old_min)):
            if not mask.any():
                break
            dist = offset[t].sum(1)
            pick.append(np.flatnonzero(mask)[np.argmin(dist[mask])])
        if len(pick) < 2:
            continue
        row = [t, food[t]]
        for j in pick:
            row += [offset[t, j].sum(), offset[t + horizon, j].sum(), since[j], last_view[t, j]]
        o = pick[1]
        row.append(1 - int(depletion_state(events, foliage[o:o + 1, 0], foliage[o:o + 1, 1], np.array([t]),
                                           tiles.shape[0])[0]))
        rows.append(row)
    return np.array(rows, dtype=np.float64).reshape(-1, EATEN_COLUMNS)


def summarise_eaten(states_by_life, low_level, high_level, rng):
    """Metric rows (need, distance bin, split, metric, mean, ci_low, ci_high, n_states, n_lives): closer to R, closer
    to O and O - R on states with both targets in one distance bin, per bin and pooled ("matched"), for hungry and fed
    states and their difference."""
    splits = {"all": lambda r: np.ones(len(r), dtype=bool), "old_seen_more_recently": lambda r: r[:, 9] > r[:, 5],
              "recent_seen_more_recently": lambda r: r[:, 5] > r[:, 9], "old_holds_food": lambda r: r[:, 10] == 1,
              "old_depleted": lambda r: r[:, 10] == 0}
    needs = {"hungry": lambda r: r[:, 1] <= low_level, "fed": lambda r: r[:, 1] >= high_level}
    bins = [b for b in DISTANCE_BINS if b[0] != "all"]
    out, per_life = [], {}
    for split, keep in splits.items():
        for need, level in needs.items():
            groups = {}
            for life, rows in states_by_life.items():
                sel = rows[keep(rows) & level(rows)]
                if len(sel):
                    groups[life] = sel
            matched = {}
            for name, lo, hi in bins:
                both = {life: r[(r[:, 2] >= lo) & (r[:, 2] <= hi) & (r[:, 6] >= lo) & (r[:, 6] <= hi)]
                        for life, r in groups.items()}
                both = {life: r for life, r in both.items() if len(r)}
                matched[name] = both
            pooled = {}
            for life in groups:
                parts = [matched[name][life] for name, _, _ in bins if life in matched[name]]
                if parts:
                    pooled[life] = np.concatenate(parts)
            for name, sub in list(matched.items()) + [("matched", pooled)]:
                n_states = int(sum(len(r) for r in sub.values()))
                metrics = {"closer_recent": [float((r[:, 3] < r[:, 2]).mean()) for r in sub.values()],
                           "closer_old": [float((r[:, 7] < r[:, 6]).mean()) for r in sub.values()],
                           "old_minus_recent": [float(((r[:, 7] < r[:, 6]).astype(float)
                                                       - (r[:, 3] < r[:, 2])).mean()) for r in sub.values()]}
                for metric, values in metrics.items():
                    out.append((need, name, split, metric, *life_bootstrap(values, rng), n_states, len(sub)))
                if name == "matched":
                    per_life[(split, need)] = {life: float(((r[:, 7] < r[:, 6]).astype(float)
                                                            - (r[:, 3] < r[:, 2])).mean()) for life, r in sub.items()}
    for split in splits:
        hungry, fed = per_life[(split, "hungry")], per_life[(split, "fed")]
        if hungry and fed:
            h, f = np.array(list(hungry.values())), np.array(list(fed.values()))
            boots = (h[rng.integers(len(h), size=(2000, len(h)))].mean(1)
                     - f[rng.integers(len(f), size=(2000, len(f)))].mean(1))
            value = float(h.mean() - f.mean())
            out.append(("hungry-fed", "matched", split, "old_minus_recent", value, float(np.percentile(boots, 2.5)),
                        float(np.percentile(boots, 97.5)), len(h) + len(f), len(set(hungry) | set(fed))))
    return out


# ---------------------------------------------------------------------------------------------------- route design
def route_events(traj, vitals, tiles, events, material, column, horizon, foliage_rule, min_distance, max_steps):
    """Rows (age, level, remembered flag, distance at t0, steps taken, efficiency, novelty, outbound overlap, recency)
    for one life; see the module text. `horizon` is unused here and kept for a common call signature."""
    cells = np.argwhere(tiles == material)
    if len(cells) == 0:
        return np.zeros((0, 9))
    ages = np.arange(len(traj))
    offset = np.abs(traj[:, None, :] - cells[None, :, :])
    in_view = (offset <= VIEW_RADIUS).all(2)
    dist = offset.sum(2)
    last = np.maximum.accumulate(np.where(in_view, ages[:, None], -1), axis=0)
    usable = last >= 0
    visible = in_view
    if material == FOLIAGE:
        t_idx, c_idx = np.nonzero(in_view)
        depleted = np.zeros(in_view.shape, dtype=bool)
        depleted[t_idx, c_idx] = depletion_state(events, cells[c_idx, 0], cells[c_idx, 1], t_idx, tiles.shape[0]) == 1
        if foliage_rule == "held_food_when_seen":
            usable &= ~depleted[np.maximum(last, 0), np.arange(len(cells))[None, :]]
        visible = in_view & ~depleted
    first_visit = {}
    for t, pos in enumerate(traj):
        first_visit.setdefault((int(pos[0]), int(pos[1])), t)
    values = vitals[:, column].astype(np.int64)
    rows, t0 = [], 0
    while t0 < len(traj) - 1:
        if visible[t0].any():
            t0 += 1
            continue
        arrivals_here = []
        for remembered, pool in ((1, usable[t0]), (0, last[t0] < 0)):
            far = pool & (dist[t0] >= min_distance)
            if not far.any():
                continue
            target = np.flatnonzero(far)[np.argmin(dist[t0, far])]
            arrivals = np.flatnonzero(in_view[t0 + 1:t0 + max_steps + 1, target])
            if len(arrivals) == 0:
                continue
            t1 = t0 + 1 + int(arrivals[0])
            steps = t1 - t0
            walked = [(int(r), int(c)) for r, c in traj[t0 + 1:t1 + 1]]
            novelty = float(np.mean([first_visit[cell] >= t0 for cell in walked]))
            out_from = int(last[t0, target])
            outbound = {(int(r), int(c)) for r, c in traj[out_from:t0 + 1]} if remembered else set()
            overlap = float(np.mean([cell in outbound for cell in walked])) if remembered else np.nan
            rows.append((t0, values[t0], remembered, dist[t0, target], steps, dist[t0, target] / steps, novelty,
                         overlap, t0 - out_from if remembered else -1))
            arrivals_here.append(t1)
        t0 = min(arrivals_here) if arrivals_here else t0 + 1  # events do not overlap
    return np.array(rows, dtype=np.float64).reshape(-1, 9)


def summarise_routes(events_by_life, low_level, high_level, rng):
    """Metric rows (need, target, recency group, metric, mean, ci_low, ci_high, n_events, n_lives)."""
    out = []
    for need, keep in (("low", lambda lv: lv <= low_level), ("sated", lambda lv: lv >= high_level), ("all", lambda lv: lv >= 0)):
        for target, remembered in (("remembered", 1), ("never_seen", 0)):
            for group, lo, hi in RECENCY_GROUPS if remembered else (("all", -1, 10 ** 9),):
                rows = _select(events_by_life, lambda r: (keep(r[:, 1]) & (r[:, 2] == remembered)
                                                          & (r[:, 8] >= lo) & (r[:, 8] <= hi)))
                n_events = int(sum(len(r) for r in rows.values()))
                for metric, column in ROUTE_METRICS:
                    per_life = [float(np.nanmean(r[:, column])) for r in rows.values() if np.isfinite(r[:, column]).any()]
                    out.append((need, target, group, metric, *life_bootstrap(per_life, rng), n_events, len(rows)))
    return out


# ------------------------------------------------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Approach to remembered resources by need (protocol-v3 episodes).")
    p.add_argument("--episodes-dir", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--design", choices=("single", "crossed", "routes", "eaten_foliage", "excursions"), required=True,
                   help="see the module text")
    p.add_argument("--margin", type=int, default=None,
                   help="excursions (required there): a seen water counts as nearer when this much closer than home")
    p.add_argument("--choice-every", type=int, default=None, help="excursions (required there): choice states every k ages")
    p.add_argument("--recent-max", type=int, default=None, help="eaten_foliage (required there): R eaten at most this long ago")
    p.add_argument("--old-min", type=int, default=None, help="eaten_foliage (required there): O eaten at least this long ago")
    p.add_argument("--min-distance", type=int, default=4, help="routes: the target is at least this far at the start; excursions: a trip reaches this Chebyshev "
                        "distance from the home water")
    p.add_argument("--max-steps", type=int, default=32, help="routes: an arrival within this many steps counts")
    p.add_argument("--foliage-rule", choices=FOLIAGE_RULES, default=None,
                   help="crossed design (required there): which remembered foliage counts as a food target")
    p.add_argument("--horizon", type=int, required=True, help="steps followed after each state")
    p.add_argument("--low-level", type=int, required=True,
                   help="single: need at or below this level; crossed: the needed resource at or below this")
    p.add_argument("--high-level", type=int, required=True,
                   help="single: sated at or above this level; crossed: the other resource at or above this")
    p.add_argument("--seed", type=int, required=True, help="bootstrap seed")
    p.add_argument("--out-csv", required=True)
    args = p.parse_args(argv)
    if (args.design in ("crossed", "routes")) != (args.foliage_rule is not None):
        p.error("--foliage-rule is required with --design crossed or routes and not accepted otherwise")
    if (args.design == "eaten_foliage") != (args.recent_max is not None and args.old_min is not None):
        p.error("--recent-max and --old-min are required with --design eaten_foliage and not accepted otherwise")
    if args.design != "eaten_foliage" and (args.recent_max is not None or args.old_min is not None):
        p.error("--recent-max and --old-min are only accepted with --design eaten_foliage")
    if (args.design == "excursions") != (args.margin is not None and args.choice_every is not None):
        p.error("--margin and --choice-every are required with --design excursions and not accepted otherwise")
    return args


def _write(path, fields, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    if os.path.exists(args.out_csv):
        raise SystemExit(f"{args.out_csv} exists; choose a new file")
    records = load_records(args.episodes_dir, "final", split_seed=0)  # all lives; the split is irrelevant here
    if records.vitals is None:
        raise SystemExit("behaviour needs a protocol-v3 collection (vitals per step)")
    rng = np.random.default_rng(args.seed)
    rows = []
    if args.design == "routes":
        if any(d is None for d in records.depletions):
            raise SystemExit("the routes design needs depletion events (protocol v2+)")
        for resource, (material, column) in RESOURCES.items():
            per_life = {}
            for (e, aid), traj in records.trajectories.items():
                got = route_events(traj.astype(np.int64), records.vitals[(e, aid)], records.tiles[e],
                                   records.depletions[e], material, column, args.horizon, args.foliage_rule,
                                   args.min_distance, args.max_steps)
                if len(got):
                    per_life[(e, aid)] = got
            if not per_life:
                raise SystemExit(f"no route events for {resource}")
            for need, target, group, metric, value, lo, hi, n_events, n_lives in summarise_routes(
                    per_life, args.low_level, args.high_level, rng):
                rows.append({"run": args.run_id, "ckp": args.ckp, "resource": resource, "need": need, "target": target,
                             "target_recency": group, "metric": metric, "value": value, "ci_low": lo, "ci_high": hi,
                             "n_events": n_events, "n_lives": n_lives, "min_distance": args.min_distance,
                             "max_steps": args.max_steps})
        _write(args.out_csv, ROUTE_FIELDS, rows)
        for r in rows:
            if r["target_recency"] in ("all", "seen_9+_steps_ago") and r["metric"] != "steps":
                print(f"{r['resource']:5s} need {r['need']:5s} {r['target']:10s} {r['target_recency']:18s} "
                      f"{r['metric']:16s} {r['value']:7.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] "
                      f"events {r['n_events']} lives {r['n_lives']}")
        return
    if args.design == "excursions":
        trips_by_life, choices_by_life, trip_rows, choice_rows = {}, {}, [], []
        for (e, aid), traj in records.trajectories.items():
            trips, choices = excursions(traj.astype(np.int64), records.vitals[(e, aid)], records.tiles[e],
                                        args.min_distance, args.margin, args.choice_every)
            if trips:
                trips_by_life[(e, aid)] = trips
                trip_rows += [{"episode": e, "agent": aid, **tr} for tr in trips]
            if choices:
                choices_by_life[(e, aid)] = choices
                choice_rows += [{"episode": e, "agent": aid, **ch} for ch in choices]
        if not trips_by_life:
            raise SystemExit("no excursions")
        for unit, dist, split, thirst, metric, value, lo, hi, n, n_lives in summarise_excursions(
                trips_by_life, choices_by_life, args.low_level, rng):
            rows.append({"run": args.run_id, "ckp": args.ckp, "unit": unit, "distance": dist, "split": split,
                         "thirst": thirst, "metric": metric, "value": value, "ci_low": lo, "ci_high": hi, "n": n,
                         "n_lives": n_lives, "min_distance": args.min_distance, "margin": args.margin,
                         "choice_every": args.choice_every, "low_level": args.low_level})
        _write(args.out_csv, EXCURSION_FIELDS, rows)
        stem = os.path.splitext(args.out_csv)[0]
        _write(stem + "_trips.csv", TRIP_FIELDS, trip_rows)
        _write(stem + "_choices.csv", CHOICE_FIELDS, choice_rows)
        for r in rows:
            if r["distance"] in ("all", "8-15") and r["thirst"] != "not_thirsty" and r["metric"] in (
                    "share_returned", "share_home", "share_drank_at_nearer", "retrace_share", "novel_share"):
                print(f"{r['unit']:7s} {r['distance']:5s} {r['split']:19s} {r['thirst']:8s} {r['metric']:22s} "
                      f"{r['value']:7.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] n {r['n']} lives {r['n_lives']}")
        return
    if args.design == "eaten_foliage":
        if any(d is None for d in records.depletions):
            raise SystemExit("the eaten_foliage design needs depletion events (protocol v2+)")
        states = {}
        for (e, aid), traj in records.trajectories.items():
            got = eaten_foliage_states(traj.astype(np.int64), records.vitals[(e, aid)], records.tiles[e],
                                       records.depletions[e], args.horizon, args.recent_max, args.old_min)
            if len(got):
                states[(e, aid)] = got
        if not states:
            raise SystemExit("no eaten_foliage states")
        for need, dist, split, metric, value, lo, hi, n_states, n_lives in summarise_eaten(
                states, args.low_level, args.high_level, rng):
            rows.append({"run": args.run_id, "ckp": args.ckp, "need": need, "target_distance": dist, "split": split,
                         "metric": metric, "value": value, "ci_low": lo, "ci_high": hi, "n_states": n_states,
                         "n_lives": n_lives, "horizon": args.horizon, "recent_max": args.recent_max,
                         "old_min": args.old_min, "low_level": args.low_level, "high_level": args.high_level})
        _write(args.out_csv, EATEN_FIELDS, rows)
        for r in rows:
            if r["target_distance"] == "matched":
                print(f"{r['need']:10s} {r['split']:26s} {r['metric']:16s} {r['value']:7.3f} "
                      f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] states {r['n_states']} lives {r['n_lives']}")
        return
    if args.design == "crossed":
        if any(d is None for d in records.depletions):
            raise SystemExit("the crossed design needs depletion events (protocol v2+)")
        states = {}
        for (e, aid), traj in records.trajectories.items():
            got = crossed_states(traj.astype(np.int64), records.vitals[(e, aid)], records.tiles[e],
                                 records.depletions[e], args.horizon, args.foliage_rule)
            if len(got):
                states[(e, aid)] = got
        for target, group, dist, recent, need, metric, value, lo, hi, n_states, n_lives in summarise_crossed(
                states, args.low_level, args.high_level, rng):
            rows.append({"run": args.run_id, "ckp": args.ckp, "foliage_rule": args.foliage_rule, "target": target,
                         "target_recency": group, "target_distance": dist, "more_recent": recent, "need": need,
                         "metric": metric, "value": value, "ci_low": lo, "ci_high": hi, "n_states": n_states,
                         "n_lives": n_lives, "horizon": args.horizon, "low_level": args.low_level,
                         "high_level": args.high_level})
        _write(args.out_csv, CROSSED_FIELDS, rows)
        shown = ("water-food", "unseen_water-food", "remembered-unseen", "water-place", "food-place", "place_water-food",
                 "remembered-place", "any")
        for r in rows:
            if r["target"] in shown and r["target_distance"] in ("all", "matched") and r["metric"] != "distance_change":
                print(f"{r['target']:17s} {r['target_recency']:18s} {r['target_distance']:7s} recent {r['more_recent']:5s} "
                      f"{r['need']:14s} {r['metric']:22s} {r['value']:7.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] "
                      f"states {r['n_states']} lives {r['n_lives']}")
        return
    for resource, (material, column) in RESOURCES.items():
        states = {}
        for (e, aid), traj in records.trajectories.items():
            got = approach_states(traj.astype(np.int64), records.vitals[(e, aid)], records.tiles[e], material, column,
                                  args.horizon)
            if len(got):
                states[(e, aid)] = got
        for need, group, dist, target, metric, value, lo, hi, n_states, n_lives in summarise(
                states, args.low_level, args.high_level, rng):
            rows.append({"run": args.run_id, "ckp": args.ckp, "resource": resource, "need": need,
                         "target_recency": group, "target_distance": dist, "target": target,
                         "metric": metric, "value": value, "ci_low": lo, "ci_high": hi, "n_states": n_states,
                         "n_lives": n_lives, "horizon": args.horizon})
    _write(args.out_csv, RESULT_FIELDS, rows)
    for r in rows:
        if r["target_distance"] != "all":
            continue
        print(f"{r['resource']:5s} need {r['need']:5s} {r['target_recency']:18s} {r['target']:10s} {r['metric']:22s} {r['value']:7.3f} "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] states {r['n_states']} lives {r['n_lives']}")


if __name__ == "__main__":
    main()
