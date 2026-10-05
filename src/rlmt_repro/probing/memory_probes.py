"""Memory probes on episode records: what the recurrent state keeps about the map and the agent's own past beyond the
current observation.

Map targets (egocentric window of radius R around the agent, one MLP head per cell, class-weighted cross-entropy)
  * layout_patch: tile class (water, grass, foliage) of every resource cell (initial map)
  * resource_patch: food available (0) or depleted (1) on every foliage cell at the record's tick (protocol v2+)
  * food_age_patch: for depleted foliage cells, ticks since they were eaten in bins 0-4, 5-16, 17-64, 65+ (v2+).
    Regrowth is memoryless in NMMO (a constant respawn probability per tick), so this measures bookkeeping, not a
    quantity the agent needs
Remembered resources (Huber regression)
  * nearest_water / nearest_foliage: offset (row, col) to the nearest cell of that type seen earlier in the life, for
    records with none of it in view; also reported by the agent's current level of that resource (low, mid, high), by
    how long ago the target was last in view, and by whether the agent was closer to it 8 steps earlier (walked away
    from it; an agent that remembers where it came from finds such targets without a map)
    For both, "closer_to_target_than_other_resource": on records where the nearest remembered water and foliage lie
    in opposite directions (angle > 90 degrees), the share of predictions nearer to the probe's own target than to the
    other resource; chance is the same share for the train-mean prediction. A state that only knows where the agent
    walked cannot tell which remembered place held water; this is the resource-specificity check
  * nearest_available_foliage (protocol v2+): offset to the nearest foliage cell seen earlier in the life that holds
    food at the record's tick, for records with no foliage in view (as nearest_foliage). Where the nearest remembered
    foliage is depleted the two targets differ, and only a memory of when cells were eaten (or last seen) can tell
  * home_water / last_drink_water (protocol v3): offset to the water cell the agent has drunk from in the most bouts so
    far and to the site of its latest drink (rules in rlmt_repro.drink_sites), for records with no water in view. On
    dense structured maps agents keep returning to one home water, which at sampled states is the nearest remembered
    water cell about 80 % of the time; Huber regression, error in tiles
Path memory (trajectories)
  * past_offset_<k> (k = 1, 2, 4, 8, 16, 32): displacement from the current position to the position k steps earlier,
    for records at least k steps into the life; Huber regression, error in tiles
  * spawn_offset: the same for the spawn cell (the homing vector, the path integral since birth)
  * spawn_position / position_absolute: the spawn cell and the current cell in playable map coordinates. Comparing the
    three tells apart dead reckoning (spawn offset decodable, absolute coordinates not) from a map-anchored code
Own history (protocol v3: vitals and actions per step)
  * since_food / since_water: steps since the agent last ate / drank (or since spawn), Huber regression on log1p
  * eat_within_8 / drink_within_8 / die_within_8: whether the event happens in the next 8 steps (records whose life is
    cut by the horizon before that are excluded); class-weighted cross-entropy
Prediction, balanced (protocol v3)
  * water_in_view_within_<k> / foliage_in_view_within_<k> (k = 1, 2, 3, 8): from records with none of that resource in
    view, does a cell of it (holding food, for foliage) come into view within k steps? The majority class is
    subsampled per split, so the classes are balanced and chance is 0.5
  * next_view_balanced: next_view with at most one cell per class kept per record, so the fit is not dominated by grass
Prediction (protocol v3)
  * next_view: class (water, grass, foliage, scrub) of the 9 tiles of the next 3x3 view, from the input plus the move
    chosen at the record's age; scored for cells that stay in view, and for cells that enter it (seen before or never)

Patch targets are scored by cell recency, the steps since the cell was last in the 3x3 view: in view (0), 1, 2-3,
4-8, 9-32, 33+ and never seen, with balanced accuracy. The reference model "recall" answers layout and resource
cells from the last time they were in view (perfect memory) and unseen cells with the most frequent train class.

Inputs are the recorded ones, frame stacks of the last k observations (obs_hist2/4/8, v2+), the agent's age (clock),
the true position (agent_position) and nothing (none). The observation already holds the age (time alive) and the
health, food and water bars, but no position. Path-integration controls (vitals need v3) are a perfect record of the
agent's own path: path32 = the displacement from the current position to each of the last 32 positions; path32_vitals
adds the food and water levels at those ages; obs_hist8_path8 = the 8-observation buffer with the displacement of every
frame (a buffer that knows where each frame was seen); obs_hist8_path32(_vitals) = the buffer plus path32(_vitals). A
recurrent state that beats the buffer only by knowing where the agent has been does not beat these controls. Fits
select on the map-grouped validation split and are evaluated once on the test split.

Classifiers use class-weighted cross-entropy, which makes them predict the rare classes (water, foliage) often, so
balanced accuracy mostly reflects recall. Patch and next-view targets therefore also report macro-F1 and, from the
predicted probabilities, the average precision of every class (chance: its prevalence in the stratum) and their mean.
"""
import argparse
import csv
import os
import time
import warnings

import numpy as np
import torch
import yaml
from torch import nn

from .episode_data import (COMBINED_INPUTS, HISTORY_INPUTS, HISTORY_PATTERN, INPUTS, RECORD_SETS, TILE_CLASSES,
                           VIEW_RADIUS, body_targets, combined_input, first_seen_map, is_combined, history_input, load_records,
                           playable_bounds, resource_cells)
from . import analytic_probes as analytic
from .episode_probes import RECENCY_BINS, _floats, _subset, code_version, fit_mlp, probe_input, splits_of
from ..drink_sites import DrinkMemory
from ..grid_paths import passable, target_geometry

PATCH_TARGETS = ("layout_patch", "resource_patch", "food_age_patch")
RECALL_TARGETS = ("layout_patch", "resource_patch")
NEAREST_TARGETS = {"nearest_water": ("water", 1), "nearest_foliage": ("food", 4)}  # need variable, material
SINCE_TARGETS = {"since_food": 1, "since_water": 2}  # vitals column
EVENT_HORIZON = 8
EVENT_TARGETS = {f"eat_within_{EVENT_HORIZON}": 1, f"drink_within_{EVENT_HORIZON}": 2, f"die_within_{EVENT_HORIZON}": None}
PAST_TARGETS = {f"past_offset_{k}": k for k in (1, 2, 4, 8, 16, 32)}
SPAWN_TARGETS = ("spawn_offset", "spawn_position", "position_absolute")
DRINK_TARGETS = ("home_water", "last_drink_water")
FOLIAGE_STATE_TARGETS = ("nearest_available_foliage",)
APPEAR_TARGETS = {f"{name}_in_view_within_{k}": (material, k)
                  for name, material in (("water", 1), ("foliage", 4)) for k in (1, 2, 3, 8)}
TARGETS = (PATCH_TARGETS + tuple(NEAREST_TARGETS) + DRINK_TARGETS + FOLIAGE_STATE_TARGETS + tuple(PAST_TARGETS)
           + SPAWN_TARGETS
           + tuple(SINCE_TARGETS) + tuple(EVENT_TARGETS) + tuple(APPEAR_TARGETS) + ("next_view", "next_view_balanced"))
CONTROLS = ("none", "agent_position", "clock") + HISTORY_INPUTS + COMBINED_INPUTS
# Targets read with a classifier (MLP only); every other target is a regression and takes ridge as its primary probe.
CLASSIFICATION_TARGETS = PATCH_TARGETS + tuple(EVENT_TARGETS) + tuple(APPEAR_TARGETS) + ("next_view", "next_view_balanced")
WALK_BACK = 8  # nearest targets: was the agent closer to the target this many steps earlier
NEAREST_RECENCY = (("target_seen_1-8", 1, 8), ("target_seen_9-32", 9, 32), ("target_seen_33+", 33, 10 ** 9))
RECENCY_CAP = 64  # cells last seen longer ago than this count as RECENCY_CAP + 1 (in the 33+ bin)
WATER, SCRUB, FOLIAGE = 1, 3, 4
FOOD_AGE_BINS = ((0, 4), (5, 16), (17, 64), (65, None))
LEVEL_BINS = (("level_low", 0, 33), ("level_mid", 34, 66), ("level_high", 67, 10 ** 6))
VIEW_CLASSES = {1: 0, 2: 1, 4: 2, 3: 3}  # material -> class of the next view: water, grass, foliage, scrub
MOVE_HEAD, N_MOVES = 2, 5
STRATA = ([("in_view", 0, 0)] + [(f"recency_{lo}" if lo == hi else f"recency_{lo}-{hi if hi else ''}", lo, hi)
                                 for lo, hi in RECENCY_BINS] + [("never_seen", -1, -1)])
RESULT_FIELDS = ["run", "ckp", "record_set", "fixed_age", "target", "patch_radius", "input", "model", "split_seed",
                 "refit", "metric", "stratum", "value", "chance", "n", "n_train", "n_val", "n_test", "selected",
                 "seconds", "code_version", "timestamp"]


# ---------------------------------------------------------------------------------------------------------- inputs
def memory_input(records, name, map_size, map_center, query_dim):
    if HISTORY_PATTERN.fullmatch(name):
        return history_input(records, name)
    if is_combined(name):
        return combined_input(records, name)
    if name == "clock":
        age = records.meta["age"].astype(np.float32)
        return np.stack([age, np.log1p(age)], axis=1)
    return probe_input(records, name, map_size, map_center, query_dim)


def _need_v3(records, target):
    if records.vitals is None:
        raise ValueError(f"{target} needs a protocol-v3 collection (vitals and actions per step)")


# --------------------------------------------------------------------------------------------------- map targets
def patch_offsets(radius):
    """(cells, 2) row and column offsets of the egocentric window, row-major."""
    d = np.arange(-radius, radius + 1)
    return np.stack(np.meshgrid(d, d, indexing="ij"), -1).reshape(-1, 2)


def _lives(records):
    """Yield (episode, agent, record indices) per life; load_records keeps the records of a life contiguous."""
    key = np.stack([records.meta["episode"], records.meta["agent"]], 1)
    starts = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(1)])
    ends = np.r_[starts[1:], len(key)]
    seen = set()
    for s, e in zip(starts, ends):
        life = (int(key[s, 0]), int(key[s, 1]))
        if life in seen:
            raise ValueError(f"records of life {life} are not contiguous")
        seen.add(life)
        yield life[0], life[1], np.arange(s, e)


def _cell_recency(traj, age, cells, first):
    """Steps since each cell was last in view up to `age` (0 in view, RECENCY_CAP + 1 longer ago, -1 never)."""
    recent = traj[max(0, age - RECENCY_CAP):age + 1]
    near = ((np.abs(recent[:, None, 0] - cells[None, :, 0]) <= VIEW_RADIUS)
            & (np.abs(recent[:, None, 1] - cells[None, :, 1]) <= VIEW_RADIUS))
    rec = np.where(near.any(0), np.argmax(near[::-1], axis=0), -1)
    shape = first.shape
    inside = (cells[:, 0] >= 0) & (cells[:, 0] < shape[0]) & (cells[:, 1] >= 0) & (cells[:, 1] < shape[1])
    seen_ever = np.zeros(len(cells), dtype=bool)
    seen_ever[inside] = first[cells[inside, 0], cells[inside, 1]] <= age
    rec[(rec < 0) & seen_ever] = RECENCY_CAP + 1
    return rec


def patch_recency(records, offsets):
    """(n, cells) steps since each window cell was last in the agent's 3x3 view (see _cell_recency)."""
    out = np.full((len(records), len(offsets)), -1, dtype=np.int32)
    for e, aid, idx in _lives(records):
        traj = records.trajectories[(e, aid)].astype(np.int64)
        first = first_seen_map(traj, records.tiles[e].shape)
        for i in idx:
            cells = offsets + np.array([records.meta["row"][i], records.meta["col"][i]])
            out[i] = _cell_recency(traj, int(records.meta["age"][i]), cells, first)
    return out


def _window_cells(records, offsets, map_size, map_center):
    """Absolute cells of every record's window, and whether they lie in the playable area."""
    low, high = playable_bounds(map_size, map_center)
    rows = records.meta["row"][:, None].astype(np.int64) + offsets[None, :, 0]
    cols = records.meta["col"][:, None].astype(np.int64) + offsets[None, :, 1]
    valid = (rows >= low) & (rows <= high) & (cols >= low) & (cols <= high)
    return np.clip(rows, 0, map_size - 1), np.clip(cols, 0, map_size - 1), valid


def layout_labels(records, offsets, map_size, map_center):
    """(n, cells) class of the initial tile (TILE_CLASSES), -1 outside the playable area, on other materials and on
    cells that hold no resource on any train map."""
    low, _ = playable_bounds(map_size, map_center)
    eligible = resource_cells(records, map_size, map_center)
    lut = np.full(256, -1, dtype=np.int64)
    for material, cls in TILE_CLASSES.items():
        lut[material] = cls
    rows, cols, valid = _window_cells(records, offsets, map_size, map_center)
    labels = np.full(rows.shape, -1, dtype=np.int64)
    for e in np.unique(records.meta["episode"]):
        idx = np.flatnonzero(records.meta["episode"] == e)
        r, c, v = rows[idx], cols[idx], valid[idx]
        lab = lut[records.tiles[e][r, c]]
        ok = v & eligible[np.clip(r - low, 0, eligible.shape[0] - 1), np.clip(c - low, 0, eligible.shape[1] - 1)]
        labels[idx] = np.where(ok, lab, -1)
    return labels


def _last_event(events, rows, cols, ticks, map_size):
    """For cells (rows, cols) at ticks: whether an event happened at or before the tick, and its flag and tick."""
    horizon = int(max(events[:, 0].max() if len(events) else 0, np.max(ticks, initial=0))) + 1
    ev_key = (events[:, 1].astype(np.int64) * map_size + events[:, 2]) * (horizon + 1) + events[:, 0]
    order = np.argsort(ev_key, kind="stable")
    ev_key, flags, ev_ticks = ev_key[order], events[order, 3], events[order, 0]
    cell = rows.astype(np.int64) * map_size + cols
    q = cell * (horizon + 1) + ticks
    pos = np.searchsorted(ev_key, q, side="right") - 1
    hit = pos >= 0
    hit[hit] = (ev_key[pos[hit]] // (horizon + 1)) == cell[hit]
    flag = np.zeros(q.shape, dtype=np.int64)
    tick = np.full(q.shape, -1, dtype=np.int64)
    flag[hit], tick[hit] = flags[pos[hit]], ev_ticks[pos[hit]]
    return hit, flag, tick


def depletion_state(events, rows, cols, ticks, map_size):
    """Depleted flag (0/1) of cells (rows, cols) at ticks, from (tick, row, col, flag) events; 0 without events."""
    _, flag, _ = _last_event(events, rows, cols, ticks, map_size)
    return flag


def depletion_age(events, rows, cols, ticks, map_size):
    """Ticks since the cell was depleted, for cells depleted at `ticks`; -1 for available cells."""
    hit, flag, tick = _last_event(events, rows, cols, ticks, map_size)
    return np.where(hit & (flag == 1), ticks - tick, -1)


def _require_depletions(records, target):
    if any(d is None for d in records.depletions):
        raise ValueError(f"{target} needs protocol-v2+ collections (depletion events)")


def resource_labels(records, offsets, map_size, map_center, recency):
    """(n, cells) food state of foliage cells now (1 depleted, 0 available; -1 elsewhere), and the state the last time
    the cell was in view (-1 when never seen), for the recall reference."""
    _require_depletions(records, "resource_patch")
    rows, cols, valid = _window_cells(records, offsets, map_size, map_center)
    now = np.full(rows.shape, -1, dtype=np.int64)
    last = np.full(rows.shape, -1, dtype=np.int64)
    for e in np.unique(records.meta["episode"]):
        idx = np.flatnonzero(records.meta["episode"] == e)
        r, c = rows[idx], cols[idx]
        foliage = valid[idx] & (records.tiles[e][r, c] == FOLIAGE)
        ages = np.broadcast_to(records.meta["age"][idx][:, None], r.shape)
        events = records.depletions[e]
        state_now = depletion_state(events, r, c, ages, map_size)
        rec = recency[idx]
        seen = rec >= 0
        seen_tick = np.where(seen, ages - np.minimum(rec, RECENCY_CAP + 1), 0)
        state_seen = depletion_state(events, r, c, seen_tick, map_size)
        now[idx] = np.where(foliage, state_now, -1)
        last[idx] = np.where(foliage & seen, state_seen, -1)
    return now, last


def food_age_labels(records, offsets, map_size, map_center):
    """(n, cells) bin (FOOD_AGE_BINS) of the ticks since a depleted foliage cell was eaten; -1 elsewhere."""
    _require_depletions(records, "food_age_patch")
    rows, cols, valid = _window_cells(records, offsets, map_size, map_center)
    labels = np.full(rows.shape, -1, dtype=np.int64)
    for e in np.unique(records.meta["episode"]):
        idx = np.flatnonzero(records.meta["episode"] == e)
        r, c = rows[idx], cols[idx]
        foliage = valid[idx] & (records.tiles[e][r, c] == FOLIAGE)
        ages = np.broadcast_to(records.meta["age"][idx][:, None], r.shape)
        age = depletion_age(records.depletions[e], r, c, ages, map_size)
        lab = np.full(r.shape, -1, dtype=np.int64)
        for k, (lo, hi) in enumerate(FOOD_AGE_BINS):
            lab[(age >= lo) & ((age <= hi) if hi is not None else True)] = k
        labels[idx] = np.where(foliage, lab, -1)
    return labels


def nearest_targets(records, material):
    """(n, 2) offset from the agent to the nearest cell of `material` seen earlier in the life (Manhattan, the number of
    moves on an open map, as in the rollouts' nearest_remembered; ties by row-major order - until 2026-10-04 this was
    Euclidean, which picked a different cell from the one the interventions act on in a minority of states); the mask of records that have such a cell and none of that material in the current view; the
    steps since that cell was last in view (-1 without a target); and whether the agent was closer to it (Manhattan)
    WALK_BACK steps earlier (1 yes, 0 no, -1 younger than WALK_BACK or no target)."""
    out = np.zeros((len(records), 2), dtype=np.float32)
    ok = np.zeros(len(records), dtype=bool)
    recency = np.full(len(records), -1, dtype=np.int64)
    walked_away = np.full(len(records), -1, dtype=np.int64)
    cells_of = {}
    for e, aid, idx in _lives(records):
        if e not in cells_of:
            cells_of[e] = np.argwhere(records.tiles[e] == material)
        cells = cells_of[e]
        if len(cells) == 0:
            continue
        traj = records.trajectories[(e, aid)].astype(np.int64)
        first = first_seen_map(traj, records.tiles[e].shape)
        first_cells = first[cells[:, 0], cells[:, 1]]
        for i in idx:
            age = int(records.meta["age"][i])
            seen = first_cells <= age
            if not seen.any():
                continue
            pos = np.array([records.meta["row"][i], records.meta["col"][i]], dtype=np.int64)
            d = cells[seen] - pos
            if (np.abs(d) <= VIEW_RADIUS).all(1).any():
                continue
            j = int(np.argmin(np.abs(d).sum(1)))
            out[i], ok[i] = d[j], True
            cell = cells[seen][j]
            in_view = (np.abs(traj[:age + 1] - cell) <= VIEW_RADIUS).all(1)
            recency[i] = age - int(np.flatnonzero(in_view)[-1])
            if age >= WALK_BACK:
                walked_away[i] = int(np.abs(traj[age - WALK_BACK] - cell).sum() < np.abs(pos - cell).sum())
    return out, ok, recency, walked_away


def spawn_targets(records, target, map_size, map_center):
    """(n, 2) target and mask for the spawn-related targets: "spawn_offset" the vector from the current position to the
    spawn cell (homing vector), "spawn_position" the spawn cell and "position_absolute" the current cell, both in
    playable coordinates (origin at the first playable row/column)."""
    low, _ = playable_bounds(map_size, map_center)
    out = np.zeros((len(records), 2), dtype=np.float32)
    for e, aid, idx in _lives(records):
        spawn = records.trajectories[(e, aid)][0].astype(np.int64)
        here = np.stack([records.meta["row"][idx], records.meta["col"][idx]], 1).astype(np.int64)
        if target == "spawn_offset":
            out[idx] = spawn - here
        elif target == "spawn_position":
            out[idx] = np.broadcast_to(spawn - low, here.shape)
        else:
            out[idx] = here - low
    return out, np.ones(len(records), dtype=bool)


def past_offsets(records, steps):
    """(n, 2) displacement from the position at the record's age to the position `steps` earlier, and the mask of
    records at least `steps` into the life."""
    out = np.zeros((len(records), 2), dtype=np.float32)
    ok = np.zeros(len(records), dtype=bool)
    for e, aid, idx in _lives(records):
        traj = records.trajectories[(e, aid)].astype(np.int64)
        ages = records.meta["age"][idx].astype(np.int64)
        keep = ages >= steps
        out[idx[keep]] = traj[ages[keep] - steps] - traj[ages[keep]]
        ok[idx[keep]] = True
    return out, ok


def nearest_geometry(records, material, index):
    """For the records in `index`: how many cells of `material` the agent has seen, how many moves further the
    second-nearest is than the nearest (-1 with only one), and the detour - moves to use the nearest beyond its
    Manhattan lower bound, around what it cannot enter (-1 if unreachable). -1 everywhere for records without a
    target. Water is used from a neighbour, foliage standing on it (grid_paths)."""
    n_seen, gap, detour = (np.full(len(index), -1, dtype=np.int64) for _ in range(3))
    wanted = {int(i): k for k, i in enumerate(index)}
    cells_of, free_of = {}, {}
    for e, aid, idx in _lives(records):
        idx = [i for i in idx if int(i) in wanted]
        if not idx:
            continue
        if e not in cells_of:
            cells_of[e], free_of[e] = np.argwhere(records.tiles[e] == material), passable(records.tiles[e])
        cells = cells_of[e]
        if len(cells) == 0:
            continue
        traj = records.trajectories[(e, aid)].astype(np.int64)
        first = first_seen_map(traj, records.tiles[e].shape)[cells[:, 0], cells[:, 1]]
        for i in idx:
            seen = cells[first <= int(records.meta["age"][i])]
            pos = np.array([records.meta["row"][i], records.meta["col"][i]], dtype=np.int64)
            if len(seen) == 0 or (np.abs(seen - pos) <= VIEW_RADIUS).all(1).any():
                continue
            _, count, g, extra = target_geometry(seen, pos, free_of[e], adjacent=material == WATER)
            k = wanted[int(i)]
            n_seen[k], gap[k], detour[k] = count, g, extra
    return n_seen, gap, detour


def available_foliage_targets(records):
    """(offsets, mask, nearest_depleted): the (n, 2) offset to the nearest foliage cell seen earlier in the life that
    holds food at the record's tick (Manhattan, ties row-major, as nearest_targets), for records with no foliage in
    view and at least one such cell; nearest_depleted marks records whose nearest remembered foliage cell (any state)
    is depleted now, where this target and nearest_foliage differ."""
    _require_depletions(records, "nearest_available_foliage")
    n = len(records.meta["age"])
    out = np.zeros((n, 2), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    nearest_depleted = np.zeros(n, dtype=bool)
    cells_of = {}
    for e, aid, idx in _lives(records):
        if e not in cells_of:
            cells_of[e] = np.argwhere(records.tiles[e] == FOLIAGE)
        cells = cells_of[e]
        if len(cells) == 0:
            continue
        traj = records.trajectories[(e, aid)].astype(np.int64)
        first = first_seen_map(traj, records.tiles[e].shape)[cells[:, 0], cells[:, 1]]
        for i in idx:
            age = int(records.meta["age"][i])
            seen = first <= age
            if not seen.any():
                continue
            pos = np.array([records.meta["row"][i], records.meta["col"][i]], dtype=np.int64)
            d = cells[seen] - pos
            if (np.abs(d) <= VIEW_RADIUS).all(1).any():
                continue
            state = depletion_state(records.depletions[e], cells[seen][:, 0], cells[seen][:, 1],
                                    np.full(int(seen.sum()), age), records.tiles[e].shape[0])
            dist = np.abs(d).sum(1)
            nearest_depleted[i] = state[int(np.argmin(dist))] == 1
            if (state == 0).any():
                j = np.flatnonzero(state == 0)[int(np.argmin(dist[state == 0]))]
                out[i], ok[i] = d[j], True
    return out, ok, nearest_depleted


def drink_site_targets(records):
    """{"home_water": (offsets, mask), "last_drink_water": (offsets, mask), "home_bouts": bouts}: the (n, 2) offset from
    the agent to the water cell it has drunk from in the most bouts so far and to the site of its latest drink (rules in
    rlmt_repro.drink_sites), for records with a drink at or before their age and no water in view (as nearest_water);
    home_bouts is the number of bouts at the home cell (0 without a drink)."""
    _need_v3(records, "home_water / last_drink_water")
    n = len(records.meta["age"])
    out = {name: (np.zeros((n, 2), dtype=np.float32), np.zeros(n, dtype=bool)) for name in DRINK_TARGETS}
    home_bouts = np.zeros(n, dtype=np.int64)
    water_of = {}
    for e, aid, idx in _lives(records):
        if e not in water_of:
            cells = np.argwhere(records.tiles[e] == WATER)
            water_of[e] = (cells, {(int(r), int(c)) for r, c in cells})
        cells, water = water_of[e]
        traj = records.trajectories[(e, aid)].astype(np.int64)
        rises = np.flatnonzero(np.diff(records.vitals[(e, aid)][:, 2].astype(np.int64)) > 0) + 1
        memory, k = DrinkMemory(), 0
        for i in idx[np.argsort(records.meta["age"][idx], kind="stable")]:
            age = int(records.meta["age"][i])
            while k < len(rises) and rises[k] <= age:
                memory.drink(int(rises[k]), traj[rises[k] - 1], water)
                k += 1
            home = memory.home()
            if home is None:
                continue
            home_bouts[i] = home[1]
            pos = np.array([records.meta["row"][i], records.meta["col"][i]], dtype=np.int64)
            if len(cells) and (np.abs(cells - pos) <= VIEW_RADIUS).all(1).any():
                continue
            for name, cell in (("home_water", home[0]), ("last_drink_water", memory.last_site(pos))):
                out[name][0][i] = np.asarray(cell) - pos
                out[name][1][i] = True
    return {**out, "home_bouts": home_bouts}


# -------------------------------------------------------------------------------------------- own-history targets
def since_intake(records, column):
    """Steps since the vitals column (1 food, 2 water) last rose at or before the record's age (since spawn when it
    never rose), and whether it rose at all."""
    _need_v3(records, "since_food / since_water")
    steps = np.zeros(len(records), dtype=np.float32)
    ever = np.zeros(len(records), dtype=bool)
    for e, aid, idx in _lives(records):
        values = records.vitals[(e, aid)][:, column].astype(np.int64)
        rises = np.flatnonzero(np.diff(values) > 0) + 1  # ages at which the value is higher than one step before
        ages = records.meta["age"][idx]
        k = np.searchsorted(rises, ages, side="right") - 1
        ever[idx] = k >= 0
        steps[idx] = np.where(k >= 0, ages - rises[np.maximum(k, 0)] if len(rises) else ages, ages)
    return steps, ever


def event_within(records, column, horizon):
    """(n,) 1 when the event happens within the next `horizon` steps, 0 when it does not, -1 when the life is cut by the
    episode horizon before that without the event. column 1 = eating (food rises), 2 = drinking, None = death."""
    _need_v3(records, "event targets")
    y = np.full(len(records), -1, dtype=np.int64)
    for e, aid, idx in _lives(records):
        life_steps = len(records.trajectories[(e, aid)]) - 1
        censored = bool(records.meta["censored"][idx[0]])
        ages = records.meta["age"][idx].astype(np.int64)
        remaining = life_steps - ages  # steps the agent is still alive after the record
        if column is None:  # death at step life_steps + 1
            happens = (remaining <= horizon - 1) & (not censored)
        else:
            values = records.vitals[(e, aid)][:, column].astype(np.int64)
            rises = np.flatnonzero(np.diff(values) > 0) + 1
            j = np.searchsorted(rises, ages, side="right")
            nxt = np.where(j < len(rises), rises[np.minimum(j, len(rises) - 1)] if len(rises) else 0, np.iinfo(np.int64).max)
            happens = nxt <= ages + horizon
        known = happens | (remaining >= horizon) | (not censored)
        y[idx] = np.where(known, happens.astype(np.int64), -1)
    return y


def appears_in_view(records, material, horizon):
    """(n,) 1 when a cell of `material` (holding food, for foliage) comes into the 3x3 view within the next `horizon`
    steps, 0 when it does not, -1 for records that already see one or whose life is cut by the episode horizon before
    the event could happen."""
    _need_v3(records, "appearance targets")
    if material == FOLIAGE:
        _require_depletions(records, "foliage appearance")
    y = np.full(len(records), -1, dtype=np.int64)
    cells_of = {}
    for e, aid, idx in _lives(records):
        if e not in cells_of:
            cells_of[e] = np.argwhere(records.tiles[e] == material)
        cells = cells_of[e]
        if len(cells) == 0:
            continue
        traj = records.trajectories[(e, aid)].astype(np.int64)
        in_view = (np.abs(traj[:, None, :] - cells[None, :, :]) <= VIEW_RADIUS).all(2)  # (ages, cells)
        if material == FOLIAGE:
            ages = np.arange(len(traj))
            t_idx, c_idx = np.nonzero(in_view)
            available = np.zeros(in_view.shape, dtype=bool)
            available[t_idx, c_idx] = depletion_state(records.depletions[e], cells[c_idx, 0], cells[c_idx, 1],
                                                      ages[t_idx], records.tiles[e].shape[0]) == 0
            in_view = in_view & available
        visible = in_view.any(1)
        censored = bool(records.meta["censored"][idx[0]])
        last_age = len(traj) - 1
        for i in idx:
            age = int(records.meta["age"][i])
            if visible[age]:
                continue
            window = visible[age + 1:age + horizon + 1]
            if window.any():
                y[i] = 1
            elif age + horizon <= last_age or not censored:
                y[i] = 0
    return y


def balance_labels(labels, split_labels, seed):
    """Subsample the majority class within each split so that the classes are balanced (excess records get -1)."""
    out = labels.copy()
    rng = np.random.default_rng(seed)
    for split in np.unique(split_labels):
        idx = np.flatnonzero((split_labels == split) & (labels >= 0))
        counts = np.bincount(labels[idx], minlength=2)
        keep = counts.min()
        for cls in (0, 1):
            members = idx[labels[idx] == cls]
            drop = rng.permutation(members)[keep:]
            out[drop] = -1
    return out


def balanced_view_labels(labels, seed):
    """Keep at most one cell per class per record (the rest -1), so the next-view fit is not dominated by grass."""
    out = np.full_like(labels, -1)
    rng = np.random.default_rng(seed)
    for i in range(len(labels)):
        for cls in np.unique(labels[i]):
            if cls < 0:
                continue
            members = np.flatnonzero(labels[i] == cls)
            out[i, rng.choice(members)] = cls
    return out


# ------------------------------------------------------------------------------------------------ prediction target
def next_view_labels(records, map_size):
    """(n, 9) class (VIEW_CLASSES) of the next 3x3 view (at age + 1, with depleted foliage as scrub), -1 for other
    materials and for records without a next step; the move chosen at the age; and the cell strata: whether each
    next-view cell is in the current view, and its recency (steps since last in view, -1 never)."""
    _need_v3(records, "next_view")
    _require_depletions(records, "next_view")
    offsets = patch_offsets(VIEW_RADIUS)
    lut = np.full(256, -1, dtype=np.int64)
    for material, cls in VIEW_CLASSES.items():
        lut[material] = cls
    labels = np.full((len(records), len(offsets)), -1, dtype=np.int64)
    recency = np.full((len(records), len(offsets)), -1, dtype=np.int32)
    moves = np.zeros(len(records), dtype=np.int64)
    for e, aid, idx in _lives(records):
        traj = records.trajectories[(e, aid)].astype(np.int64)
        actions = records.actions[(e, aid)]
        first = first_seen_map(traj, records.tiles[e].shape)
        for i in idx:
            age = int(records.meta["age"][i])
            if age >= len(traj) - 1:
                continue
            cells = offsets + traj[age + 1]
            material = records.tiles[e][cells[:, 0], cells[:, 1]].astype(np.int64)
            state = depletion_state(records.depletions[e], cells[:, 0], cells[:, 1], np.full(len(cells), age + 1), map_size)
            material = np.where((material == FOLIAGE) & (state == 1), SCRUB, material)
            labels[i] = lut[material]
            recency[i] = _cell_recency(traj, age, cells, first)
            moves[i] = int(actions[age, MOVE_HEAD])
    return labels, moves, recency


# ------------------------------------------------------------------------------------------------------------ fits
def _tensor(device, dtype=torch.float32):
    return lambda a: torch.as_tensor(a, dtype=dtype, device=device)


def _balanced(pred, true, mask):
    m = mask & (true >= 0)
    if not m.any():
        return None
    classes = np.unique(true[m])
    return float(np.mean([(pred[m & (true == k)] == k).mean() for k in classes])), int(m.sum())


def average_precision(scores, positive):
    """Mean precision at the rank of every positive when sorting by descending score; None without positives."""
    if not positive.any():
        return None
    ranks = np.flatnonzero(positive[np.argsort(-scores, kind="stable")]) + 1
    return float((np.arange(1, len(ranks) + 1) / ranks).mean())


def recency_metrics(pred, true, recency, n_classes, extra_strata=(), prob=None):
    """Balanced accuracy and cell counts over all valid cells, per recency stratum and per extra (name, mask); with
    class probabilities prob (like pred, plus a class axis) also macro-F1, the average precision of every class
    present in the stratum (chance: its prevalence) and their mean (chance: the mean prevalence)."""
    metrics = []
    strata = [("all", np.ones_like(true, dtype=bool))]
    for name, lo, hi in STRATA:
        strata.append((name, (recency >= lo) & ((recency <= hi) if hi is not None else True)))
    for name, mask in strata + list(extra_strata):
        got = _balanced(pred, true, mask)
        if got is None:
            continue
        metrics.append(("balanced_accuracy", name, got[0], 1 / n_classes, got[1]))
        if prob is None:
            continue
        m = mask & (true >= 0)
        p, t, scores = pred[m], true[m], prob[m].astype(np.float64)
        f1s, aps, prevalences = [], [], []
        for k in np.unique(t):
            tp = int(np.sum((p == k) & (t == k)))
            precision, recall = tp / max(int(np.sum(p == k)), 1), tp / int(np.sum(t == k))
            f1s.append(0.0 if tp == 0 else 2 * precision * recall / (precision + recall))
            aps.append(average_precision(scores[:, k], t == k))
            prevalences.append(float(np.mean(t == k)))
            metrics.append((f"average_precision_class{k}", name, aps[-1], prevalences[-1], int(np.sum(t == k))))
        metrics.append(("macro_f1", name, float(np.mean(f1s)), None, got[1]))
        metrics.append(("macro_average_precision", name, float(np.mean(aps)), float(np.mean(prevalences)), got[1]))
    return metrics


def run_classifier(x, labels, splits, n_classes, device, seed, mlp_args, allow_missing_classes=False):
    """One MLP with a head per label column, class-weighted cross-entropy; labels -1 are ignored. With
    allow_missing_classes a class absent from the train labels gets weight 0 (e.g. scrub on maps without eating).
    Returns test predictions (n, columns), the selection string and class probabilities (n, columns, classes)."""
    tr, va, te = splits["train"], splits["validation"], splits["test"]
    train_labels = labels[tr][labels[tr] >= 0]
    counts = np.bincount(train_labels, minlength=n_classes).astype(np.float64)
    present = counts > 0
    if present.sum() < 2 or (not present.all() and not allow_missing_classes):
        raise ValueError(f"classes missing from the train labels (counts {counts.tolist()})")
    weight = torch.as_tensor(np.where(present, counts.sum() / (present.sum() * np.maximum(counts, 1)), 0.0),
                             dtype=torch.float32, device=device)
    n_cells = labels.shape[1]
    loss = lambda out, yy: nn.functional.cross_entropy(out.view(-1, n_classes), yy.reshape(-1), weight=weight,
                                                       ignore_index=-1)
    score = lambda out, yy: -float(loss(out, yy))
    f, l = _tensor(device), _tensor(device, torch.long)
    out, sel = fit_mlp(f(x[tr]), l(labels[tr]), f(x[va]), l(labels[va]), f(x[te]), loss, score, n_cells * n_classes,
                       seed, **mlp_args)
    logits = out.view(-1, n_cells, n_classes).float()
    return logits.argmax(2).cpu().numpy(), sel, torch.softmax(logits, 2).cpu().numpy()


REGRESSION_MODELS = ("ridge", "mlp")   # ridge is the primary probe (agreed 2026-10-04); mlp the robustness check


def run_regression(x, y, ok, splits, device, seed, mlp_args, euclidean, model):
    """Regression of y (n, d) on the records with ok: closed-form ridge with lambda chosen on validation distance, or
    a Huber MLP with one common scale for all columns when euclidean. Returns test predictions, targets, the split
    indices used and the selection string."""
    s = {k: v[ok[v]] for k, v in splits.items()}
    if any(len(v) == 0 for v in s.values()):
        raise ValueError("no records with a defined target in some split")
    if model not in REGRESSION_MODELS:
        raise ValueError(f"unknown regression model {model!r}; known: {REGRESSION_MODELS}")
    if model == "ridge":
        yy = y.astype(np.float64)
        if x.shape[1] == 0:   # the empty input: ridge on nothing is the train mean
            return np.repeat(yy[s["train"]].mean(0, keepdims=True), len(s["test"]), 0), y[s["test"]], s, "constant"
        dist = (lambda p, t: -float(np.linalg.norm(p - t, axis=1).mean())) if euclidean else \
            (lambda p, t: -float(np.abs(p - t).mean()))
        pred, best = analytic.fit_dense(analytic.FeatureSpace(x, s, device), yy, s, dist)
        return pred, y[s["test"]], s, f"lambda={best[1]}"
    mean = y[s["train"]].mean(0)
    if euclidean:
        scale = float(np.sqrt(((y[s["train"]] - mean) ** 2).sum(1).mean())) or 1.0
    else:
        scale = np.maximum(y[s["train"]].std(0), 1e-6)
    f = _tensor(device)
    z = lambda idx: f((y[idx] - mean) / scale)
    loss = lambda out, yy: nn.functional.smooth_l1_loss(out, yy, beta=1.0)
    score = lambda out, yy: -float((torch.linalg.vector_norm(out - yy, dim=1) if euclidean else (out - yy).abs()).mean())
    out, sel = fit_mlp(f(x[s["train"]]), z(s["train"]), f(x[s["validation"]]), z(s["validation"]), f(x[s["test"]]),
                       loss, score, y.shape[1], seed, **mlp_args)
    return out.cpu().numpy() * scale + mean, y[s["test"]], s, sel


def nearest_metrics(pred, true, mean, level, recency, walked_away, train_true, geometry=None):
    err = np.linalg.norm(pred - true, axis=1)
    const = np.linalg.norm(true - mean, axis=1)
    angle = np.abs(np.angle(np.exp(1j * (np.arctan2(pred[:, 0], pred[:, 1]) - np.arctan2(true[:, 0], true[:, 1])))))
    metrics = [("distance_error_tiles", "all", float(err.mean()), None, len(true)),
               ("median_distance_error_tiles", "all", float(np.median(err)), None, len(true)),
               ("direction_within_45deg", "all", float((angle <= np.pi / 4).mean()), direction_chance(true, train_true),
                len(true)),
               ("constant_predictor_distance_error", "all", float(const.mean()), None, len(true)),
               ("target_distance_tiles", "all", float(np.linalg.norm(true, axis=1).mean()), None, len(true))]
    strata = [(name, (level >= lo) & (level <= hi)) for name, lo, hi in LEVEL_BINS]
    strata += [(name, (recency >= lo) & (recency <= hi)) for name, lo, hi in NEAREST_RECENCY]
    strata += [("walked_away", walked_away == 1), ("not_walked_away", walked_away == 0),
               ("target_seen_9+_walked_away", (recency >= 9) & (walked_away == 1)),
               ("target_seen_9+_not_walked_away", (recency >= 9) & (walked_away == 0))]
    if geometry is not None:
        # Whether "the nearest" is a clear target (the only one remembered, or the next at least two moves further)
        # and whether it is straight to walk to (no detour around water or stone): where offset and goal can part.
        n_seen, gap, detour = geometry
        strata += [("nearest_clear", (n_seen == 1) | (gap >= 2)), ("nearest_ambiguous", (n_seen > 1) & (gap < 2)),
                   ("walk_direct", detour == 0), ("walk_detour", detour >= 2)]
    for name, m in strata:
        if m.any():
            metrics.append(("distance_error_tiles", name, float(err[m].mean()), None, int(m.sum())))
            metrics.append(("constant_predictor_distance_error", name, float(const[m].mean()), None, int(m.sum())))
    return metrics


def direction_chance(true, train_true, seed=0, sample=2000, block=512):
    """Share of directions drawn from the train targets that fall within 45 degrees of the test direction: the chance
    level of direction_within_45deg for the actual (non-uniform) direction distribution."""
    moved = true[np.linalg.norm(true, axis=1) > 0]
    ref = train_true[np.linalg.norm(train_true, axis=1) > 0]
    if len(moved) == 0 or len(ref) == 0:
        return None
    rng = np.random.default_rng(seed)
    ref_angle = np.arctan2(ref[:, 0], ref[:, 1])[rng.integers(len(ref), size=min(sample, len(ref)))]
    hits, total = 0, 0
    for start in range(0, len(moved), block):
        angle = np.arctan2(moved[start:start + block, 0], moved[start:start + block, 1])[:, None]
        diff = np.abs((ref_angle[None, :] - angle + np.pi) % (2 * np.pi) - np.pi)
        hits += int((diff <= np.pi / 4).sum())
        total += diff.size
    return hits / total


def offset_metrics(pred, true, mean, train_true):
    """Distance error of predicted displacements, the train-mean predictor's error, the mean target distance, and for
    non-zero displacements the share of predicted directions within 45 degrees (chance: the train directions)."""
    err = np.linalg.norm(pred - true, axis=1)
    const = np.linalg.norm(true - mean, axis=1)
    metrics = [("distance_error_tiles", "all", float(err.mean()), None, len(true)),
               ("median_distance_error_tiles", "all", float(np.median(err)), None, len(true)),
               ("constant_predictor_distance_error", "all", float(const.mean()), None, len(true)),
               ("target_distance_tiles", "all", float(np.linalg.norm(true, axis=1).mean()), None, len(true))]
    moved = np.linalg.norm(true, axis=1) > 0
    if moved.any():
        angle = np.abs(np.angle(np.exp(1j * (np.arctan2(pred[moved, 0], pred[moved, 1])
                                            - np.arctan2(true[moved, 0], true[moved, 1])))))
        metrics.append(("direction_within_45deg", "displaced", float((angle <= np.pi / 4).mean()),
                        direction_chance(true[moved], train_true), int(moved.sum())))
        metrics.append(("distance_error_tiles", "displaced", float(err[moved].mean()), None, int(moved.sum())))
    return metrics


def specificity_metrics(pred, true, other, other_ok, mean, recency):
    """Share of predictions nearer to the probe's own target than to the other remembered resource, on records where
    both exist and lie in opposite directions (angle > 90 degrees); chance: the same share for the train mean."""
    both = other_ok & (np.linalg.norm(true, axis=1) > 0) & (np.linalg.norm(other, axis=1) > 0)
    opposite = both & ((true * other).sum(1) < 0)
    metrics = []
    for name, m in (("opposite_directions", opposite), ("opposite_directions_target_seen_9+", opposite & (recency >= 9))):
        if m.any():
            closer = np.linalg.norm(pred[m] - true[m], axis=1) < np.linalg.norm(pred[m] - other[m], axis=1)
            chance = np.linalg.norm(mean - true[m], axis=1) < np.linalg.norm(mean - other[m], axis=1)
            metrics.append(("closer_to_target_than_other_resource", name, float(closer.mean()), float(chance.mean()),
                            int(m.sum())))
    return metrics


def since_metrics(pred_log, true_steps, ever):
    pred = np.expm1(pred_log[:, 0]).clip(min=0)
    metrics = []
    for name, mask in (("all", np.ones_like(ever)), ("ate_or_drank_before", ever), ("since_spawn", ~ever)):
        if mask.any():
            err = np.abs(pred[mask] - true_steps[mask])
            metrics.append(("mae_steps", name, float(err.mean()), None, int(mask.sum())))
            metrics.append(("median_ae_steps", name, float(np.median(err)), None, int(mask.sum())))
            metrics.append(("mae_log1p", name, float(np.abs(pred_log[mask, 0] - np.log1p(true_steps[mask])).mean()), None,
                            int(mask.sum())))
    return metrics


# ------------------------------------------------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Memory probes on episode records (map, remembered resources, own history, prediction).")
    p.add_argument("--episodes-dir", required=True)
    p.add_argument("--config-path", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--record-set", choices=RECORD_SETS, required=True)
    p.add_argument("--fixed-age", type=int, default=None)
    p.add_argument("--targets", required=True, help=f"comma-separated subset of {TARGETS}")
    p.add_argument("--inputs", required=True, help=f"comma-separated subset of {INPUTS + CONTROLS}")
    p.add_argument("--models", required=True,
                   help=f"comma-separated subset of {REGRESSION_MODELS}: ridge is the primary probe for the regression "
                        f"targets, mlp the robustness check; the classification targets take mlp only")
    p.add_argument("--patch-radius", type=int, required=True, help="egocentric window radius for the patch targets")
    p.add_argument("--split-seed", type=int, required=True)
    p.add_argument("--refits", type=int, required=True)
    p.add_argument("--query-dim", type=int, required=True, help="position encoding dimension (agent_position)")
    p.add_argument("--mlp-batch-size", type=int, required=True)
    p.add_argument("--mlp-max-steps", type=int, required=True)
    p.add_argument("--mlp-eval-every", type=int, required=True)
    p.add_argument("--mlp-patience", type=int, required=True)
    p.add_argument("--mlp-lrs", type=_floats, required=True)
    p.add_argument("--mlp-weight-decays", type=_floats, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    targets = _subset(args.targets, TARGETS, "targets")
    inputs = _subset(args.inputs, INPUTS + CONTROLS, "inputs")
    if args.patch_radius < VIEW_RADIUS or args.refits < 1:
        raise SystemExit("--patch-radius must cover the 3x3 view and --refits must be >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    torch.set_num_threads(args.threads)
    warnings.filterwarnings("ignore", message="Initializing zero-element tensors is a no-op")
    age_tag = args.fixed_age if args.fixed_age is not None else ""
    models = _subset(args.models, REGRESSION_MODELS, "models")
    classifiers = [t for t in targets if t in CLASSIFICATION_TARGETS]
    if classifiers and "mlp" not in models:
        raise SystemExit(f"{', '.join(classifiers)} are classification targets with an MLP probe only; add mlp")
    fits = [(t, inp, m, r) for t in targets for inp in inputs for m in models
            if not (m == "ridge" and t in CLASSIFICATION_TARGETS)
            for r in range(args.refits if m == "mlp" else 1)]   # ridge is deterministic: one fit
    fits += [(t, "", "recall", 0) for t in targets if t in RECALL_TARGETS]
    radius_tag = lambda t: f"_r{args.patch_radius}" if t in PATCH_TARGETS else ""
    pred_path = lambda f: os.path.join(args.out_dir, f"pred_{args.record_set}{age_tag}_{f[0]}{radius_tag(f[0])}_"
                                                     f"{f[1] or 'reference'}_{f[2]}_split{args.split_seed}_refit{f[3]}.npz")
    done = [f for f in fits if os.path.exists(pred_path(f))]
    if done:
        raise SystemExit(f"{len(done)} of {len(fits)} fits already have predictions in {args.out_dir}; use a new --out-dir")
    csv_path = os.path.join(args.out_dir, "results.csv")
    new_file = not os.path.exists(csv_path)
    if not new_file:
        with open(csv_path) as fh:
            if next(csv.reader(fh)) != RESULT_FIELDS:
                raise SystemExit(f"{csv_path} has a different header; use a new --out-dir")
    version = code_version()

    env = yaml.safe_load(open(args.config_path))["basic"]["env"]
    map_size, map_center = env["map_size"], env["map_center"]
    records = load_records(args.episodes_dir, args.record_set, args.split_seed, args.fixed_age)
    splits = splits_of(records.meta["split"])
    offsets = patch_offsets(args.patch_radius)
    mlp_args = {"batch_size": args.mlp_batch_size, "max_steps": args.mlp_max_steps, "eval_every": args.mlp_eval_every,
                "patience": args.mlp_patience, "lrs": args.mlp_lrs, "weight_decays": args.mlp_weight_decays}
    cache, geometry = {}, {}

    def target_data(target):
        if target in cache:
            return cache[target]
        if target in PATCH_TARGETS and "recency" not in cache:
            cache["recency"] = patch_recency(records, offsets)
        if target == "layout_patch":
            labels = layout_labels(records, offsets, map_size, map_center)
            cache[target] = (labels, np.where(cache["recency"] >= 0, labels, -2), len(TILE_CLASSES))
        elif target == "resource_patch":
            now, last = resource_labels(records, offsets, map_size, map_center, cache["recency"])
            cache[target] = (now, np.where(now >= 0, np.where(last >= 0, last, -2), -1), 2)
        elif target == "food_age_patch":
            cache[target] = (food_age_labels(records, offsets, map_size, map_center), None, len(FOOD_AGE_BINS))
        elif target in NEAREST_TARGETS:
            need, material = NEAREST_TARGETS[target]
            cache[target] = nearest_targets(records, material) + (body_targets(records, need),)
        elif target in PAST_TARGETS:
            cache[target] = past_offsets(records, PAST_TARGETS[target])
        elif target in SPAWN_TARGETS:
            cache[target] = spawn_targets(records, target, map_size, map_center)
        elif target in SINCE_TARGETS:
            cache[target] = since_intake(records, SINCE_TARGETS[target])
        elif target in EVENT_TARGETS:
            cache[target] = event_within(records, EVENT_TARGETS[target], EVENT_HORIZON)
        elif target in ("next_view", "next_view_balanced"):
            labels, moves, recency = next_view_labels(records, map_size)
            if target == "next_view_balanced":
                labels = balanced_view_labels(labels, args.split_seed)
            cache[target] = (labels, moves, recency)
        elif target in APPEAR_TARGETS:
            material, horizon = APPEAR_TARGETS[target]
            cache[target] = balance_labels(appears_in_view(records, material, horizon), records.meta["split"],
                                           args.split_seed)
        elif target in FOLIAGE_STATE_TARGETS:
            cache[target] = available_foliage_targets(records)[:2]
        elif target in DRINK_TARGETS:
            if "drink_sites" not in cache:
                cache["drink_sites"] = drink_site_targets(records)
            cache[target] = cache["drink_sites"][target]
        return cache[target]

    os.makedirs(args.out_dir, exist_ok=True)
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        for f in fits:
            target, inp, model, refit = f
            start = time.time()
            sizes = {k: len(v) for k, v in splits.items()}
            te = splits["test"]
            x = None if model == "recall" else memory_input(records, inp, map_size, map_center, args.query_dim)
            if target in PATCH_TARGETS:
                labels, recall, n_classes = target_data(target)
                recency = cache["recency"]
                prob = None
                if model == "recall":  # seen cells from memory, unseen cells with the most frequent train class
                    train = labels[splits["train"]]
                    majority = int(np.bincount(train[train >= 0], minlength=n_classes).argmax())
                    pred, sel = np.where(recall[te] == -2, majority, recall[te]), "last state in view"
                else:
                    pred, sel, prob = run_classifier(x, labels, splits, n_classes, args.device, refit, mlp_args,
                                                     allow_missing_classes=target == "food_age_patch")  # short lives
                metrics = recency_metrics(pred, labels[te], recency[te], n_classes, prob=None if model == "recall" else prob)
                extra = {"pred": pred.astype(np.int8), "true": labels[te].astype(np.int8), "recency": recency[te], "record": te}
                if model != "recall":
                    extra["prob"] = prob.astype(np.float16)
            elif target in NEAREST_TARGETS:
                offsets_target, ok, target_recency, walked_away, level = target_data(target)
                pred, true, s, sel = run_regression(x, offsets_target, ok, splits, args.device, refit, mlp_args, True, model)
                ts = s["test"]
                if target not in geometry:
                    geometry[target] = (ts, nearest_geometry(records, NEAREST_TARGETS[target][1], ts))
                if not np.array_equal(geometry[target][0], ts):
                    raise RuntimeError(f"{target}: the test split changed between fits of one run")
                n_seen, gap, detour = geometry[target][1]
                metrics = nearest_metrics(pred, true, offsets_target[s["train"]].mean(0), level[ts], target_recency[ts],
                                          walked_away[ts], offsets_target[s["train"]], (n_seen, gap, detour))
                other_offsets, other_ok = target_data("nearest_foliage" if target == "nearest_water" else "nearest_water")[:2]
                metrics += specificity_metrics(pred, true, other_offsets[ts], other_ok[ts], offsets_target[s["train"]].mean(0),
                                               target_recency[ts])
                extra = {"pred": pred, "true": true, "record": ts, "recency": target_recency[ts], "walked_away": walked_away[ts],
                         "n_seen": n_seen, "second_gap": gap, "detour": detour}
                sizes = {k: len(v) for k, v in s.items()}
            elif (target in PAST_TARGETS or target in SPAWN_TARGETS or target in DRINK_TARGETS
                  or target in FOLIAGE_STATE_TARGETS):
                offsets_past, ok = target_data(target)
                pred, true, s, sel = run_regression(x, offsets_past, ok, splits, args.device, refit, mlp_args, True, model)
                metrics = offset_metrics(pred, true, offsets_past[s["train"]].mean(0), offsets_past[s["train"]])
                extra, sizes = {"pred": pred, "true": true, "record": s["test"]}, {k: len(v) for k, v in s.items()}
            elif target in SINCE_TARGETS:
                steps, ever = target_data(target)
                ok = np.ones(len(records), dtype=bool)
                pred, true, s, sel = run_regression(x, np.log1p(steps)[:, None], ok, splits, args.device, refit, mlp_args,
                                                    False, model)
                metrics = since_metrics(pred, steps[s["test"]], ever[s["test"]])
                const = np.median(steps[s["train"]])  # the constant with the smallest absolute error
                metrics.append(("constant_predictor_mae_steps", "all", float(np.abs(const - steps[s["test"]]).mean()), None,
                                len(s["test"])))
                extra = {"pred": pred[:, 0], "true": steps[s["test"]], "ever": ever[s["test"]], "record": s["test"]}
            elif target in EVENT_TARGETS or target in APPEAR_TARGETS:
                y = target_data(target)
                pred, sel, prob = run_classifier(x, y[:, None], splits, 2, args.device, refit, mlp_args)
                known = y[te] >= 0
                metrics = recency_metrics(pred[:, 0], y[te], np.full(len(te), -9), 2, prob=prob[:, 0])
                metrics.append(("positive_rate", "all", float((y[te][known] == 1).mean()), None, int(known.sum())))
                extra = {"pred": pred[:, 0].astype(np.int8), "true": y[te].astype(np.int8), "record": te}
            else:  # next_view and next_view_balanced
                labels, moves, recency = target_data(target)
                xa = np.concatenate([x, np.eye(N_MOVES, dtype=np.float32)[moves]], axis=1)
                pred, sel, prob = run_classifier(xa, labels, splits, len(VIEW_CLASSES), args.device, refit, mlp_args,
                                                 allow_missing_classes=True)
                rec = recency[te]
                metrics = recency_metrics(pred, labels[te], rec, len(VIEW_CLASSES),
                                          extra_strata=[("stays_in_view", rec == 0), ("enters_seen_before", rec > 0),
                                                        ("enters_never_seen", rec < 0)], prob=prob)
                extra = {"pred": pred.astype(np.int8), "true": labels[te].astype(np.int8), "recency": rec, "record": te,
                         "prob": prob.astype(np.float16)}
            seconds = time.time() - start
            base = {"run": args.run_id, "ckp": args.ckp, "record_set": args.record_set, "fixed_age": age_tag,
                    "target": target, "patch_radius": args.patch_radius if target in PATCH_TARGETS else "",
                    "input": inp, "model": model, "split_seed": args.split_seed, "refit": refit,
                    "n_train": sizes["train"], "n_val": sizes["validation"], "n_test": sizes["test"], "selected": sel,
                    "seconds": round(seconds, 2), "code_version": version,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
            for metric, stratum, value, chance, n in metrics:
                writer.writerow({**base, "metric": metric, "stratum": stratum, "value": value,
                                 "chance": "" if chance is None else chance, "n": n})
            fh.flush()
            np.savez_compressed(pred_path(f), **extra)
            summary = {f"{m}:{st}": round(v, 3) for m, st, v, _, _ in metrics
                       if st in ("all", "in_view", "recency_1", "never_seen", "enters_seen_before", "level_low")}
            print(f"{target} {inp or 'reference'} {model} refit {refit}: {summary} ({seconds:.1f} s, {sel})", flush=True)


if __name__ == "__main__":
    main()
