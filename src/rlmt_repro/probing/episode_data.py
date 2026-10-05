"""Records, targets and tile-type queries from episode files (collection/collect_episodes.py).

A record is one agent state: a reservoir sample of a life ("sampled"), the last state of a life ("final") or the state
at a fixed age ("fixed"). Every record carries its episode, map, agent, age, position, life length and map-grouped
split, plus the inputs a probe can read: cell state c, hidden state h, observation, tile observation and the two
encoder outputs.
"""
import glob
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import torch

from ..collection.collect_episodes import assign_split

INPUTS = ("c", "h", "obs", "tile_obs", "enc_obs", "enc_tiles")
RECORD_SETS = ("sampled", "final", "fixed")
META_FILES = ("collection_meta_episodes_v3.json", "collection_meta_episodes_v2.json", "collection_meta_episodes_v1.json")
# Observation layout for n = player_n_obs entity rows: a leading block of 11 + n values (the agent's id at column
# 9 + n, its time alive at 10 + n), n entity rows of 15 values from column 11 + n (id first; health, food, water at
# offsets 6, 7, 8), then the 3x3 tile view - 20 + 16 n values in all: 180 for n = 10, 340 for n = 20 (Original
# Hard). The agent's own row is not always the first: another agent in view can come first, so body labels are read
# from the row whose id is the agent's.
ENTITY_STRIDE = 15
BODY_OFFSETS = {"hp": 6, "food": 7, "water": 8}


def obs_layout(dim):
    """(own-id column, first entity row, number of entity rows) of a `dim`-value observation; raises unless
    dim = 20 + 16 * n for a positive n."""
    n, rest = divmod(int(dim) - 20, 16)
    if rest or n < 1:
        raise ValueError(f"observation dimension {dim} does not fit 20 + 16 * player_n_obs")
    return 9 + n, 11 + n, n
TILE_CLASSES = {1: 0, 2: 1, 4: 2}  # material index -> class: water, grass, foliage
GRASS = 2
VIEW_RADIUS = 1  # the tile observation is the 3x3 window around the agent


@dataclass
class Records:
    meta: dict          # column -> (n,) array: episode, map_id, agent, age, row, col, life_steps, censored, split
    inputs: dict        # input name -> (n, dim) float32 array
    tiles: list         # per episode: (map_size, map_size) int16 material map
    trajectories: dict  # (episode, agent) -> (life_steps + 1, 2) int16 positions, index = age
    protocol: dict      # collection metadata
    depletions: list    # per episode: (events, 4) int32 tick, row, col, depleted flag (protocol v2+), or None (v1)
    vitals: dict = None   # (episode, agent) -> (life_steps + 1, 3) health, food, water, index = age (protocol v3)
    actions: dict = None  # (episode, agent) -> (life_steps, heads) action chosen at each age (protocol v3)

    def __len__(self):
        return len(self.meta["age"])


def load_records(episodes_dir, record_set, split_seed, fixed_age=None):
    """Load every record of one kind from a collection directory."""
    if record_set not in RECORD_SETS:
        raise ValueError(f"record_set must be one of {RECORD_SETS}, got {record_set!r}")
    if (record_set == "fixed") != (fixed_age is not None):
        raise ValueError("fixed_age is required for record_set 'fixed' and only there")
    metas = [name for name in META_FILES if os.path.exists(os.path.join(episodes_dir, name))]
    if len(metas) != 1:
        raise ValueError(f"{episodes_dir}: expected exactly one of {META_FILES}, found {metas}")
    with open(os.path.join(episodes_dir, metas[0])) as fh:
        protocol = json.load(fh)
    version = {name: len(META_FILES) - k for k, name in enumerate(META_FILES)}[metas[0]]
    v2, v3 = version >= 2, version >= 3
    if record_set == "fixed" and fixed_age not in protocol["fixed_ages"]:
        raise ValueError(f"age {fixed_age} was not collected (fixed ages {protocol['fixed_ages']})")
    files = sorted(glob.glob(os.path.join(episodes_dir, "episode_*.pt")))
    if len(files) != protocol["episodes"]:
        raise ValueError(f"{episodes_dir}: {len(files)} episode files, the collection metadata says {protocol['episodes']}")

    cols = {k: [] for k in ("episode", "map_id", "agent", "age", "row", "col", "life_steps", "censored", "split")}
    ins = {k: [] for k in INPUTS + (("obs_history",) if v2 else ())}
    tiles, trajectories, depletions = [], {}, []
    vitals, actions = ({}, {}) if v3 else (None, None)
    for e, path in enumerate(files):
        ep = torch.load(path, weights_only=True)
        if ep["meta"]["episode"] != e:
            raise ValueError(f"{path}: episode index {ep['meta']['episode']} at position {e}")
        tiles.append(ep["tiles"].numpy())
        depletions.append(ep["depletion_events"].numpy() if v2 else None)
        split = assign_split(split_seed, protocol["map_seed"], ep["meta"]["map_id"])
        for aid, life in ep["agents"].items():
            trajectory = life["trajectory"].numpy()
            trajectories[(e, aid)] = trajectory
            if v3:
                vitals[(e, aid)] = life["vitals"].numpy()
                actions[(e, aid)] = life["actions"].numpy()
                if len(vitals[(e, aid)]) != len(trajectory) or len(actions[(e, aid)]) != len(trajectory) - 1:
                    raise ValueError(f"{path}: agent {aid} has {len(trajectory)} positions, {len(vitals[(e, aid)])} vitals "
                                     f"and {len(actions[(e, aid)])} actions")
            rec = life[record_set]
            if rec is None:
                continue
            ages = rec["age"].numpy()
            idx = np.flatnonzero(ages == fixed_age) if record_set == "fixed" else np.arange(len(ages))
            n = len(idx)
            if n == 0:
                continue
            for k, v in (("episode", e), ("map_id", ep["meta"]["map_id"]), ("agent", aid),
                         ("life_steps", len(trajectory) - 1), ("censored", life["censored"]), ("split", split)):
                cols[k].append(np.full(n, v))
            for k in ("age", "row", "col"):
                cols[k].append(rec[k].numpy()[idx])
            for k in ("obs", "tile_obs", "enc_obs", "enc_tiles"):
                ins[k].append(rec[k].numpy()[idx])
            if v2:
                ins["obs_history"].append(rec["obs_history"].numpy()[idx])  # (n, K, obs dim)
            for k in ("c", "h"):
                state = rec[k].numpy()[:, idx]  # (layers, n, hidden)
                ins[k].append(state.transpose(1, 0, 2).reshape(n, -1))
    if not cols["age"]:
        raise ValueError(f"{episodes_dir}: no {record_set} records" + (f" at age {fixed_age}" if fixed_age else ""))
    meta = {k: np.concatenate(v) for k, v in cols.items()}
    inputs = {k: np.concatenate(v).astype(np.float32) for k, v in ins.items()}
    if v2 and not np.array_equal(inputs["obs_history"][:, -1], inputs["obs"]):
        raise ValueError(f"{episodes_dir}: the last history frame differs from the observation")
    obs_layout(inputs["obs"].shape[1])  # raises on a layout the body labels cannot be read from
    return Records(meta, inputs, tiles, trajectories, protocol, depletions, vitals, actions)


def playable_bounds(map_size, map_center):
    border = (map_size - map_center) // 2
    return border, border + map_center  # inclusive row/col range of agent positions


def position_targets(records, map_size, map_center):
    """(n, 2) class indices of row and column inside the playable area, and the number of classes per coordinate."""
    low, high = playable_bounds(map_size, map_center)
    pos = np.stack([records.meta["row"], records.meta["col"]], axis=1).astype(np.int64)
    if pos.min() < low or pos.max() > high:
        raise ValueError(f"positions outside the playable area [{low}, {high}]: {pos.min()}..{pos.max()}")
    return pos - low, map_center + 1


def own_entity_row(obs, agent_ids):
    """Index of the entity row holding the agent itself in each observation; raises if it is missing."""
    own_id, row0, n_rows = obs_layout(obs.shape[1])
    if not np.array_equal(obs[:, own_id], agent_ids):
        raise ValueError(f"observation column {own_id} is not the agent id")
    ids = obs[:, row0:row0 + ENTITY_STRIDE * n_rows:ENTITY_STRIDE]
    hit = ids == np.asarray(agent_ids)[:, None]
    if not (hit.sum(1) == 1).all():
        raise ValueError(f"{int((hit.sum(1) != 1).sum())} observations without exactly one own entity row")
    return hit.argmax(1)


def body_targets(records, variable):
    """Health, food or water of the agent from its own entity row (checked against the vitals of v3 collections)."""
    if variable not in BODY_OFFSETS:
        raise ValueError(f"body variable must be one of {tuple(BODY_OFFSETS)}, got {variable!r}")
    obs = records.inputs["obs"]
    row = own_entity_row(obs, records.meta["agent"])
    row0 = obs_layout(obs.shape[1])[1]
    values = obs[np.arange(len(obs)), row0 + ENTITY_STRIDE * row + BODY_OFFSETS[variable]].astype(np.float32)
    if records.vitals is not None:
        column = list(BODY_OFFSETS).index(variable)
        truth = np.array([records.vitals[(e, a)][t, column] for e, a, t in
                          zip(records.meta["episode"], records.meta["agent"], records.meta["age"])], dtype=np.float32)
        if not np.array_equal(values, truth):
            raise ValueError(f"{variable} from the own entity row differs from the recorded vitals in "
                             f"{int((values != truth).sum())} records")
    return values


def first_seen_map(trajectory, shape):
    """Age at which each tile first entered the agent's 3x3 view (spawn = age 0); a large sentinel where never seen."""
    first = np.full(shape, np.iinfo(np.int32).max, dtype=np.int32)
    for age in range(len(trajectory) - 1, -1, -1):  # descending, so the earliest age is written last
        r, c = int(trajectory[age][0]), int(trajectory[age][1])
        first[max(r - VIEW_RADIUS, 0):r + VIEW_RADIUS + 1, max(c - VIEW_RADIUS, 0):c + VIEW_RADIUS + 1] = age
    return first


def resource_cells(records, map_size, map_center, split="train"):
    """Playable cells that hold water or foliage on at least one map of the split, as a (centre+1)^2 mask.

    The generators keep some cells grass on every map (the structured and unstructured generators a two-cell ring
    inside the border); a query there is answered by its position alone.
    """
    low, high = playable_bounds(map_size, map_center)
    episodes = np.unique(records.meta["episode"][records.meta["split"] == split])
    if len(episodes) == 0:
        raise ValueError(f"no {split} maps to find resource cells on")
    resources = [m for m, cls in TILE_CLASSES.items() if cls != TILE_CLASSES[GRASS]]
    mask = np.zeros((high - low + 1, high - low + 1), dtype=bool)
    for e in episodes:
        mask |= np.isin(records.tiles[e][low:high + 1, low:high + 1], resources)
    return mask


QUERY_STRATA = {"all": (True, False), "seen": (True,)}


def tile_type_queries(records, map_size, map_center, queries_per_class, rng, strata="all"):
    """Balanced tile-type queries per record, separately for tiles seen and never seen up to the record's age.

    Queries are restricted to resource cells (resource_cells on the train maps). Within each stratum every class gets
    the same number of queries (at most queries_per_class, limited by the rarest class there), so chance is exactly
    1/3 in both strata. strata "seen" keeps only the cells the agent has already had in view, so the fit is not
    dominated by queries no memory can answer; "all" keeps both. Returns a dict of (q,) arrays: record index, row, col (absolute map coordinates), label,
    seen flag, in_view flag (the cell is in the record's current 3x3 view, a subset of seen) and recency (steps since
    the cell was last in view: 0 in view, -1 never seen), plus "eligible", the resource-cell mask of the playable area.
    """
    low, high = playable_bounds(map_size, map_center)
    eligible = resource_cells(records, map_size, map_center)
    out = {k: [] for k in ("record", "row", "col", "label", "seen", "in_view", "recency")}
    order = np.lexsort((records.meta["age"], records.meta["agent"], records.meta["episode"]))
    current_life, first = None, None
    for i in order:
        e, aid, age = int(records.meta["episode"][i]), int(records.meta["agent"][i]), int(records.meta["age"][i])
        tiles = records.tiles[e]
        if (e, aid) != current_life:
            current_life, first = (e, aid), first_seen_map(records.trajectories[(e, aid)], tiles.shape)
        area = np.zeros(tiles.shape, dtype=bool)
        area[low:high + 1, low:high + 1] = eligible
        for seen in QUERY_STRATA[strata]:
            stratum = area & ((first <= age) if seen else (first > age))
            cells = [np.argwhere(stratum & (tiles == material)) for material in TILE_CLASSES]
            n = min(queries_per_class, *(len(c) for c in cells))
            if n == 0:
                continue
            for material, candidates in zip(TILE_CLASSES, cells):
                pick = candidates[rng.choice(len(candidates), size=n, replace=False)]
                out["record"].append(np.full(n, i))
                out["row"].append(pick[:, 0])
                out["col"].append(pick[:, 1])
                out["label"].append(np.full(n, TILE_CLASSES[material]))
                out["seen"].append(np.full(n, seen))
                out["in_view"].append((np.abs(pick[:, 0] - int(records.meta["row"][i])) <= VIEW_RADIUS)
                                      & (np.abs(pick[:, 1] - int(records.meta["col"][i])) <= VIEW_RADIUS))
                traj = records.trajectories[(e, aid)][:age + 1]
                near = ((np.abs(traj[:, None, 0] - pick[None, :, 0]) <= VIEW_RADIUS)
                        & (np.abs(traj[:, None, 1] - pick[None, :, 1]) <= VIEW_RADIUS))
                out["recency"].append(np.where(near.any(0), np.argmax(near[::-1], axis=0), -1))
    if not out["record"]:
        raise ValueError("no balanced tile-type queries could be drawn")
    queries = {k: np.concatenate(v) for k, v in out.items()}
    queries["eligible"] = eligible
    return queries


# 16 and 32 need a collection made with --obs-history 32; history_input raises on a pool that kept fewer, which
# is how an old pool refuses rather than silently returning a shorter buffer. The crossover where the state
# overtakes the buffer landed exactly at 8, the only horizon ever stored, so it could not be told apart from the
# storage limit.
FRAME_STACKS = (2, 4, 8, 16, 32)
# path2 (2026-10-04) is the recent heading: the displacement to the last two positions. While agents walk straight,
# the offset to where they stood k steps ago is about k times the heading, so a state that only knows its heading
# reads as path memory; c+path2 against c_shuffled+path2 separates the two.
PATH_INPUTS = ("path32", "path32_vitals", "path32_spawn", "obs_hist8_path8", "obs_hist8_path32",
               "obs_hist8_path32_vitals", "path2")
HISTORY_INPUTS = tuple(f"obs_hist{k}" for k in FRAME_STACKS) + PATH_INPUTS
HISTORY_PATTERN = re.compile(r"obs_hist(\d+)|(?:obs_hist(\d+)_)?path(\d+)(_vitals)?(_spawn)?")


def path_features(records, steps, vitals):
    """(n, steps * 3) displacement from the current position to the position at age - j (j = 1..steps) and a flag
    that age - j lies in the life (zeros before spawn); with vitals (n, steps * 5), also the food and water levels at
    age - j (protocol v3). The policy observation holds no position, so this is a perfect record of the agent's path
    that a frame buffer lacks."""
    if vitals and records.vitals is None:
        raise ValueError("path inputs with vitals need a protocol-v3 collection")
    out = np.zeros((len(records), steps, 5 if vitals else 3), dtype=np.float32)
    back = np.arange(1, steps + 1)
    for i in range(len(records)):
        life = (int(records.meta["episode"][i]), int(records.meta["agent"][i]))
        age = int(records.meta["age"][i])
        traj = records.trajectories[life].astype(np.int64)
        past = age - back[back <= age]
        out[i, :len(past), :2] = traj[past] - traj[age]
        out[i, :len(past), 2] = 1.0
        if vitals:
            out[i, :len(past), 3:5] = records.vitals[life][past, 1:3]
    return out.reshape(len(records), -1)


def history_input(records, name):
    """Frame stacks of the last k observations (obs_hist<k>, protocol v2+) and path-integration controls:
    path<k>[_vitals] (path_features) and obs_hist<k>_path<m>[_vitals] (the frame stack followed by the path)."""
    m = HISTORY_PATTERN.fullmatch(name)
    if m is None:
        raise ValueError(f"unknown history input {name!r}")
    stack = m.group(1) or m.group(2)
    parts = []
    if stack is not None:
        if "obs_history" not in records.inputs:
            raise ValueError(f"input {name} needs a protocol-v2 collection with observation history")
        history = records.inputs["obs_history"]
        if int(stack) > history.shape[1]:
            raise ValueError(f"input {name} needs {stack} frames, the collection kept {history.shape[1]}")
        parts.append(history[:, -int(stack):].reshape(len(records), -1))
    if m.group(3) is not None:
        parts.append(path_features(records, int(m.group(3)), vitals=m.group(4) is not None))
    if m.group(5) is not None:
        # The spawn cell, which the path cannot supply: displacements are relative, so path alone fixes position
        # only up to an unknown origin. Path + spawn therefore *determines* the current cell exactly, which makes
        # this a positive control for whether the probe can integrate at all, not a baseline.
        parts.append(np.stack([records.trajectories[(int(e), int(a))][0]
                               for e, a in zip(records.meta["episode"], records.meta["agent"])]).astype(np.float32))
    return np.concatenate(parts, axis=1)


# The X of an incremental probe is either a history input or one of the recorded frames. The frames matter for the
# density ladder: its baseline is the *current* observation, and a ratio of two accuracies cannot say whether the
# state adds anything once that baseline is strong, because the state contains the frame and the ratio floors at 1.
PLAIN_COMBINED = ("obs", "tile_obs", "enc_obs")
# path32_spawn is everything the agent could know about where it is: its whole recent path and its origin. At young
# ages path32 already spans the entire life, so "c adds nothing over this" would close the position question.
RICH_COMBINED = ("path32_spawn",)
# The frame buffers as X (2026-10-04): "the state matches a buffer of the right length" compared separately fitted
# probes; whether the state adds anything beyond the buffer is c+obs_hist<k> against c_shuffled+obs_hist<k>.
BUFFER_COMBINED = tuple(f"obs_hist{k}" for k in FRAME_STACKS)
HEADING_COMBINED = ("path2",)
COMBINED_INPUTS = ("c+path32", "c_shuffled+path32", "c+path32_vitals", "c_shuffled+path32_vitals",
                   "c+obs_hist8_path32", "c_shuffled+obs_hist8_path32") + tuple(
    f"{state}+{rest}" for rest in PLAIN_COMBINED + RICH_COMBINED + BUFFER_COMBINED + HEADING_COMBINED
    for state in ("c", "c_shuffled"))
SHUFFLE_SEED = 20260911


def shuffled_state(records, name="c"):
    """The recorded state with rows permuted within each split (fixed seed): the same distribution as the real state
    but unrelated to the record, the size-matched control for incremental probes (c + X vs shuffled c + X)."""
    return shuffle_rows(records.inputs[name], records.meta["split"])


def shuffle_rows(x, splits):
    """Rows of x permuted within each split with the fixed shuffle seed (the permutation of shuffled_state)."""
    out = np.empty_like(x)
    rng = np.random.default_rng(SHUFFLE_SEED)
    for split in np.unique(splits):
        idx = np.flatnonzero(splits == split)
        out[idx] = x[rng.permutation(idx)]
    return out


PROJECTED_PATTERN = re.compile(r"(c|h)_(pca|rand)(\d+)")
PROJECTION_SEED = 4241


def projected_input(records, name):
    """The state projected to `k` dimensions, so two runs of different width can be probed at equal input size.

    Structured Big carries a 256-unit state where every other pilot has 64, and a probe reading four times the
    width can do more regardless of what is encoded. Every cross-pilot comparison in the programme inherits that,
    so the state has to be read at a matched size before any of them mean anything.

    Two projections, because they fail differently. **pca** keeps the directions the state actually varies in, so
    it is the fair "same information, fewer dimensions" comparison - but it is fitted, and fitting it on the whole
    set would let test rows influence their own features, so it is fitted on the training split alone. **rand** is
    a fixed Gaussian projection scaled by 1/sqrt(k), which preserves distances in expectation and is not fitted at
    all; if the two disagree, the difference is what the fitting bought.
    """
    m = PROJECTED_PATTERN.fullmatch(name)
    if m is None:
        raise ValueError(f"unknown projected input {name!r}")
    state, kind, k = m.group(1), m.group(2), int(m.group(3))
    x = np.asarray(records.inputs[state], dtype=np.float64)
    if k > x.shape[1]:
        raise ValueError(f"cannot project {state} of width {x.shape[1]} up to {k} dimensions")
    if kind == "rand":
        rng = np.random.default_rng(PROJECTION_SEED)
        return (x @ (rng.normal(size=(x.shape[1], k)) / np.sqrt(k))).astype(np.float32)
    train = np.asarray(records.meta["split"]) == "train"
    if train.sum() < k:
        raise ValueError(f"PCA to {k} dimensions needs at least {k} training rows, got {int(train.sum())}")
    mean = x[train].mean(0)
    _, _, vt = np.linalg.svd(x[train] - mean, full_matrices=False)
    return ((x - mean) @ vt[:k].T).astype(np.float32)


# Width-matched incremental inputs (2026-10-05): a 256-unit state projected to k dimensions, joined to X, against
# the same projection shuffled within the split - so runs of different width are compared at equal probe input size.
PROJECTED_COMBINED_PATTERN = re.compile(r"(c_(?:pca|rand)\d+)(_shuffled)?\+(.+)")
COMBINABLE = ("path32", "path32_vitals", "obs_hist8_path32") + PLAIN_COMBINED + RICH_COMBINED + BUFFER_COMBINED \
    + HEADING_COMBINED


def is_combined(name):
    """Is `name` an incremental input: a listed c / c_shuffled combination, or a projected state joined to X?"""
    if name in COMBINED_INPUTS:
        return True
    m = PROJECTED_COMBINED_PATTERN.fullmatch(name)
    return bool(m) and m.group(3) in COMBINABLE


def combined_input(records, name):
    """Incremental-probe inputs "c+X" and "c_shuffled+X" (X a history input): does the recurrent state add
    information to X beyond what a size-matched unrelated state adds? Also "c_pca64+X" / "c_pca64_shuffled+X"
    (and rand), the width-matched version."""
    if not is_combined(name):
        raise ValueError(f"unknown combined input {name!r}; known: {COMBINED_INPUTS} or "
                         f"{PROJECTED_COMBINED_PATTERN.pattern} with X in {COMBINABLE}")
    m = PROJECTED_COMBINED_PATTERN.fullmatch(name)
    if m:
        state, rest = m.group(1), m.group(3)
        x = projected_input(records, state)
        if m.group(2):
            x = shuffle_rows(x, records.meta["split"])
    else:
        state, rest = name.split("+", 1)
        x = records.inputs["c"] if state == "c" else shuffled_state(records, "c")
    if rest in PLAIN_COMBINED:
        if rest not in records.inputs:
            raise ValueError(f"combined input {name} needs the recorded input {rest!r}, which this collection lacks")
        other = records.inputs[rest]
    else:
        other = history_input(records, rest)
    return np.concatenate([x, other], axis=1)


def query_features(rows, cols, map_size, map_center, dim):
    """Query position features: coordinates scaled to [0, 1] and a sinusoidal encoding of dimension dim (divisible by 4)."""
    if dim % 4:
        raise ValueError(f"encoding dimension must be divisible by 4, got {dim}")
    low, _ = playable_bounds(map_size, map_center)
    rel = np.stack([rows - low, cols - low], axis=1).astype(np.float32)
    return np.concatenate([rel / map_center, _sinusoid(rel, dim)], axis=1).astype(np.float32)


def relative_query_features(rows, cols, agent_rows, agent_cols, map_center, dim):
    """Egocentric query features: the offset of the queried cell from the agent, shifted to 0..2*centre per axis and
    scaled to [0, 1], and a sinusoidal encoding of the shifted offset (dimension dim, divisible by 4)."""
    if dim % 4:
        raise ValueError(f"encoding dimension must be divisible by 4, got {dim}")
    rel = np.stack([rows - agent_rows + map_center, cols - agent_cols + map_center], axis=1).astype(np.float32)
    if rel.min() < 0 or rel.max() > 2 * map_center:
        raise ValueError("query offsets beyond the playable area")
    return np.concatenate([rel / (2 * map_center), _sinusoid(rel, dim)], axis=1).astype(np.float32)


def _sinusoid(rel, dim):
    freqs = np.exp(np.arange(dim // 4, dtype=np.float32) * -(np.log(10000.0) / (dim // 4)))
    return np.concatenate([np.sin(rel[:, :1] * freqs), np.cos(rel[:, :1] * freqs),
                           np.sin(rel[:, 1:] * freqs), np.cos(rel[:, 1:] * freqs)], axis=1)
