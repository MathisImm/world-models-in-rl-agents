import csv
import importlib.util
import json

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)

MAP_SIZE, MAP_CENTER, HISTORY = 16, 8, 4  # playable positions 4..12
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1), (0, 0)]  # move head: up, down, right, left, none


def write_collection(tmp_path, n_episodes=300, steps=4, seed=0):
    """Synthetic protocol-v3 collection: random walks over the five moves, random maps inside a grass ring,
    tile_obs = the true 3x3 view (scrub on depleted foliage), c = the initial map in a 5x5 window around the agent (a
    perfect local map), food and water draining by 4 per step and refilled at random, random foliage depletion; half
    of the lives end by death after the last step, the other half are cut by the horizon."""
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    d = tmp_path / "pool"
    d.mkdir()
    for e in range(n_episodes):
        tiles = np.full((MAP_SIZE, MAP_SIZE), 2)
        tiles[5:12, 5:12] = rng.choice([1, 2, 4], size=(7, 7), p=[0.25, 0.5, 0.25])
        traj, moves = [rng.integers(5, 12, size=2)], []
        for _ in range(steps):
            m = int(rng.integers(5))
            moves.append(m)
            traj.append(np.clip(traj[-1] + MOVES[m], 5, 11))
        traj = np.array(traj)
        vitals = [(100, 100, 100)]
        for _ in range(steps):
            food = 100 if rng.random() < 0.25 else max(vitals[-1][1] - 4, 0)
            water = 100 if rng.random() < 0.2 else max(vitals[-1][2] - 4, 0)
            vitals.append((100, food, water))
        vitals = np.array(vitals)
        foliage = np.argwhere(tiles == 4)
        events = []
        for r, c in foliage[rng.random(len(foliage)) < 0.3]:
            t0 = int(rng.integers(0, steps + 1))
            events.append((t0, r, c, 1))
            if rng.random() < 0.5:
                events.append((int(rng.integers(t0 + 1, steps + 3)), r, c, 0))

        def view(p, t):
            current = tiles.copy()
            for r, c in foliage:
                flags = [f for tick, rr, cc, f in sorted(events) if rr == r and cc == c and tick <= t]
                if flags and flags[-1] == 1:
                    current[r, c] = 3
            return current[p[0] - 1:p[0] + 2, p[1] - 1:p[1] + 2].reshape(-1).astype(np.float32)

        ages = np.arange(1, steps + 1)
        obs = np.zeros((steps + 1, 180), dtype=np.float32)
        for t in range(steps + 1):
            obs[t, -9:] = view(traj[t], t)
            obs[t, 19] = obs[t, 21] = 1.0
            obs[t, 20] = obs[t, 23] = t
            obs[t, 27:30] = vitals[t]
        history = np.stack([np.concatenate([np.zeros((max(0, HISTORY - t - 1), 180), np.float32),
                                            obs[max(0, t - HISTORY + 1):t + 1]]) for t in ages])
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32)
        rec = {"age": torch.as_tensor(ages, dtype=torch.int32), "row": torch.as_tensor(traj[ages, 0], dtype=torch.int32),
               "col": torch.as_tensor(traj[ages, 1], dtype=torch.int32), "obs": f32(obs[ages]),
               "obs_history": f32(history), "tile_obs": f32(obs[ages, -9:]), "enc_obs": torch.zeros(steps, 4),
               "enc_tiles": torch.zeros(steps, 4),
               "c": f32(np.stack([tiles[p[0] - 2:p[0] + 3, p[1] - 2:p[1] + 3].reshape(-1) for p in traj[ages]]))[None],
               "h": f32(rng.standard_normal((1, steps, 6)))}
        actions = np.zeros((steps, 3), dtype=np.int16)
        actions[:, 2] = moves
        censored = bool(e % 2)
        agents = {1: {"death_tick": None if censored else steps + 1, "censored": censored,
                      "trajectory": torch.as_tensor(traj, dtype=torch.int16),
                      "vitals": torch.as_tensor(vitals, dtype=torch.int16), "actions": torch.as_tensor(actions),
                      "sampled": rec, "final": None, "fixed": None}}
        torch.save({"meta": {"episode": e, "map_id": 1000 + e}, "tiles": torch.as_tensor(tiles, dtype=torch.int16),
                    "depletion_events": torch.tensor(events, dtype=torch.int32).reshape(-1, 4), "agents": agents},
                   d / f"episode_{e:06d}.pt")
    (d / "collection_meta_episodes_v3.json").write_text(json.dumps({"episodes": n_episodes, "map_seed": 0, "fixed_ages": [],
                                                                    "obs_history": HISTORY}))
    config = tmp_path / "config.yaml"
    config.write_text(f"basic:\n  env:\n    map_size: {MAP_SIZE}\n    map_center: {MAP_CENTER}\n")
    return d, config


def _state(events, r, c, tick):
    """(tick, flag) of the last depletion event of a cell at or before tick; (0, 0) without one."""
    return max([(t, f) for t, rr, cc, f in events if rr == r and cc == c and t <= tick], default=(0, 0))


def test_patch_recency_and_labels_match_brute_force(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import TILE_CLASSES, load_records
    from rlmt_repro.probing.memory_probes import (FOOD_AGE_BINS, depletion_state, food_age_labels, layout_labels,
                                                  patch_offsets, patch_recency, resource_labels)

    d, _ = write_collection(tmp_path, n_episodes=30)
    rec = load_records(str(d), "sampled", split_seed=0)
    offsets = patch_offsets(2)
    recency = patch_recency(rec, offsets)
    layout = layout_labels(rec, offsets, MAP_SIZE, MAP_CENTER)
    now, last = resource_labels(rec, offsets, MAP_SIZE, MAP_CENTER, recency)
    food_age = food_age_labels(rec, offsets, MAP_SIZE, MAP_CENTER)
    for i in range(len(rec)):
        e, age = rec.meta["episode"][i], rec.meta["age"][i]
        traj = rec.trajectories[(e, rec.meta["agent"][i])]
        events = rec.depletions[e]
        for k, (dr, dc) in enumerate(offsets):
            r, c = rec.meta["row"][i] + dr, rec.meta["col"][i] + dc
            seen = [t for t in range(age + 1) if abs(traj[t][0] - r) <= 1 and abs(traj[t][1] - c) <= 1]
            assert recency[i, k] == (age - seen[-1] if seen else -1)
            if rec.tiles[e][r, c] == 4 and 4 <= r <= 12 and 4 <= c <= 12:
                tick, flag = _state(events, r, c, age)
                assert now[i, k] == flag and last[i, k] == (_state(events, r, c, seen[-1])[1] if seen else -1)
                if flag == 1:
                    lo, hi = FOOD_AGE_BINS[food_age[i, k]]
                    assert lo <= age - tick <= (hi if hi is not None else 10 ** 6)
                else:
                    assert food_age[i, k] == -1
            else:
                assert now[i, k] == -1 and food_age[i, k] == -1
            if layout[i, k] >= 0:
                assert layout[i, k] == TILE_CLASSES[int(rec.tiles[e][r, c])]
    events = np.array([(3, 5, 5, 1), (7, 5, 5, 0), (2, 6, 6, 1)])
    got = depletion_state(events, np.array([5, 5, 5, 6, 7]), np.array([5, 5, 5, 6, 7]), np.array([2, 5, 9, 2, 9]), MAP_SIZE)
    assert got.tolist() == [0, 1, 0, 1, 0]


def test_nearest_targets_match_brute_force(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.memory_probes import nearest_targets

    d, _ = write_collection(tmp_path, n_episodes=30, steps=12)
    rec = load_records(str(d), "sampled", split_seed=0)
    offsets, ok, recency, walked_away = nearest_targets(rec, 1)
    assert ok.any() and not ok.all() and {0, 1} <= set(walked_away[ok].tolist())
    for i in range(len(rec)):
        e, age = rec.meta["episode"][i], rec.meta["age"][i]
        traj = rec.trajectories[(e, rec.meta["agent"][i])]
        pos = np.array([rec.meta["row"][i], rec.meta["col"][i]])
        seen = [tuple(cell) for cell in np.argwhere(rec.tiles[e] == 1)
                if any(abs(traj[t][0] - cell[0]) <= 1 and abs(traj[t][1] - cell[1]) <= 1 for t in range(age + 1))]
        in_view = any(abs(r - pos[0]) <= 1 and abs(c - pos[1]) <= 1 for r, c in seen)
        assert ok[i] == (bool(seen) and not in_view)
        if ok[i]:
            best = min(abs(r - pos[0]) + abs(c - pos[1]) for r, c in seen)       # Manhattan: moves on an open map
            assert np.abs(offsets[i]).sum() == best
            cell = pos + offsets[i].astype(int)
            last = max(t for t in range(age + 1) if abs(traj[t][0] - cell[0]) <= 1 and abs(traj[t][1] - cell[1]) <= 1)
            assert recency[i] == age - last
            if age >= 8:
                closer = abs(traj[age - 8][0] - cell[0]) + abs(traj[age - 8][1] - cell[1]) < abs(pos - cell).sum()
                assert walked_away[i] == int(closer)
            else:
                assert walked_away[i] == -1
        else:
            assert recency[i] == -1 and walked_away[i] == -1


def test_path_features_match_brute_force(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.episode_data import path_features
    from rlmt_repro.probing.memory_probes import memory_input

    d, _ = write_collection(tmp_path, n_episodes=10, steps=12)
    rec = load_records(str(d), "sampled", split_seed=0)
    feats = path_features(rec, 5, vitals=True).reshape(len(rec), 5, 5)
    for i in range(len(rec)):
        e, a, age = rec.meta["episode"][i], rec.meta["agent"][i], int(rec.meta["age"][i])
        traj, vitals = rec.trajectories[(e, a)], rec.vitals[(e, a)]
        for j in range(1, 6):
            if j <= age:
                want = [traj[age - j][0] - traj[age][0], traj[age - j][1] - traj[age][1], 1, vitals[age - j][1],
                        vitals[age - j][2]]
            else:
                want = [0, 0, 0, 0, 0]
            assert feats[i, j - 1].tolist() == want
    both = memory_input(rec, "obs_hist2_path5", MAP_SIZE, MAP_CENTER, 8)
    assert np.array_equal(both, np.concatenate([rec.inputs["obs_history"][:, -2:].reshape(len(rec), -1),
                                                path_features(rec, 5, vitals=False)], 1))


def test_average_precision():
    import numpy as np

    from rlmt_repro.probing.memory_probes import average_precision

    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert average_precision(scores, np.array([True, False, True, False])) == (1 + 2 / 3) / 2
    assert average_precision(scores, np.array([False, False, False, True])) == 0.25
    assert average_precision(scores, np.zeros(4, dtype=bool)) is None


def test_history_and_prediction_targets_match_brute_force(tmp_path):
    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.memory_probes import VIEW_CLASSES, event_within, next_view_labels, since_intake

    d, _ = write_collection(tmp_path, n_episodes=40, steps=12)
    rec = load_records(str(d), "sampled", split_seed=0)
    steps, ever = since_intake(rec, 1)
    eat = event_within(rec, 1, 8)
    die = event_within(rec, None, 8)
    labels, moves, recency = next_view_labels(rec, MAP_SIZE)
    for i in range(len(rec)):
        e, a, age = rec.meta["episode"][i], rec.meta["agent"][i], rec.meta["age"][i]
        food = rec.vitals[(e, a)][:, 1]
        traj = rec.trajectories[(e, a)]
        life = len(traj) - 1
        rises = [t for t in range(1, life + 1) if food[t] > food[t - 1]]
        before = [t for t in rises if t <= age]
        assert steps[i] == (age - before[-1] if before else age) and ever[i] == bool(before)
        censored = bool(rec.meta["censored"][i])
        known_without_event = life - age >= 8 or not censored
        assert eat[i] == (1 if any(age < t <= age + 8 for t in rises) else (0 if known_without_event else -1))
        dies = (not censored) and life - age <= 7
        assert die[i] == (1 if dies else (0 if known_without_event else -1))
        if age < life:
            nxt = traj[age + 1]
            assert moves[i] == rec.actions[(e, a)][age, 2]
            for k, (dr, dc) in enumerate([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)]):
                r, c = nxt[0] + dr, nxt[1] + dc
                material = int(rec.tiles[e][r, c])
                if material == 4 and _state(rec.depletions[e], r, c, age + 1)[1] == 1:
                    material = 3
                assert labels[i, k] == VIEW_CLASSES.get(material, -1)
                assert (recency[i, k] == 0) == (abs(r - traj[age][0]) <= 1 and abs(c - traj[age][1]) <= 1)
        else:
            assert (labels[i] == -1).all()


def test_memory_cli_positive_controls_and_references(tmp_path):
    from rlmt_repro.probing.memory_probes import RESULT_FIELDS, main

    d, config = write_collection(tmp_path, n_episodes=200, steps=12)
    out = tmp_path / "out"
    main(["--episodes-dir", str(d), "--config-path", str(config), "--run-id", "synthetic", "--ckp", "1",
          "--record-set", "sampled",
          "--targets", "layout_patch,resource_patch,nearest_water,nearest_foliage,past_offset_4,since_food,die_within_8,next_view",
          "--inputs", "tile_obs,c,obs,none,clock,obs_hist2,path32_vitals,c+path32,c_shuffled+path32", "--models", "ridge,mlp", "--patch-radius", "2", "--split-seed", "0", "--refits", "1",
          "--query-dim", "8", "--mlp-batch-size", "128", "--mlp-max-steps", "2000", "--mlp-eval-every", "100",
          "--mlp-patience", "6", "--mlp-lrs", "1e-3", "--mlp-weight-decays", "0", "--device", "cpu", "--threads", "2",
          "--out-dir", str(out)])
    with open(out / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == RESULT_FIELDS
    value = {(r["target"], r["input"], r["model"], r["metric"], r["stratum"]): float(r["value"]) for r in rows}
    layout = lambda inp, stratum, model="mlp": value[("layout_patch", inp, model, "balanced_accuracy", stratum)]
    assert layout("tile_obs", "in_view") > 0.9  # the view decodes the cells in view
    assert layout("c", "recency_1") > 0.8 and layout("c", "never_seen") > 0.8  # c is a local map
    assert layout("tile_obs", "recency_1") < 0.6
    assert layout("", "recency_1", "recall") == 1.0 and layout("none", "never_seen") < 0.5
    ap = {(r["input"], r["stratum"]): (float(r["value"]), float(r["chance"])) for r in rows
          if r["target"] == "layout_patch" and r["metric"] == "macro_average_precision"}
    assert ap[("tile_obs", "in_view")][0] > 0.9 and ap[("c", "never_seen")][0] > ap[("c", "never_seen")][1] + 0.3
    assert ap[("none", "never_seen")][0] < ap[("none", "never_seen")][1] + 0.1  # no input: about the prevalence
    assert ("nearest_water", "path32_vitals", "mlp", "distance_error_tiles", "all") in value
    assert any(k[:2] == ("nearest_water", "c") and k[4] in ("walked_away", "not_walked_away") for k in value)
    past = lambda inp: value[("past_offset_4", inp, "mlp", "distance_error_tiles", "all")]
    assert past("path32_vitals") < 0.5 * past("none")  # the path record holds the displacement
    assert max(past("c+path32"), past("c_shuffled+path32")) < 0.5 * past("none")  # both combined inputs carry the path
    assert value[("resource_patch", "tile_obs", "mlp", "balanced_accuracy", "in_view")] > 0.8
    # water drains 4 per step from 100, so within 12 steps the synthetic agents only reach the mid and high levels
    assert {("nearest_water", "none", "mlp", "distance_error_tiles", s) for s in ("level_mid", "level_high")} <= set(value)
    since = lambda inp: value[("since_food", inp, "mlp", "mae_steps", "all")]
    assert since("obs") < 0.5 * since("none")  # the food bar tells the steps since eating
    assert value[("die_within_8", "clock", "mlp", "balanced_accuracy", "all")] > 0.8
    view = lambda inp, stratum: value[("next_view", inp, "mlp", "balanced_accuracy", stratum)]
    # shifting the view by the move scores 0.87 on this data (blocked moves and food changes excepted); chance 0.25
    assert view("tile_obs", "stays_in_view") > 0.5 and view("c", "enters_never_seen") > view("tile_obs", "enters_never_seen")


def test_tile_type_probe_accepts_history_and_path_inputs(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import load_records, path_features
    from rlmt_repro.probing.episode_probes import RESULT_FIELDS, main, probe_input

    d, config = write_collection(tmp_path, n_episodes=200, steps=12)
    rec = load_records(str(d), "sampled", split_seed=0)
    assert np.array_equal(probe_input(rec, "path32", MAP_SIZE, MAP_CENTER, 8), path_features(rec, 32, vitals=False))
    out = tmp_path / "tile"
    main(["--episodes-dir", str(d), "--config-path", str(config), "--run-id", "synthetic", "--ckp", "1",
          "--record-set", "sampled", "--targets", "tile_type", "--inputs", "obs_hist2,path32_vitals,none",
          "--models", "mlp", "--split-seed", "0", "--refits", "1", "--queries-per-class", "3", "--query-dim", "8",
          "--query-frame", "egocentric", "--query-strata", "seen", "--mlp-batch-size", "256", "--mlp-max-steps", "3000", "--mlp-eval-every", "100",
          "--mlp-patience", "6", "--mlp-lrs", "1e-3", "--mlp-weight-decays", "0", "--device", "cpu", "--threads", "2",
          "--out-dir", str(out)])
    with open(out / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == RESULT_FIELDS
    value = {(r["input"], r["metric"], r["stratum"]): float(r["value"]) for r in rows}
    assert value[("obs_hist2", "balanced_accuracy", "in_view")] > 0.65  # the current view answers in-view queries
    assert value[("path32_vitals", "balanced_accuracy", "in_view")] < 0.5  # no tiles in the path


def test_past_offsets_and_combined_inputs(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import combined_input, history_input, load_records, shuffled_state
    from rlmt_repro.probing.memory_probes import past_offsets

    d, _ = write_collection(tmp_path, n_episodes=20, steps=12)
    rec = load_records(str(d), "sampled", split_seed=0)
    offsets, ok = past_offsets(rec, 4)
    for i in range(len(rec)):
        e, a, age = rec.meta["episode"][i], rec.meta["agent"][i], int(rec.meta["age"][i])
        traj = rec.trajectories[(e, a)]
        assert ok[i] == (age >= 4)
        if ok[i]:
            assert offsets[i].tolist() == [traj[age - 4][0] - traj[age][0], traj[age - 4][1] - traj[age][1]]
    c = rec.inputs["c"]
    shuffled = shuffled_state(rec)
    assert not np.array_equal(shuffled, c)
    for split in np.unique(rec.meta["split"]):  # a permutation of the rows within each split
        idx = rec.meta["split"] == split
        assert np.array_equal(np.sort(shuffled[idx], axis=0), np.sort(c[idx], axis=0))
    assert np.array_equal(combined_input(rec, "c+path32"), np.concatenate([c, history_input(rec, "path32")], 1))
    assert np.array_equal(combined_input(rec, "c_shuffled+path32")[:, :c.shape[1]], shuffled)
    heading = history_input(rec, "path2")              # the recent heading: displacement to the last two positions
    assert heading.shape == (len(rec), 6)
    assert np.array_equal(combined_input(rec, "c+path2"), np.concatenate([c, heading], 1))


def test_specificity_metrics():
    import numpy as np

    from rlmt_repro.probing.memory_probes import specificity_metrics

    true = np.array([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0]])
    other = np.array([[-3.0, 0.0], [0.0, -3.0], [3.0, 1.0]])  # the third pair is not in opposite directions
    pred = np.array([[2.0, 0.0], [0.0, -2.0], [0.0, 0.0]])    # right for the first record, wrong for the second
    got = {(m, st): (v, ch, n) for m, st, v, ch, n in
           specificity_metrics(pred, true, other, np.ones(3, dtype=bool), np.array([0.5, 0.0]), np.array([10, 2, 10]))}
    assert got[("closer_to_target_than_other_resource", "opposite_directions")] == (0.5, 0.5, 2)
    assert got[("closer_to_target_than_other_resource", "opposite_directions_target_seen_9+")] == (1.0, 1.0, 1)


def test_spawn_appearance_and_balancing_targets(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.memory_probes import (appears_in_view, balance_labels, balanced_view_labels,
                                                  direction_chance, next_view_labels, spawn_targets)

    d, _ = write_collection(tmp_path, n_episodes=30, steps=12)
    rec = load_records(str(d), "sampled", split_seed=0)
    offset, ok = spawn_targets(rec, "spawn_offset", MAP_SIZE, MAP_CENTER)
    here, _ = spawn_targets(rec, "position_absolute", MAP_SIZE, MAP_CENTER)
    spawn, _ = spawn_targets(rec, "spawn_position", MAP_SIZE, MAP_CENTER)
    low = (MAP_SIZE - MAP_CENTER) // 2
    assert ok.all()
    for i in range(len(rec)):
        e, a = rec.meta["episode"][i], rec.meta["agent"][i]
        start = rec.trajectories[(e, a)][0]
        pos = np.array([rec.meta["row"][i], rec.meta["col"][i]])
        assert offset[i].tolist() == (start - pos).tolist()
        assert here[i].tolist() == (pos - low).tolist()
        assert spawn[i].tolist() == (start - low).tolist()

    y = appears_in_view(rec, 1, 3)  # water within 3 steps
    for i in range(len(rec)):
        e, a, age = rec.meta["episode"][i], rec.meta["agent"][i], int(rec.meta["age"][i])
        traj = rec.trajectories[(e, a)]
        cells = np.argwhere(rec.tiles[e] == 1)
        seen_at = lambda t: any(abs(traj[t][0] - c[0]) <= 1 and abs(traj[t][1] - c[1]) <= 1 for c in cells)
        if seen_at(age):
            assert y[i] == -1
            continue
        soon = [t for t in range(age + 1, min(age + 4, len(traj))) if seen_at(t)]
        censored = bool(rec.meta["censored"][i])
        if soon:
            assert y[i] == 1
        elif age + 3 <= len(traj) - 1 or not censored:
            assert y[i] == 0
        else:
            assert y[i] == -1

    balanced = balance_labels(y, rec.meta["split"], seed=0)
    for split in np.unique(rec.meta["split"]):
        m = (rec.meta["split"] == split) & (balanced >= 0)
        counts = np.bincount(balanced[m], minlength=2)
        assert counts[0] == counts[1]
        assert (balanced[balanced >= 0] == y[balanced >= 0]).all()  # only dropped, never relabelled

    labels, _, _ = next_view_labels(rec, MAP_SIZE)
    kept = balanced_view_labels(labels, seed=0)
    for i in range(len(kept)):
        for cls in np.unique(kept[i]):
            if cls >= 0:
                assert (kept[i] == cls).sum() == 1 and (labels[i] == cls).any()
        assert set(np.unique(kept[i])) - {-1} == set(np.unique(labels[i])) - {-1}

    rng = np.random.default_rng(0)
    angles = rng.uniform(-np.pi, np.pi, size=(4000, 1))
    uniform = np.concatenate([np.sin(angles), np.cos(angles)], 1)
    assert abs(direction_chance(uniform[:500], uniform[500:]) - 0.25) < 0.03  # uniform directions: chance 1/4
    east = np.tile(np.array([[0.0, 1.0]]), (500, 1))
    assert direction_chance(east, east) == 1.0  # one direction only


def test_ridge_regression_recovers_a_linear_offset_and_the_buffers_join_the_incremental_inputs():
    import numpy as np

    from rlmt_repro.probing.episode_data import COMBINED_INPUTS
    from rlmt_repro.probing.memory_probes import run_regression

    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 10)).astype(np.float32)
    y = x[:, :2] @ np.array([[2.0, -1.0], [0.5, 3.0]])
    splits = {"train": np.arange(400), "validation": np.arange(400, 500), "test": np.arange(500, 600)}
    pred, true, _, sel = run_regression(x, y, np.ones(600, bool), splits, "cpu", 0, None, True, "ridge")
    assert np.abs(pred - true).max() < 0.05 and sel.startswith("lambda=")
    const, _, _, sel = run_regression(x[:, :0], y, np.ones(600, bool), splits, "cpu", 0, None, True, "ridge")
    assert sel == "constant" and np.allclose(const, y[:400].mean(0))
    assert {"c+obs_hist16", "c_shuffled+obs_hist16", "c+obs_hist32", "c_shuffled+obs_hist32"} <= set(COMBINED_INPUTS)
