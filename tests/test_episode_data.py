import importlib.util
import json

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)

MAP_SIZE, MAP_CENTER, HIDDEN = 16, 8, 5  # playable positions 4..12


def _record(ages, positions, value, aid):
    import torch

    n = len(ages)
    obs = torch.full((n, 180), float(value))
    obs[:, 21:171:15] = 0.0  # entity ids of the 10 rows
    obs[:, 19] = obs[:, 21] = float(aid)  # own id, and the first entity row is the agent's
    obs[:, 27] = torch.arange(n) + 50.0  # hp of that row
    return {
        "age": torch.tensor(ages, dtype=torch.int32),
        "row": torch.tensor([p[0] for p in positions], dtype=torch.int32),
        "col": torch.tensor([p[1] for p in positions], dtype=torch.int32),
        "obs": obs, "tile_obs": torch.zeros(n, 9), "enc_obs": torch.zeros(n, 4), "enc_tiles": torch.zeros(n, 4),
        "h": torch.full((1, n, HIDDEN), float(value)), "c": torch.full((1, n, HIDDEN), float(value) + 0.5),
    }


def write_collection(tmp_path, n_episodes=3):
    """Synthetic collection: two agents per episode walking along a row; agent 2 dies at tick 5."""
    import numpy as np
    import torch

    d = tmp_path / "pool"
    d.mkdir()
    for e in range(n_episodes):
        tiles = torch.full((MAP_SIZE, MAP_SIZE), 2, dtype=torch.int16)  # grass
        # resources only inside a one-cell grass ring of the playable area (4..12), random per map
        inner = np.random.default_rng(e).choice([1, 2, 4], size=(7, 7), p=[0.25, 0.5, 0.25])
        tiles[5:12, 5:12] = torch.as_tensor(inner, dtype=torch.int16)
        agents = {}
        for aid, steps in ((1, 10), (2, 4)):
            traj = [(8, 4 + min(t, 8)) for t in range(steps + 1)]  # index = age, spawn at index 0
            sampled_ages = [1, steps // 2, steps]
            fixed_ages = [a for a in (2, 8) if a <= steps]
            agents[aid] = {
                "death_tick": None if aid == 1 else steps + 1, "censored": aid == 1,
                "trajectory": torch.tensor(traj, dtype=torch.int16),
                "sampled": _record(sampled_ages, [traj[a] for a in sampled_ages], 10 * e + aid, aid),
                "final": _record([steps], [traj[steps]], 10 * e + aid, aid),
                "fixed": _record(fixed_ages, [traj[a] for a in fixed_ages], 10 * e + aid, aid),
            }
        torch.save({"meta": {"episode": e, "map_id": 100 + e, "env_seed": e, "generator_seed": None, "ticks": 10,
                             "protocol": "episodes-v1"},
                    "tiles": tiles, "agents": agents}, d / f"episode_{e:06d}.pt")
    (d / "collection_meta_episodes_v1.json").write_text(json.dumps(
        {"episodes": n_episodes, "map_seed": 0, "fixed_ages": [2, 8], "states_per_life": 3}))
    return d


def test_load_records_sets_and_fixed_ages(tmp_path):
    from rlmt_repro.probing.episode_data import load_records

    d = write_collection(tmp_path)
    sampled = load_records(str(d), "sampled", split_seed=0)
    assert len(sampled) == 3 * 2 * 3
    assert sampled.inputs["c"].shape == (18, HIDDEN) and sampled.inputs["obs"].shape == (18, 180)
    fixed8 = load_records(str(d), "fixed", split_seed=0, fixed_age=8)
    assert len(fixed8) == 3 and set(fixed8.meta["agent"]) == {1}  # agent 2 died before age 8
    # every record of one map lands in one split
    for e in range(3):
        assert len(set(sampled.meta["split"][sampled.meta["episode"] == e])) == 1
    with pytest.raises(ValueError):
        load_records(str(d), "fixed", split_seed=0, fixed_age=16)
    with pytest.raises(ValueError):
        load_records(str(d), "sampled", split_seed=0, fixed_age=8)


def test_position_and_body_targets(tmp_path):
    import numpy as np

    from rlmt_repro.probing.episode_data import body_targets, load_records, position_targets

    rec = load_records(str(write_collection(tmp_path)), "final", split_seed=0)
    pos, n_classes = position_targets(rec, MAP_SIZE, MAP_CENTER)
    assert n_classes == MAP_CENTER + 1 and pos.min() >= 0 and pos.max() <= MAP_CENTER
    assert np.array_equal(pos[:, 0], rec.meta["row"] - 4)
    assert np.all(body_targets(rec, "hp") == 50.0)
    # another agent's row first: the label comes from the agent's own row
    rec.inputs["obs"][:, 21] = 99.0
    rec.inputs["obs"][:, 36] = rec.meta["agent"]
    rec.inputs["obs"][:, 42] = 7.0
    assert np.all(body_targets(rec, "hp") == 7.0)


def test_first_seen_map_counts_the_spawn_view():
    import numpy as np

    from rlmt_repro.probing.episode_data import first_seen_map

    first = first_seen_map(np.array([(5, 5), (5, 6), (5, 7)]), (12, 12))
    assert first[5, 4] == 0 and first[4, 6] == 0 and first[5, 7] == 1 and first[5, 8] == 2
    assert first[5, 9] == np.iinfo(np.int32).max


def test_tile_type_queries_are_balanced_within_seen_and_unseen(tmp_path):
    from collections import Counter

    import numpy as np

    from rlmt_repro.probing.episode_data import first_seen_map, load_records, query_features, tile_type_queries

    rec = load_records(str(write_collection(tmp_path)), "final", split_seed=0)
    q = tile_type_queries(rec, MAP_SIZE, MAP_CENTER, queries_per_class=2, rng=np.random.default_rng(0))
    # the ring (rows and columns 4 and 12) is grass on every map: never eligible, never queried
    ring = np.isin(q["row"], [4, 12]) | np.isin(q["col"], [4, 12])
    assert not ring.any() and q["eligible"].shape == (MAP_CENTER + 1, MAP_CENTER + 1)
    assert q["eligible"][[0, -1], :].sum() == 0 and q["eligible"][:, [0, -1]].sum() == 0 and q["eligible"].sum() > 0
    for seen in (True, False):
        for i in np.unique(q["record"][q["seen"] == seen]):
            counts = Counter(q["label"][(q["record"] == i) & (q["seen"] == seen)])
            assert len(counts) == 3 and len(set(counts.values())) == 1
    for k in range(len(q["record"])):
        i = q["record"][k]
        near = abs(q["row"][k] - rec.meta["row"][i]) <= 1 and abs(q["col"][k] - rec.meta["col"][i]) <= 1
        assert q["in_view"][k] == near and (not near or q["seen"][k])
        assert (q["recency"][k] == 0) == near and (q["recency"][k] >= 0) == q["seen"][k] and q["recency"][k] <= rec.meta["age"][i]
        e, aid, age = rec.meta["episode"][i], rec.meta["agent"][i], rec.meta["age"][i]
        first = first_seen_map(rec.trajectories[(e, aid)], rec.tiles[e].shape)
        assert (first[q["row"][k], q["col"][k]] <= age) == q["seen"][k]
        assert {1: 0, 2: 1, 4: 2}[int(rec.tiles[e][q["row"][k], q["col"][k]])] == q["label"][k]
    feats = query_features(q["row"], q["col"], MAP_SIZE, MAP_CENTER, dim=8)
    assert feats.shape == (len(q["row"]), 10) and feats[:, :2].min() >= 0 and feats[:, :2].max() <= 1


def test_a_state_can_be_joined_to_the_current_frame_and_its_shuffled_control_matches_shape():
    """The density ladder's baseline is the current observation, so the incremental probe has to be able to pair c
    with it - not only with the history inputs the first version allowed."""
    import numpy as np

    from rlmt_repro.probing.episode_data import COMBINED_INPUTS, combined_input

    assert "c+obs" in COMBINED_INPUTS and "c_shuffled+obs" in COMBINED_INPUTS
    n, d_c, d_o = 40, 6, 11
    rng = np.random.default_rng(0)
    records = type("R", (), {
        "inputs": {"c": rng.normal(size=(n, d_c)).astype(np.float32),
                   "obs": rng.normal(size=(n, d_o)).astype(np.float32)},
        "meta": {"split": np.array(["train"] * 30 + ["test"] * 10)},
    })()
    real = combined_input(records, "c+obs")
    control = combined_input(records, "c_shuffled+obs")
    assert real.shape == control.shape == (n, d_c + d_o)
    # the control keeps the frame intact and only scrambles the state half
    assert np.array_equal(real[:, d_c:], control[:, d_c:])
    assert not np.array_equal(real[:, :d_c], control[:, :d_c])


def test_path_plus_spawn_determines_the_current_cell_and_is_flagged_as_a_control():
    """Displacements are relative, so path alone fixes position only up to an unknown origin. Adding the spawn makes
    the target exactly recoverable, which is a positive control for whether the probe can integrate - and it must be
    flagged, or it would be read as a baseline the state fails to beat."""
    import numpy as np

    from rlmt_repro.probing.episode_data import HISTORY_INPUTS, history_input
    from rlmt_repro.probing.episode_probes import contains_target

    traj = np.array([[7, 3], [7, 4], [8, 4], [8, 5]], dtype=np.int16)   # spawn (7,3), ends at (8,5)
    records = type("R", (), {
        "meta": {"episode": np.array([0]), "agent": np.array([1]), "age": np.array([3])},
        "trajectories": {(0, 1): traj}, "vitals": None, "inputs": {},
    })()
    records.__class__.__len__ = lambda self: 1

    assert "path32_spawn" in HISTORY_INPUTS
    x = history_input(records, "path32_spawn")
    spawn = x[0, -2:]
    assert list(spawn) == [7.0, 3.0]
    # the first displacement block is (position at age-1) - (position now) = (8,4) - (8,5)
    assert list(x[0, :2]) == [0.0, -1.0]
    # spawn + (- displacement to spawn) must give the current cell back
    to_spawn = x[0, (3 - 1) * 3:(3 - 1) * 3 + 2]   # blocks are [dr, dc, flag]; j = 3 steps back is the spawn
    assert list(spawn - to_spawn) == [8.0, 5.0]

    for target in ("position", "spawn_position", "spawn_offset"):
        assert contains_target(target, "path32_spawn"), target
        assert contains_target(target, "c+path32_spawn"), target
    assert not contains_target("position", "path32")     # the path alone is a genuine baseline


def test_pca_projection_is_fitted_on_the_training_split_only():
    """Fitting the projection on every row would let test rows shape their own features. The test set must not
    move when rows outside the training split change."""
    import numpy as np

    from rlmt_repro.probing.episode_data import projected_input

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 32)).astype(np.float32)
    split = np.array(["train"] * 200 + ["test"] * 100)
    rec = lambda arr: type("R", (), {"inputs": {"c": arr}, "meta": {"split": split}})()
    base = projected_input(rec(x), "c_pca8")

    moved = x.copy()
    moved[200:] += rng.normal(size=(100, 32)).astype(np.float32) * 5.0   # perturb only the test rows' values
    after = projected_input(rec(moved), "c_pca8")
    assert np.allclose(base[:200], after[:200], atol=1e-4), "training projections moved when test rows changed"


def test_random_projection_preserves_scale_and_is_reproducible():
    """rand is the unfitted comparison: the same matrix every call, scaled so distances survive in expectation."""
    import numpy as np

    from rlmt_repro.probing.episode_data import projected_input

    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 256)).astype(np.float32)
    rec = type("R", (), {"inputs": {"c": x}, "meta": {"split": np.array(["train"] * 500)}})()
    a = projected_input(rec, "c_rand64")
    b = projected_input(rec, "c_rand64")
    assert np.array_equal(a, b)
    ratio = np.linalg.norm(a, axis=1).mean() / np.linalg.norm(x, axis=1).mean()
    assert 0.8 < ratio < 1.25, f"scale not preserved: {ratio:.2f}"


def test_a_projected_state_joins_x_and_its_shuffled_control_permutes_the_projection_like_c_shuffled():
    """Width-matched contrast: a wide state projected to k dimensions, joined to X, against the same projection
    shuffled with the permutation that c_shuffled uses; unknown X or a malformed name refuse."""
    import numpy as np
    import pytest

    from rlmt_repro.probing.episode_data import (combined_input, is_combined, projected_input, shuffle_rows,
                                                 shuffled_state)

    n, d_c, d_o, k = 60, 16, 5, 4
    rng = np.random.default_rng(1)
    records = type("R", (), {
        "inputs": {"c": rng.normal(size=(n, d_c)).astype(np.float32),
                   "obs": rng.normal(size=(n, d_o)).astype(np.float32)},
        "meta": {"split": np.array(["train"] * 40 + ["validation"] * 10 + ["test"] * 10)},
    })()
    assert np.array_equal(shuffled_state(records), shuffle_rows(records.inputs["c"], records.meta["split"]))
    for kind in ("pca", "rand"):
        real = combined_input(records, f"c_{kind}{k}+obs")
        control = combined_input(records, f"c_{kind}{k}_shuffled+obs")
        projected = projected_input(records, f"c_{kind}{k}")
        assert real.shape == control.shape == (n, k + d_o)
        assert np.allclose(real[:, :k], projected) and np.array_equal(real[:, k:], control[:, k:])
        assert np.allclose(control[:, :k], shuffle_rows(projected, records.meta["split"]))
    assert is_combined("c_pca64+obs_hist8") and is_combined("c_rand64_shuffled+path2")
    assert not is_combined("c_pca64+tiles") and not is_combined("h_pca64+obs")
    with pytest.raises(ValueError):
        combined_input(records, "c_pca4+nothing")
