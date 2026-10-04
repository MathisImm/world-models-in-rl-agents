"""The observation carries no absolute position, so "position" can only be spawn + integrated displacement. These
two targets split it: spawn_offset is the dead reckoning alone, spawn_position the map anchor alone."""
import numpy as np

from rlmt_repro.probing.episode_data import Records
from rlmt_repro.probing.episode_probes import TARGETS, contains_target, spawn_relative_targets

MAP_SIZE, MAP_CENTER = 64, 40          # playable bounds are then [12, 52]


def _records(rows, cols, spawns, agents=None):
    """One record per row; `agents` groups them into lives, whose first trajectory cell is the spawn."""
    n = len(rows)
    agents = np.arange(n) + 1 if agents is None else np.asarray(agents)
    meta = {"row": np.array(rows), "col": np.array(cols),
            "episode": np.zeros(n, int), "agent": agents, "age": np.full(n, 5)}
    trajectories = {(0, int(a)): np.array([spawns[i], spawns[i]], dtype=np.int16)
                    for i, a in enumerate(agents)}
    return Records(meta, {}, [], trajectories, {}, [])


def test_spawn_offset_is_the_homing_vector_and_is_shifted_into_class_indices():
    r = _records([20, 30], [25, 25], [(20, 25), (20, 25)])
    y, n_classes = spawn_relative_targets(r, "spawn_offset", MAP_SIZE, MAP_CENTER)
    assert n_classes == 2 * MAP_CENTER + 1                 # offsets run both ways, so twice the classes
    assert list(y[0]) == [MAP_CENTER, MAP_CENTER]          # standing on the spawn is offset zero
    assert y[1][0] == MAP_CENTER - 10                      # ten rows south of spawn


def test_spawn_position_is_constant_within_a_life_and_in_playable_coordinates():
    r = _records([20, 40], [25, 45], [(20, 25), (20, 25)], agents=[1, 1])
    y, n_classes = spawn_relative_targets(r, "spawn_position", MAP_SIZE, MAP_CENTER)
    assert n_classes == MAP_CENTER + 1
    assert list(y[0]) == list(y[1]) == [20 - 12, 25 - 12]  # both records of the life carry the same spawn cell


def test_class_indices_stay_inside_the_range_the_probe_was_given():
    r = _records([12, 52], [12, 52], [(52, 52), (12, 12)])
    for target, expected in (("spawn_offset", 2 * MAP_CENTER + 1), ("spawn_position", MAP_CENTER + 1)):
        y, n_classes = spawn_relative_targets(r, target, MAP_SIZE, MAP_CENTER)
        assert y.min() >= 0 and y.max() < n_classes and n_classes == expected


def test_the_inputs_that_hand_over_the_current_cell_leak_all_three_targets():
    for target in ("position", "spawn_position", "spawn_offset"):
        assert contains_target(target, "agent_position") and contains_target(target, "view_position")
        assert not contains_target(target, "c") and not contains_target(target, "obs")


def test_the_new_targets_are_selectable():
    assert "spawn_offset" in TARGETS and "spawn_position" in TARGETS


def test_combined_inputs_with_body_levels_are_flagged():
    assert contains_target("water", "c+obs") and contains_target("food", "c_shuffled+obs_hist8")
    assert contains_target("water", "c+path32_vitals") and not contains_target("hp", "c+path32_vitals")
    assert not contains_target("water", "c+tile_obs") and not contains_target("water", "c")
