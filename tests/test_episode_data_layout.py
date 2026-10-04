"""The observation layout is derived from its size, so runs with more observed entities (Original Hard) load."""
from types import SimpleNamespace

import numpy as np
import pytest

from rlmt_repro.probing.episode_data import body_targets, obs_layout, own_entity_row


def _obs(n_rows, agent, own_row, vitals, other_first=True):
    own_id, row0, _ = obs_layout(20 + 16 * n_rows)
    o = np.zeros(20 + 16 * n_rows, dtype=np.float32)
    o[own_id] = agent
    if other_first and own_row > 0:
        o[row0] = agent + 5                                    # another agent occupies the first entity row
    start = row0 + 15 * own_row
    o[start] = agent
    o[start + 6:start + 9] = vitals
    return o


@pytest.mark.parametrize("n_rows", [10, 20])
def test_body_labels_come_from_the_own_row_in_either_layout(n_rows):
    obs = np.stack([_obs(n_rows, 3, 0, (100, 90, 40)), _obs(n_rows, 7, 1, (80, 55, 12))])
    agents = np.array([3, 7])
    assert own_entity_row(obs, agents).tolist() == [0, 1]
    records = SimpleNamespace(inputs={"obs": obs}, meta={"agent": agents}, vitals=None)
    assert body_targets(records, "water").tolist() == [40, 12]
    assert body_targets(records, "hp").tolist() == [100, 80]


def test_layouts_match_the_recorded_runs_and_reject_anything_else():
    assert obs_layout(180) == (19, 21, 10)                     # player_n_obs 10: every published and pilot run
    assert obs_layout(340) == (29, 31, 20)                     # player_n_obs 20: Original Hard, checked on its data
    with pytest.raises(ValueError):
        obs_layout(181)
