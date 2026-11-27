"""The gate decomposition of the body pathway: it is only meaningful if the hand-written cell is torch's cell."""
import importlib.util
import pathlib

import numpy as np
import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "gate_pathway", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "gate_pathway.py")
gp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gp)


def test_the_hand_written_cell_is_torchs_cell():
    """Every per-gate number is a difference of two runs of this cell, so a wrong gate order would silently
    attribute the effect to the neighbouring gate rather than fail."""
    torch.manual_seed(0)
    lstm = torch.nn.LSTM(7, 5, num_layers=1)
    rng = np.random.default_rng(0)
    x, h, c = (rng.normal(size=(11, 7)), rng.normal(size=(11, 5)) * 0.3, rng.normal(size=(11, 5)))
    with torch.no_grad():
        _, (h_ref, c_ref) = lstm(torch.as_tensor(x[None], dtype=torch.float32),
                                 (torch.as_tensor(h[None], dtype=torch.float32),
                                  torch.as_tensor(c[None], dtype=torch.float32)))
    mine_h, mine_c = gp.cell(gp.pre_activations(lstm, x, h), c)
    assert np.abs(mine_h - h_ref[0].double().numpy()).max() < 1e-5
    assert np.abs(mine_c - c_ref[0].double().numpy()).max() < 1e-5


def test_the_move_subspace_drops_the_direction_a_softmax_cannot_see():
    """Adding a constant to all five logits changes nothing, so the head's row space is rank 4, not 5."""
    rng = np.random.default_rng(0)
    basis = gp.move_subspace(rng.normal(size=(5, 16)))
    assert basis.shape == (16, 4)


def test_the_contrast_is_written_into_the_agents_own_entity_row():
    """The agent's own row is not always the first - another agent in view can come first - and writing into the
    wrong row would measure a neighbour's thirst."""
    n = 3
    dim = 20 + 16 * n
    own_id, row0, n_rows = gp.obs_layout(dim)
    obs = np.zeros((2, dim), dtype=np.float32)
    agents = np.array([41, 41])
    for k, own_row in enumerate((2, 0)):                       # the own row differs between the two records
        obs[k, own_id] = 41
        for r in range(n_rows):
            obs[k, row0 + gp.ENTITY_STRIDE * r] = 41 if r == own_row else 99 + r
    lo, hi, values = gp.body_contrast(obs, agents, "water", 5.0, 90.0)
    assert list(values) == [0.0, 0.0]
    assert lo[0, row0 + gp.ENTITY_STRIDE * 2 + gp.BODY_OFFSETS["water"]] == 5.0
    assert hi[1, row0 + gp.ENTITY_STRIDE * 0 + gp.BODY_OFFSETS["water"]] == 90.0
    assert hi[0, row0 + gp.ENTITY_STRIDE * 0 + gp.BODY_OFFSETS["water"]] == 0.0   # the neighbour is untouched


def test_the_per_unit_change_is_the_rms_over_units_in_each_units_sd():
    import numpy as np
    pre = {"input": np.array([[0.0, 0.0], [2.0, 4.0]])}   # sd per unit: 1 and 2
    sd = gp.unit_sd(pre)
    assert np.allclose(sd["input"], [1.0, 2.0])
    delta = np.array([[1.0, 2.0], [3.0, 0.0]])            # in sd units: (1, 1) and (3, 0)
    assert gp.per_unit_change(delta, sd["input"]) == pytest.approx((1.0 + np.sqrt(4.5)) / 2)


def test_a_unit_that_does_not_vary_stops_the_run():
    import numpy as np
    with pytest.raises(SystemExit, match="do not vary"):
        gp.unit_sd({"output": np.array([[1.0, 0.0], [1.0, 2.0]])})
