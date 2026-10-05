"""The two facts retention_replay.py rests on: replaying with the gate helpers reproduces PyTorch's LSTM from the zero
state, and the one-step gain along a read-out is exactly f . L, so a body effect on it is dF . L."""
import importlib.util
import pathlib

import numpy as np
import pytest
import torch

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "retention_replay.py"
_spec = importlib.util.spec_from_file_location("retention_replay", _path)
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)


def _lstm(inp=6, hidden=5, seed=0):
    torch.manual_seed(seed)
    return torch.nn.LSTM(inp, hidden, num_layers=1)


def test_replay_from_the_zero_state_matches_torch():
    lstm = _lstm()
    x = np.random.default_rng(0).standard_normal((4, 7, 6))
    hs, cs = rr.replay(lstm, x)
    with torch.no_grad():
        out, (h, c) = lstm(torch.as_tensor(x.transpose(1, 0, 2), dtype=torch.float32))
    assert np.allclose(hs[:, -1], h[0].numpy(), atol=1e-5) and np.allclose(cs[:, -1], c[0].numpy(), atol=1e-5)
    assert np.allclose(hs.transpose(1, 0, 2), out.numpy(), atol=1e-5)


def test_one_step_gain_is_the_forget_gate_dotted_with_the_loadings():
    lstm = _lstm()
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 1, 6))
    h0, c0 = rng.standard_normal((8, 5)) * 0.3, rng.standard_normal((8, 5))
    weights, bias = rng.standard_normal((5, 2)), rng.standard_normal(2)
    vectors = rng.standard_normal((2, 5))
    g = rr.gain(lstm, x, h0, c0, vectors, weights, bias, eps=0.5)
    f = 1 / (1 + np.exp(-rr.gp.pre_activations(lstm, x[:, 0], h0)["forget"]))
    assert np.allclose(g, f @ rr.loadings(weights, vectors))


def test_the_permutation_null_keeps_a_uniform_change_and_removes_an_aligned_one():
    rng = np.random.default_rng(2)
    load = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    uniform = np.full((50, 6), 0.1)
    null = rr.permutation_null(uniform, load, rng, 200)
    assert np.allclose(null, uniform.mean(0) @ load)                 # spreading it evenly: nothing to permute away
    aligned = np.zeros((50, 6)); aligned[:, 0] = 0.6
    null = rr.permutation_null(aligned, load, rng, 2000)
    assert (aligned.mean(0) @ load) - null.mean() > 0.4              # on the read-out's unit: most of it is alignment


def test_natural_retention_is_one_without_forgetting_and_zero_with_full_forgetting(monkeypatch):
    """A mean replacement survives a window of identity steps whole, and none of it survives a reset."""
    import numpy as np

    d = 4
    weights, bias = np.eye(d)[:, :2], np.zeros(2)
    vectors = np.eye(d)[:2]
    c0 = np.random.default_rng(0).standard_normal((5, d)) + 3.0
    h0 = np.zeros((5, d))
    keep = lambda lstm, x, h, c: (h, c)
    drop = lambda lstm, x, h, c: (h, np.zeros_like(c))
    for run, expected in ((keep, 1.0), (drop, 0.0)):
        monkeypatch.setattr(rr, "run_forward", run)
        share = rr.natural_retention(None, np.zeros((5, 3, 1)), h0, c0, vectors, weights, bias, np.zeros(2))
        assert np.allclose(share, expected)


def test_fixed_levels_parse_both_variables_and_refuse_anything_else():
    assert rr.parse_levels("water=36,96;food=36,69") == {"water": (36.0, 96.0), "food": (36.0, 69.0)}
    for bad in ("water=36,96", "water=96,36;food=36,69", "water=36,96;food=36,69;hp=1,2"):
        with pytest.raises(SystemExit):
            rr.parse_levels(bad)
