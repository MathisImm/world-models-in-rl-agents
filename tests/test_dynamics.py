"""Linearised dynamics: gains of a real LSTM step recover what a hand-built step does with the state."""
import numpy as np
import torch

from rlmt_repro.collection import dynamics as dyn


def _memory_lstm(d, n_in, output_open=True):
    """An LSTM step that keeps c exactly (forget gate open, input gate shut) and shows it in h."""
    lstm = torch.nn.LSTM(n_in, d)
    with torch.no_grad():
        for p in lstm.parameters():
            p.zero_()
        bias = lstm.bias_ih_l0
        bias[0:d] = -30.0          # input gate shut
        bias[d:2 * d] = 30.0       # forget gate open
        bias[3 * d:] = 30.0 if output_open else -30.0
    return lstm


def _readouts(rng, d, names_dims):
    out = {}
    for name, k in names_dims.items():
        w = rng.normal(size=(d, k))
        out[name] = (w, rng.normal(size=k), w.copy())   # identity covariance: axes = W
    return out


def test_a_step_that_keeps_c_carries_c_perturbations_and_ignores_h_perturbations():
    rng = np.random.default_rng(0)
    d, n_in = 12, 5
    lstm = _memory_lstm(d, n_in)
    variables = ("position", "water")
    readouts_c = _readouts(rng, d, {"position": 2, "water": 1})
    readouts_h = _readouts(rng, d, {"position": 2, "water": 1})
    x, h_prev, c_prev = rng.normal(size=n_in), rng.normal(size=d) * 0.1, rng.normal(size=d) * 0.1
    gains, cross, base = dyn.step_gains(lstm, x, h_prev, c_prev, readouts_c, readouts_h, variables, eps=0.05)
    assert np.allclose(gains[("position", "c_only", "c")], np.eye(2), atol=1e-3)
    assert np.allclose(gains[("position", "h_only", "c")], 0, atol=1e-6)
    assert np.allclose(gains[("position", "both", "c")], np.eye(2), atol=1e-3)
    assert np.allclose(gains[("water", "c_only", "c")], [[1.0]], atol=1e-3)
    assert np.allclose(base["position"][0], c_prev @ readouts_c["position"][0] + readouts_c["position"][1], atol=1e-4)
    columns = dyn.gain_columns(variables, readouts_c)
    assert "gain_position_both_c_01" in columns and "gain_water_h_only_h_00" in columns


def test_a_step_that_overwrites_c_from_the_input_has_zero_gain():
    rng = np.random.default_rng(1)
    d, n_in = 10, 4
    lstm = torch.nn.LSTM(n_in, d)
    with torch.no_grad():
        for p in lstm.parameters():
            p.zero_()
        lstm.bias_ih_l0[0:d] = 30.0        # input gate open
        lstm.bias_ih_l0[d:2 * d] = -30.0   # forget gate shut
        lstm.weight_ih_l0[2 * d:3 * d] = torch.as_tensor(rng.normal(size=(d, n_in)), dtype=torch.float32)
    readouts_c = _readouts(rng, d, {"position": 2})
    readouts_h = _readouts(rng, d, {"position": 2})
    gains, _, _ = dyn.step_gains(lstm, rng.normal(size=n_in), rng.normal(size=d) * 0.1, rng.normal(size=d) * 0.1,
                                 readouts_c, readouts_h, ("position",), eps=0.05)
    assert np.allclose(gains[("position", "both", "c")], 0, atol=1e-4)


def test_edit_vectors_move_the_readout_by_one_unit_each():
    rng = np.random.default_rng(2)
    d = 9
    w = rng.normal(size=(d, 2))
    axes = rng.normal(size=(d, 2))
    vectors = dyn.edit_vectors((w, np.zeros(2), axes))
    assert np.allclose(vectors @ w, np.eye(2))
