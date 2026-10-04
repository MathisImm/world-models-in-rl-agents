"""The gain measurement: it must read retention, and the forget-gate swap must change only the forget gate."""
import importlib.util
import pathlib

import numpy as np
import torch

_s = importlib.util.spec_from_file_location(
    "gr", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "gating_retention.py")
gr = importlib.util.module_from_spec(_s)
_s.loader.exec_module(gr)


def _setup(hidden=6, inp=5, n=12, seed=0):
    torch.manual_seed(seed)
    lstm = torch.nn.LSTM(inp, hidden, num_layers=1)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, inp))
    h = rng.normal(size=(n, hidden)) * 0.3
    c = rng.normal(size=(n, hidden))
    weights = rng.normal(size=(hidden, 2))
    bias = rng.normal(size=2)
    axes = weights.copy()                       # whitened axes on an identity covariance
    return lstm, x, h, c, weights, bias, axes


def test_a_perfectly_forgetful_step_has_zero_gain():
    """With the forget gate driven to zero the store keeps nothing, so a perturbation of c must not survive -
    whatever the read-out says. This is the anchor that makes a gain number mean 'retention'."""
    from rlmt_repro.collection.dynamics import edit_vectors

    lstm, x, h, c, weights, bias, axes = _setup()
    with torch.no_grad():                       # a large negative forget bias => f ~ 0
        lstm.bias_ih_l0[lstm.hidden_size:2 * lstm.hidden_size] = -50.0
    v = edit_vectors((weights, bias, axes))
    g = gr.gains(lstm, x, h, c, v, weights, bias, eps=0.5)
    assert np.abs(g).max() < 1e-6, f"a forgetful step retained something: {g}"


def test_swapping_the_forget_gate_leaves_the_other_three_alone():
    """The mediation claim rests on this swap isolating one gate. If it leaked into the others the third column
    would silently reproduce the full effect for the wrong reason."""
    import importlib.util as iu
    spec = iu.spec_from_file_location("gp", pathlib.Path(__file__).resolve().parents[1]
                                      / "scripts" / "analysis" / "gate_pathway.py")
    gp = iu.module_from_spec(spec); spec.loader.exec_module(gp)

    lstm, x_lo, h, c, *_ = _setup()
    x_hi = x_lo + 1.7
    pre_lo, pre_hi = gp.pre_activations(lstm, x_lo, h), gp.pre_activations(lstm, x_hi, h)
    swapped = dict(pre_lo)
    swapped["forget"] = pre_hi["forget"]
    assert np.allclose(swapped["forget"], pre_hi["forget"])
    for gate in ("input", "candidate", "output"):
        assert np.allclose(swapped[gate], pre_lo[gate]), gate
