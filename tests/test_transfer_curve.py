"""The transfer-curve fit must recover a directional read-out and tell it apart from randomisation."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "transfer_curve.py"
_spec = importlib.util.spec_from_file_location("transfer_curve", _path)
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)


def _angles(rng, n):
    return np.cos(np.radians(rng.uniform(0, 180, n)))


def test_a_directional_read_out_is_recovered_and_preferred_over_a_step():
    rng = np.random.default_rng(0)
    cos_theta = _angles(rng, 4000)
    c0, alpha = -0.45, 0.6
    y = c0 - alpha * c0 * (1 - cos_theta) + 0.3 * rng.normal(size=4000)
    got_c0, slope, got_alpha, delta = tc.fit(1 - cos_theta, cos_theta, y)
    assert abs(got_c0 - c0) < 0.03 and abs(got_alpha - alpha) < 0.08
    assert delta > 0                                             # the step model fits worse


def test_randomisation_is_preferred_when_the_effect_is_a_step():
    rng = np.random.default_rng(1)
    cos_theta = _angles(rng, 4000)
    y = np.where(cos_theta >= 0.5, -0.45, 0.0) + 0.3 * rng.normal(size=4000)
    *_, delta = tc.fit(1 - cos_theta, cos_theta, y)
    assert delta < 0                                             # the linear model fits worse
