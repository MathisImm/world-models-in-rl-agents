"""The turn model behind turn_anticipation.py: a logistic fit that recovers its coefficients, and covariates that use
only what the agent has seen or done."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("nmmo")
_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "turn_anticipation.py"
_spec = importlib.util.spec_from_file_location("turn_anticipation", _path)
ta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ta)


def test_logistic_recovers_its_coefficients():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((20000, 2))
    y = (rng.random(20000) < 1 / (1 + np.exp(-(-1.0 + 2.0 * x[:, 0] - 0.5 * x[:, 1])))).astype(float)
    assert np.allclose(ta.logistic(x, y, l2=0.0), [-1.0, 2.0, -0.5], atol=0.08)


def test_step_covariates_on_a_straight_walk():
    traj = np.array([[5, 5 + t] for t in range(8)])               # east one cell per step from the main water
    vitals = np.tile([100, 80, 60], (8, 1))
    free = np.ones((20, 20), dtype=bool)
    row = ta.step_covariates(traj, vitals, 0, 6, np.array([5, 4]), np.array([[5, 3]]), np.array([[6, 11]]), free)
    assert row["distance"] == 7 and row["new_farthest"] == 1.0 and row["time_out"] == 6
    assert row["water"] == 60 and row["food"] == 80 and row["moved_last4"] == 4
    assert row["water_in_view"] == 0 and row["foliage_in_view"] == 1 and row["free_neighbours"] == 4
