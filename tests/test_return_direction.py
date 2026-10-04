"""Stage 0 of the main-water return design: the helpers that the separation and identity checks rest on."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("nmmo")
_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "return_direction.py"
_spec = importlib.util.spec_from_file_location("return_direction", _path)
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)


def test_weighted_auc_matches_brute_force_with_ties_and_weights():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 60).astype(float)
    y = rng.integers(0, 2, 60)
    w = rng.integers(0, 3, 60).astype(float)
    num = sum(w[i] * w[j] * ((s[i] > s[j]) + 0.5 * (s[i] == s[j])) for i in range(60) for j in range(60)
              if y[i] == 1 and y[j] == 0)
    den = w[y == 1].sum() * w[y == 0].sum()
    assert np.isclose(rd.weighted_auc(s, y, w), num / den)


def test_matched_difference_removes_a_confound_that_differs_between_cells():
    """Inbound states sit mostly in a cell with a high mean; within cells the legs differ by +1 on axis 0 only."""
    rng = np.random.default_rng(1)
    rows, legs, cells = [], [], []
    for cell, share_in, level in ((0, 0.8, 5.0), (1, 0.2, -5.0)):
        for _ in range(400):
            leg = int(rng.random() < share_in)
            rows.append(np.array([level + leg, level]) + 0.1 * rng.standard_normal(2))
            legs.append(leg)
            cells.append(cell)
    v = rd.matched_difference(np.array(rows), np.array(legs), cells)
    assert np.allclose(v, [1.0, 0.0], atol=0.05)


def test_project_out_and_whitened_share():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((6, 6))
    cov = a @ a.T + 6 * np.eye(6)
    axes = rng.standard_normal((6, 2))
    v = rng.standard_normal(6)
    rest = rd.project_out(v, axes, cov)
    assert np.allclose(axes.T @ np.linalg.solve(cov, rest), 0.0, atol=1e-9)
    assert np.isclose(rd.whitened_share(axes @ np.array([1.0, -2.0]), axes, cov), 1.0)
    assert np.isclose(rd.whitened_share(rest, axes, cov), 0.0, atol=1e-9)
    assert 0.0 <= rd.whitened_share(v, axes, cov) <= 1.0


def test_partial_correlation_separates_two_clocks():
    rng = np.random.default_rng(3)
    since = rng.uniform(0, 20, 2000)
    to_apex = since - rng.uniform(5, 25, 2000)
    score = to_apex + 0.1 * rng.standard_normal(2000)
    assert rd.partial_r(score, to_apex, since) > 0.9 and abs(rd.partial_r(score, since, to_apex)) < 0.1
