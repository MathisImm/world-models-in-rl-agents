"""A pooled ridge fit is dominated by the states where two labels agree, so it cannot say whether a separate code
lives in the minority where they differ. The stratified refit is the only thing that can."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "readout_overlap.py"
_spec = importlib.util.spec_from_file_location("readout_overlap", _path)
ro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ro)


def test_the_same_plane_scores_one_however_it_is_parameterised():
    a = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    b = a @ np.array([[0.6, -0.8], [0.8, 0.6]])          # same columns, rotated within the plane
    assert np.allclose(ro.principal_cosines(a, b), 1.0)


def test_orthogonal_planes_score_zero():
    a = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    b = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(ro.principal_cosines(a, b), 0.0, atol=1e-9)


def test_a_plane_sharing_one_direction_scores_one_and_zero():
    a = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    b = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    c = np.sort(ro.principal_cosines(a, b))[::-1]
    assert np.isclose(c[0], 1.0) and np.isclose(c[1], 0.0, atol=1e-9)


def test_the_steering_axes_use_the_state_metric_not_the_raw_weights():
    """Edits move along Sigma W, so two read-outs can share weights and still steer differently if Sigma stretches
    one direction far more than the other."""
    w = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    x = np.random.default_rng(0).normal(size=(500, 3)) * np.array([10.0, 1.0, 1.0])
    axes = ro.whitened_axes(w, x)
    assert axes.shape == (3, 2)
    assert abs(axes[0, 0]) > 10 * abs(axes[1, 1])        # the wide direction dominates the steering


def test_a_stratum_too_thin_to_fit_is_refused_rather_than_fitted_on_nothing():
    import pytest
    x = np.random.default_rng(1).normal(size=(300, 4))
    y = np.random.default_rng(2).normal(size=(300, 2))
    splits = {"train": np.arange(0, 200), "validation": np.arange(200, 250), "test": np.arange(250, 300)}
    keep = np.zeros(300, bool); keep[:20] = True
    with pytest.raises(SystemExit, match="too few states"):
        ro.fit_on(x, y, splits, keep)
