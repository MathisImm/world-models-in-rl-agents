"""The body edit chooses the dose and measures the level, which is the inverse of the attempt that went void:
that one demanded an absolute level and paid 18 to 358 sigma for it, so behaviour ranked by dose, not by need."""
import numpy as np
import pytest

from rlmt_repro.collection.intervene import BODY_SIGMAS, mahalanobis, min_norm_edit, subspace_edit


def _readout(rng, dim=12):
    """A one-dimensional level read-out and an anisotropic state covariance, as the real ones are."""
    weights = rng.normal(size=(dim, 1))
    basis = rng.normal(size=(dim, dim))
    cov = basis @ basis.T + dim * np.eye(dim)
    axes = cov @ weights                       # the whitened steering axes the edits actually use
    return weights, np.array([50.0]), axes, cov


def _dose(cell, weights, bias, axes, cov, sigma, direction=-1.0):
    """What _apply_body does for one event: price one unit of level, then scale to the dose."""
    decoded = np.atleast_1d(cell @ weights + bias)
    unit = min_norm_edit(cell, weights, bias, decoded + direction, axes)
    return unit * (sigma / mahalanobis(unit, cov))


def test_the_written_dose_is_the_sigma_that_was_asked_for():
    rng = np.random.default_rng(0)
    weights, bias, axes, cov = _readout(rng)
    cell = rng.normal(size=12)
    for sigma in (1.0, 2.0, 4.0):
        delta = _dose(cell, weights, bias, axes, cov, sigma)
        assert np.isclose(mahalanobis(delta, cov), sigma)


def test_the_level_change_is_an_outcome_and_grows_with_the_dose():
    rng = np.random.default_rng(1)
    weights, bias, axes, cov = _readout(rng)
    cell = rng.normal(size=12)
    before = float(cell @ weights + bias)
    moved = [float((cell + _dose(cell, weights, bias, axes, cov, s)) @ weights + bias) - before
             for s in (1.0, 2.0, 4.0)]
    assert moved[0] < 0 and moved == sorted(moved, reverse=True)     # downward, and monotone in the dose
    assert np.isclose(moved[2], 4 * moved[0])                        # linear, because the constraint is linear


def test_the_direction_flips_with_its_sign():
    rng = np.random.default_rng(2)
    weights, bias, axes, cov = _readout(rng)
    cell = rng.normal(size=12)
    down = _dose(cell, weights, bias, axes, cov, 2.0, direction=-1.0) @ weights
    up = _dose(cell, weights, bias, axes, cov, 2.0, direction=+1.0) @ weights
    assert float(down) < 0 < float(up)


def test_the_blind_arm_pays_the_largest_dose_and_moves_the_level_by_nothing():
    rng = np.random.default_rng(3)
    weights, bias, axes, cov = _readout(rng)
    cell = rng.normal(size=12)
    full = _dose(cell, weights, bias, axes, cov, 4.0)
    blind = subspace_edit(full, weights, cov, np.random.default_rng(4), np.linalg.cholesky(cov))
    assert np.isclose(mahalanobis(blind, cov), mahalanobis(full, cov))     # same dose
    assert abs(float(blind @ weights)) < 1e-8                              # and no level change at all


def test_every_dose_stays_under_the_guard_that_the_void_run_broke():
    assert max(BODY_SIGMAS) <= 10.0 and BODY_SIGMAS[0] == 0.0
    assert list(BODY_SIGMAS) == sorted(BODY_SIGMAS)
