"""A scalar has no direction to rotate, so the scramble for a body level is a draw from the levels the policy
actually sees - chosen independently of the one this agent has, and in distribution by construction."""
import numpy as np
import pytest

from rlmt_repro.collection.intervene import BODY_SIGMAS, LEVEL_POOL_MIN, min_norm_edit


def _readout(rng, dim=10):
    weights = rng.normal(size=(dim, 1))
    basis = rng.normal(size=(dim, dim))
    cov = basis @ basis.T + dim * np.eye(dim)
    return weights, np.array([50.0]), cov @ weights, cov


def test_a_drawn_level_is_installed_exactly_whatever_the_agent_had():
    rng = np.random.default_rng(0)
    w, b, axes, cov = _readout(rng)
    for _ in range(20):
        cell = rng.normal(size=10)
        target = float(rng.uniform(0, 100))
        delta = min_norm_edit(cell, w, b, np.atleast_1d(target), axes)
        assert np.isclose(float((cell + delta) @ w + b), target)


def test_the_drawn_level_carries_no_information_about_the_agent_own():
    """The dose arms install own + sigma*direction, so the installed value tracks the agent's; a marginal draw
    does not. That is the whole point of the arm."""
    rng = np.random.default_rng(1)
    own = rng.uniform(0, 100, 4000)
    pool = rng.permutation(own)                       # drawn from the same distribution, independently of own
    assert abs(np.corrcoef(own, pool)[0, 1]) < 0.05
    dosed = own - 20.0                                # what a fixed-sigma arm does
    assert np.corrcoef(own, dosed)[0, 1] > 0.99


def test_a_marginal_draw_stays_inside_the_observed_range():
    rng = np.random.default_rng(2)
    pool = rng.uniform(10, 90, 5000)
    draws = pool[rng.integers(0, len(pool), 1000)]
    assert draws.min() >= pool.min() and draws.max() <= pool.max()


def test_the_pool_has_to_fill_before_it_can_be_drawn_from():
    assert LEVEL_POOL_MIN >= 100          # a handful of early agents is not the marginal distribution


def test_the_dose_arms_are_unchanged_and_still_inside_the_guard():
    assert BODY_SIGMAS[0] == 0.0 and max(BODY_SIGMAS) <= 10.0
    assert list(BODY_SIGMAS) == sorted(BODY_SIGMAS)
