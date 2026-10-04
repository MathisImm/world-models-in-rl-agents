"""Two things every edit should have said about itself all along: what it did to the policy's action distribution,
and whether the state it produced is one the policy has ever seen."""
import numpy as np
import pytest
import torch

from rlmt_repro.collection.intervene import InterventionRollout, edit_geometry, mahalanobis


def _collector(cov, mean):
    c = object.__new__(InterventionRollout)
    c.state_cov, c.state_mean = cov, mean
    return c


def test_an_ordinary_write_along_one_axis_can_still_leave_the_state_unprecedented():
    """The point of the check: --max-whitened bounds the change, this bounds the result."""
    dim = 8
    cov = np.diag(np.r_[100.0, np.full(dim - 1, 1.0)])          # one wide direction, the rest narrow
    mean = np.zeros(dim)
    c = _collector(cov, mean)
    natural = np.r_[20.0, np.zeros(dim - 1)]                    # 2 sd along the wide axis: ordinary
    assert c._state_plausibility(natural) == pytest.approx(2.0)
    delta = np.r_[0.0, 3.0, np.zeros(dim - 2)]                  # 3 sd along a narrow one
    assert mahalanobis(delta, cov) == pytest.approx(3.0)        # the change alone looks modest
    assert c._state_plausibility(natural + delta) > 3.5         # the result is further out than either


def test_the_distance_is_measured_in_the_metric_the_edit_used():
    dim = 4
    c = _collector(np.eye(dim) * 4.0, np.zeros(dim))
    assert c._state_plausibility(np.r_[2.0, 0, 0, 0]) == pytest.approx(1.0)   # 2 units on sd 2


def test_without_state_statistics_it_reports_nothing_rather_than_guessing():
    assert np.isnan(_collector(None, None)._state_plausibility(np.zeros(3)))


def test_the_move_shift_is_total_variation_between_the_two_action_distributions():
    c = object.__new__(InterventionRollout)
    c._move_distribution = lambda h: np.array(h, dtype=np.float32)
    before = np.array([[0.5, 0.5, 0.0, 0.0, 0.0]])
    after = np.array([[0.1, 0.5, 0.4, 0.0, 0.0]])
    c._record_move_shift(before, after)
    assert c._move_shift["tv"][0] == pytest.approx(0.4)          # half the summed absolute difference
    c._record_move_shift(before, before)
    assert c._move_shift["tv"][0] == pytest.approx(0.0)


def test_an_h_edit_uses_h_geometry_for_the_body_experiment_too():
    """The 18 Sep fix covered edit and fade; body was added later and has to be in the same branch."""
    ro_c, stats_c = (np.ones((4, 1)), 0.0, np.ones((4, 1))), (np.eye(4), np.zeros(4))
    ro_h, stats_h = (np.full((4, 1), 2.0), 1.0, np.full((4, 1), 2.0)), (np.eye(4) * 9, np.ones(4))
    got_ro, got_stats = edit_geometry(ro_c, stats_c, ro_h, stats_h)
    assert got_ro is ro_h and got_stats is stats_h


def test_the_intent_shift_is_signed_and_in_tiles_per_step():
    """Total variation says something changed; only the projection says it changed the way the edit predicted."""
    from rlmt_repro.collection.intervene import MOVES, _project
    c = object.__new__(InterventionRollout)
    c._move_distribution = lambda h: np.array(h, dtype=np.float32)
    north, south = np.eye(5)[0], np.eye(5)[1]          # MOVES[0] is (-1, 0), MOVES[1] is (+1, 0)
    c._record_move_shift(south[None], north[None])     # the policy swings from south to north
    shift = c._move_shift["intent"][0]
    assert np.allclose(shift, [-2.0, 0.0])
    assert _project(shift, (-6.0, 0.0)) == pytest.approx(2.0)    # fully toward a cell to the north
    assert _project(shift, (6.0, 0.0)) == pytest.approx(-2.0)    # and away from one to the south
    assert _project(shift, (0.0, 6.0)) == pytest.approx(0.0)     # nothing along the perpendicular


def test_a_shift_with_no_direction_to_project_on_reports_nothing():
    from rlmt_repro.collection.intervene import _project
    assert _project(np.array([1.0, 1.0]), None) == ""
    assert _project(np.array([1.0, 1.0]), (0.0, 0.0)) == ""      # the agent is standing on the cell


def test_total_variation_and_the_projection_answer_different_questions():
    """A change orthogonal to the installed direction is real movement but no evidence for the edit."""
    from rlmt_repro.collection.intervene import _project
    c = object.__new__(InterventionRollout)
    c._move_distribution = lambda h: np.array(h, dtype=np.float32)
    c._record_move_shift(np.eye(5)[0][None], np.eye(5)[2][None])   # north -> east
    assert c._move_shift["tv"][0] == pytest.approx(1.0)            # the distribution moved entirely
    assert _project(c._move_shift["intent"][0], (-6.0, 0.0)) == pytest.approx(-1.0)
