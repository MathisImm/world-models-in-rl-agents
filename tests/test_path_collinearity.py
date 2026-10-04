"""The remembered water is usually a place the agent has already left, so the offset to it points back along the
recent path - median cosine 0.98 on Structured Big. An edit along the water read-out's axes is then nearly an edit
along the path code's, and the blind arm cannot separate them: it controls for the writing, not for the variable."""
import numpy as np

from rlmt_repro.collection.intervene import PATH_STEPS, InterventionRollout


def _rollout(cap):
    r = object.__new__(InterventionRollout)
    r.max_path_collinearity = cap
    return r


def _path(direction, steps=PATH_STEPS[0] + 4, start=(50, 50)):
    """Positions walking in `direction`; path[-1] is where the agent is now."""
    d = np.asarray(direction, float)
    return [(start[0] + int(round(d[0] * i)), start[1] + int(round(d[1] * i))) for i in range(steps)]


def test_without_the_flag_nothing_is_filtered():
    r = _rollout(None)
    assert r._path_separable((6.0, 0.0), _path((1, 0)))          # even a perfectly collinear cell passes


def test_a_cell_behind_the_agent_is_rejected():
    """Walking north-ish, with the remembered cell straight back: this is the typical event, and it is unusable."""
    r = _rollout(0.5)
    path = _path((1, 0))                                          # moving in +row, so the past is at -row
    assert not r._path_separable((-6.0, 0.0), path)
    assert not r._path_separable((6.0, 0.0), path)                # and directly ahead is just as collinear


def test_a_cell_off_to_the_side_is_kept():
    r = _rollout(0.5)
    assert r._path_separable((0.0, 6.0), _path((1, 0)))           # perpendicular to the path: fully separable


def test_the_threshold_is_on_the_absolute_cosine():
    path = _path((1, 0))
    offset = (6.0, 6.0)                                           # 45 degrees, |cos| = 0.707
    assert _rollout(0.8)._path_separable(offset, path)
    assert not _rollout(0.6)._path_separable(offset, path)


def test_an_agent_too_young_to_have_a_path_is_refused_rather_than_assumed_separable():
    r = _rollout(0.5)
    assert not r._path_separable((0.0, 6.0), [(50, 50)] * (PATH_STEPS[0] - 1))
    assert not r._path_separable((0.0, 6.0), None)


def test_standing_still_or_standing_on_the_cell_gives_no_directions_to_compare():
    r = _rollout(0.5)
    assert not r._path_separable((0.0, 6.0), [(50, 50)] * (PATH_STEPS[0] + 4))   # never moved
    assert not r._path_separable((0.0, 0.0), _path((1, 0)))                      # on the cell
