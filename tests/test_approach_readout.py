"""A read-out fitted on departures could be predicting "where the water is" or "where I came from". Splitting the
evaluation by whether the agent is closing on the cell is what tells those apart."""
import importlib.util
import pathlib
import types

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "approach_readout.py"
_spec = importlib.util.spec_from_file_location("approach_readout", _path)
ar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ar)


def _records(rows, cols, ages, tracks):
    meta = {"row": np.array(rows), "col": np.array(cols), "age": np.array(ages),
            "episode": np.zeros(len(rows), int), "agent": np.arange(len(rows)) + 1}
    return types.SimpleNamespace(meta=meta, trajectories={(0, i + 1): np.asarray(t) for i, t in enumerate(tracks)})


def test_closing_on_the_cell_counts_as_approaching():
    track = np.array([(r, 0) for r in range(20)])          # walking down the rows
    r = _records([10], [0], [10], [track])                 # now at row 10, eight steps ago at row 2
    closer, known = ar.approach_mask(r, np.array([[6.0, 0.0]]))   # cell at row 16: was 14 away, now 6
    assert known[0] and closer[0]


def test_walking_away_from_it_does_not():
    track = np.array([(r, 0) for r in range(20)])
    r = _records([10], [0], [10], [track])
    closer, known = ar.approach_mask(r, np.array([[-6.0, 0.0]]))  # cell behind at row 4
    assert known[0] and not closer[0]


def test_an_agent_younger_than_the_window_is_marked_unknown_not_departing():
    track = np.array([(r, 0) for r in range(20)])
    r = _records([3], [0], [3], [track])
    closer, known = ar.approach_mask(r, np.array([[6.0, 0.0]]))
    assert not known[0] and not closer[0]


def test_the_error_is_the_distance_between_predicted_and_true_cell():
    w = np.eye(2); b = np.zeros(2)
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    y = np.array([[0.0, 0.0], [0.0, 0.0]])
    assert np.allclose(ar.errors(w, b, x, y), [5.0, 0.0])


def test_a_read_out_that_only_knows_where_the_agent_came_from_fails_on_approach():
    """The signature the script looks for, built by hand: predictions that always point backwards."""
    track = np.array([(r, 0) for r in range(40)])
    n = 12
    rows = list(range(10, 10 + n))
    ages = rows
    ahead = np.array([[6.0, 0.0]] * n)                     # every cell is in front
    behind = np.array([[-6.0, 0.0]] * n)                   # a "came from" read-out would predict this
    r = _records(rows, [0] * n, ages, [track] * n)
    closer, known = ar.approach_mask(r, ahead)
    assert known.all() and closer.all()
    err = np.linalg.norm(behind - ahead, axis=1)
    assert np.allclose(err, 12.0)                          # maximally wrong exactly where the target is ahead
