"""Most intervention events are departures: the remembered cell is a place the agent has already left, so it sits
behind and momentum carries the agent further from it. On approach the cell is ahead, momentum predicts the agent
keeps going, and losing the goal is evidence against momentum rather than with it."""
import numpy as np

from rlmt_repro.collection.intervene import PATH_STEPS, InterventionRollout


def _rollout(require=True, margin=0.5):
    r = object.__new__(InterventionRollout)
    r.require_approach, r.approach_margin = require, margin
    return r


def _walk(start, step, n=PATH_STEPS[0] + 3):
    """Positions walking by `step` each tick; path[-1] is where the agent is now."""
    return [(start[0] + step[0] * i, start[1] + step[1] * i) for i in range(n)]


def test_walking_towards_the_cell_counts_as_approaching():
    r = _rollout()
    path = _walk((0, 0), (1, 0))                     # now at row 11, was at row 3 eight steps ago
    assert r._approaching((9.0, 0.0), path)          # cell at row 20: was 17 away, now 9


def test_walking_away_from_it_does_not():
    r = _rollout()
    path = _walk((0, 0), (1, 0))
    assert not r._approaching((-9.0, 0.0), path)     # cell behind: it has been getting further


def test_passing_a_cell_without_closing_on_it_is_not_an_approach():
    """Walking straight past it: nearest at the midpoint, and equally far at the start and the end of the window."""
    r = _rollout()
    path = [(0, c) for c in range(-4, 5)]            # now at (0, 4), eight steps ago at (0, -4)
    assert not r._approaching((9.0, -4.0), path)     # cell at (9, 0): 9.85 away then, 9.85 away now


def test_the_margin_stops_a_hair_of_closing_from_counting():
    path = [(0, c) for c in range(-4, 5)]
    offset = (9.0, -3.5)                             # closes by 0.41 tiles over the window
    assert _rollout(margin=0.0)._approaching(offset, path)
    assert not _rollout(margin=0.5)._approaching(offset, path)   # too little to call a homing trip


def test_without_the_flag_every_event_passes():
    assert _rollout(require=False)._approaching((-9.0, 0.0), _walk((0, 0), (1, 0)))


def test_an_agent_too_young_to_have_a_path_cannot_be_shown_to_approach():
    r = _rollout()
    assert not r._approaching((9.0, 0.0), [(0, 0)] * (PATH_STEPS[0] - 1))
    assert not r._approaching((9.0, 0.0), None)
