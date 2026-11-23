"""A course that follows a rotated memory turns by the planted angle: away from a rotated past, toward a rotated place."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "rotation_follow.py"
_spec = importlib.util.spec_from_file_location("rotation_follow", _path)
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)


def rotated_events(planted_deg, toward):
    """Rotated events whose agents walk 8 steps straight along what the rotated memory says: toward the installed
    place (toward=True) or away from the installed past."""
    own = np.array([4.0, 2.0])
    rows = []
    for k, deg in enumerate(planted_deg):
        a = np.deg2rad(deg)
        installed = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ own
        go = installed if toward else -installed
        row = {"arm": "scramble", "need": "thirsty", "own_dr": own[0], "own_dc": own[1],
               "injected_dr": installed[0], "injected_dc": installed[1]}
        for j in range(1, 9):
            row[f"dr_{j}"], row[f"dc_{j}"] = go * j / 8
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("toward", [False, True])
def test_a_course_that_follows_the_memory_turns_by_the_planted_rotation(toward):
    planted = [10, 100, 200, 300]
    theta, turn, _ = rf.events(rotated_events(planted, toward), 8, toward)
    assert np.allclose(np.rad2deg(theta), planted)
    assert np.allclose(np.rad2deg(turn), planted)


def test_a_course_toward_the_true_place_reads_as_no_turn_only_in_toward_mode():
    d = rotated_events([90, 180], toward=True)
    for j in range(1, 9):   # every agent walks to the true place instead
        d[f"dr_{j}"], d[f"dc_{j}"] = d.own_dr * j / 8, d.own_dc * j / 8
    _, turn, _ = rf.events(d, 8, toward=True)
    assert np.allclose(turn, 0.0)
    _, turn, _ = rf.events(d, 8, toward=False)   # read as a path, the same course is a half turn
    assert np.allclose(np.rad2deg(turn), 180.0)
