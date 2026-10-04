"""fade_or_keep.py: distance bins scale with the window, and a trip is the home water out of view for 4+ steps."""
import importlib.util
import pathlib

import numpy as np

from rlmt_repro.probing.episode_data import Records

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "fade_or_keep.py"
_spec = importlib.util.spec_from_file_location("fade_or_keep", _path)
fk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fk)


def test_distance_bins_follow_the_window():
    assert fk.distance_bin(np.array([0, 2, 3, 5, 6, 8]), 8).tolist() == ["near", "near", "mid", "mid", "far", "far"]
    assert fk.distance_bin(np.array([4, 5, 10, 11]), 16).tolist() == ["near", "mid", "mid", "far"]


def test_a_trip_is_four_steps_out_of_view_of_the_home_water():
    tiles = np.zeros((20, 20), dtype=np.int16)
    tiles[5, 6] = 1
    traj = np.array([(5, 5), (5, 5), (5, 4), (5, 3), (5, 2), (5, 1), (5, 0), (5, 1), (5, 2)])
    water = np.array([50, 60, 60, 60, 60, 60, 60, 60, 60])          # drinks at age 1, next to (5, 6)
    vitals = np.stack([np.full(9, 100), np.full(9, 100), water], 1)
    meta = {"episode": np.zeros(4, int), "agent": np.ones(4, int), "age": np.array([0, 3, 6, 8]),
            "row": np.zeros(4), "col": np.zeros(4)}
    got = fk.trip_state(Records(meta, {}, [tiles], {(0, 1): traj}, {}, [None], {(0, 1): vitals}, None))
    assert got.tolist() == ["no_home", "home", "trip", "trip"]   # at age 3 the window still holds (5, 5), beside it
