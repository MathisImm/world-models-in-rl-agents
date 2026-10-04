"""spawn_vs_home.py: the home water is the one drunk from most by the record's age, measured from the spawn cell."""
import importlib.util
import pathlib

import numpy as np

from rlmt_repro.probing.episode_data import Records

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "spawn_vs_home.py"
_spec = importlib.util.spec_from_file_location("spawn_vs_home", _path)
svh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(svh)


def test_home_distance_counts_bouts_up_to_the_record_age_from_the_spawn_cell():
    tiles = np.zeros((20, 20), dtype=np.int16)
    tiles[5, 6] = tiles[5, 15] = 1                                   # two waters
    traj = np.array([(5, 4), (5, 5), (5, 5), (5, 5), (5, 10), (5, 14), (5, 14), (5, 14), (5, 14)])
    water = np.array([50, 50, 60, 70, 65, 60, 70, 80, 90])         # one bout at (5, 6), then one at (5, 15)
    vitals = np.stack([np.full(9, 100), np.full(9, 100), water], 1)
    meta = {"episode": np.array([0, 0, 0]), "agent": np.array([1, 1, 1]), "age": np.array([1, 3, 8]),
            "row": np.zeros(3), "col": np.zeros(3)}
    records = Records(meta, {}, [tiles], {(0, 1): traj}, {}, [None], {(0, 1): vitals}, None)
    got = svh.home_distance(records)
    assert got[0] == -1                                               # nothing drunk by age 1
    assert got[1] == 2                                                # home (5, 6), spawn (5, 4)
    assert got[2] == 11                                               # tie on bouts: the latest-used, (5, 15)
