import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "trip_definition_check.py"
_spec = importlib.util.spec_from_file_location("trip_definition_check", _path)
tdc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tdc)


def _life(moves, start, drink_at):
    traj, water = [start], [50]
    for age, (dr, dc) in enumerate(moves, 1):
        traj.append((traj[-1][0] + dr, traj[-1][1] + dc))
        water.append(water[-1] + 10 if age in drink_at else water[-1] - 1)
    return np.array(traj), np.array([(100, 100, w) for w in water])


def test_a_drink_elsewhere_before_four_tiles_out_and_the_four_turns_are_found():
    tiles = np.full((40, 40), 2)
    tiles[2, 2] = tiles[5, 1] = 1                                       # the main water and one beside the way out
    moves = [(0, 0), (1, 0), (1, 0), (0, 0)] + [(1, 0)] * 10 + [(0, 1), (0, -1)] + [(-1, 0)] * 15
    traj, vit = _life(moves, (3, 2), {1, 4})                            # drinks at (2, 2), then at (5, 1) from (5, 2)
    rows = tdc.life_trips(traj, vit, tiles)                             # since excursions changed (22 Nov): no trip
    assert all(r["drink_before_away"] == 0 for r in rows)               # from (2, 2) at age 1; trips may start later
    assert not any((r["home_row"], r["home_col"], r["start"]) == (2, 2, 1) for r in rows)
    traj, vit = _life(moves, (3, 2), {1})
    rows = tdc.life_trips(traj, vit, tiles)
    assert len(rows) == 1 and rows[0]["drink_before_away"] == 0 and rows[0]["outcome"] == "returned"
    r = rows[0]
    assert r["apex"] == r["manh_last"]
    # farthest at (15, 2) (age 14), then (15, 3) (age 15: same Chebyshev 13, Manhattan 14), back at (15, 2) (age 16)
    assert (r["cheb_first"], r["cheb_last"], r["manh_first"], r["manh_last"]) == (14, 16, 15, 15)
