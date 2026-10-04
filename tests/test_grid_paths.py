"""Distances the way an agent covers them: Manhattan for "nearest", the walk around obstacles for the detour."""
import numpy as np

from rlmt_repro.grid_paths import manhattan, target_geometry, walk_field, walk_to


def test_manhattan_and_euclid_pick_different_cells_and_we_take_manhattan():
    cells = np.array([[0, 3], [2, 2]])          # 3 moves vs 4 moves; but 3.0 vs 2.83 in a straight line
    position = (0, 0)
    assert np.argmin(((cells - position) ** 2).sum(1)) == 1
    nearest, count, gap, _ = target_geometry(cells, position, np.ones((5, 5), bool), adjacent=False)
    assert nearest == 0 and count == 2 and gap == 1 and manhattan(cells, position).tolist() == [3, 4]


def test_the_walk_goes_around_a_wall_and_water_is_used_from_a_neighbour():
    free = np.ones((5, 5), bool)
    free[1, 0:4] = False                        # a wall between row 0 and the rest, open at column 4
    field = walk_field(free, (0, 0))
    assert field[2, 0] == 2 + 4 + 4             # out along row 0, down at column 4, back along row 2
    assert field[1, 0] == -1                    # inside the wall
    water = np.ones((3, 3), bool); water[1, 1] = False
    assert walk_to(walk_field(water, (0, 0)), (1, 1), adjacent=True) == 1     # one move to a neighbour of the water
    _, _, _, detour = target_geometry(np.array([[2, 0]]), (0, 0), free, adjacent=False)
    assert detour == 10 - 2                     # 10 moves where Manhattan says 2
    _, count, gap, detour = target_geometry(np.array([[1, 1]]), (0, 0), water, adjacent=True)
    assert count == 1 and gap == -1 and detour == 0
