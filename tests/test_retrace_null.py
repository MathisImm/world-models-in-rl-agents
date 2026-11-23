"""The two references the retrace number needs, on geometry small enough to check by hand."""
import importlib.util
import pathlib

import numpy as np

_s = importlib.util.spec_from_file_location(
    "rn", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "retrace_null.py")
rn = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rn)


def test_shortest_path_back_along_a_straight_outbound_leg_retraces_completely():
    """The point of the control: if the agent walked out in a straight line, the shortest way back IS that line,
    so a retrace share near 1.0 is what efficiency looks like and says nothing about following a stored trace."""
    free = np.ones((9, 9), bool)
    outbound = {(4, c) for c in range(2, 8)}           # walked east along row 4
    path = rn.bfs_back(free, (4, 7), (4, 2))           # home at the start of that line
    assert path is not None
    assert rn.share_on(path[1:], outbound) == 1.0
    assert len(path) - 1 == 4                          # reaches Chebyshev 1 of home, not home itself


def test_a_wall_forces_a_detour_so_the_optimal_return_stops_retracing():
    """When the direct line is blocked the shortest return leaves the outbound cells, which is the case that makes
    the comparison informative rather than tautological."""
    free = np.ones((9, 9), bool)
    free[4, 3:7] = False                                # wall across row 4
    outbound = {(4, c) for c in range(2, 8)}
    path = rn.bfs_back(free, (3, 7), (4, 2))
    assert path is not None
    assert rn.share_on(path[1:], outbound) < 0.5


def test_random_walks_stay_on_passable_cells_and_have_the_asked_for_length():
    free = np.ones((7, 7), bool)
    free[3, :] = False
    free[3, 0] = True
    rng = np.random.default_rng(0)
    w = rn.random_walk(free, (1, 1), 12, rng)
    assert len(w) == 12
    assert all(free[c] for c in w)
    assert all(0 <= c[0] < 7 and 0 <= c[1] < 7 for c in w)


def test_a_bearing_walk_spans_from_random_to_direct_as_the_bias_rises():
    """The point of the third reference: at bias 0 it is the unbiased walk, and as bias grows it approaches the
    greedy direct route. If it did not span that range it could not be calibrated to the agent's inefficiency."""
    import numpy as np

    free = np.ones((21, 21), bool)
    rng = np.random.default_rng(0)
    start, home = (2, 2), (18, 18)

    def mean_steps(bias):
        runs = [len(rn.goal_walk(free, start, home, bias, 200, rng)) for _ in range(40)]
        return float(np.mean(runs))

    direct = mean_steps(8.0)
    loose = mean_steps(0.5)
    aimless = mean_steps(0.0)
    assert direct < loose < aimless, (direct, loose, aimless)
    # moves are 4-connected, so the greedy route costs the Manhattan distance, not the Chebyshev one
    assert direct <= 2 * (abs(18 - 2) + abs(18 - 2)) / 2, "a strong bearing should approach the Manhattan route"


def test_calibration_picks_a_bias_that_reproduces_the_asked_for_length():
    import numpy as np

    free = np.ones((21, 21), bool)
    rng = np.random.default_rng(1)
    start, home = (4, 4), (14, 14)
    shortest = 10                                     # Chebyshev distance
    bias = rn.calibrate_bias(free, start, home, target_steps=shortest * 2, rng=rng)
    assert bias is not None
    lens = [len(rn.goal_walk(free, start, home, bias, 200, rng)) for _ in range(60)]
    got = np.mean([n for n in lens if n < 200])
    assert shortest <= got <= shortest * 4, got      # in the right ballpark, not the greedy route


def test_a_return_reaches_the_home_beside_it_not_diagonally():
    """The references end where a trip returns (behaviour.excursions, 22 Nov 2026): beside the home, not with it in
    view diagonally."""
    import importlib.util
    import pathlib

    import numpy as np

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "retrace_null.py"
    spec = importlib.util.spec_from_file_location("retrace_null_beside", path)
    rn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rn)
    assert rn.beside((5, 6), (4, 6)) and not rn.beside((5, 7), (4, 6)) and not rn.beside((4, 6), (4, 6))
    free = np.ones((12, 12), dtype=bool)
    free[4, 6] = False                                        # the home water
    path_back = rn.bfs_back(free, (9, 9), (4, 6))
    assert rn.beside(path_back[-1], (4, 6)) and len(path_back) - 1 == 7   # (9, 9) to (5, 6): 4 + 3 steps
