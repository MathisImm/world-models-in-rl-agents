"""The reference has to be directed, or every straight policy looks like it is avoiding its own trail."""
import importlib.util
import pathlib

import numpy as np

_s = importlib.util.spec_from_file_location(
    "oa", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "outbound_avoidance.py")
oa = importlib.util.module_from_spec(_s)
_s.loader.exec_module(oa)


def test_revisit_and_straightness_on_paths_checked_by_hand():
    straight = [(0, 1), (0, 2), (0, 3)]
    assert oa.revisit_rate(straight) == 0.0
    assert oa.straightness(straight, (0, 0)) == 1.0

    back_and_forth = [(0, 1), (0, 0), (0, 1), (0, 0)]
    assert oa.revisit_rate(back_and_forth) == 0.5          # the third and fourth steps repeat cells
    assert oa.straightness(back_and_forth, (0, 0)) == 0.0  # ends where it began


def test_a_straight_walk_revisits_nothing_without_avoiding_anything():
    """This is the confound the calibration exists for: high persistence gives a revisit rate near zero from
    momentum alone, so an uncalibrated comparison would read any directed policy as avoidant."""
    free = np.ones((41, 41), bool)
    rng = np.random.default_rng(0)
    straightish = [oa.revisit_rate(oa.persistent_walk(free, (20, 20), (0, 1), 5.0, 20, rng)) for _ in range(30)]
    diffusive = [oa.revisit_rate(oa.persistent_walk(free, (20, 20), (0, 1), 0.0, 20, rng)) for _ in range(30)]
    assert np.mean(straightish) < 0.05
    assert np.mean(diffusive) > np.mean(straightish) + 0.1


def test_calibration_matches_the_walk_to_a_target_straightness():
    free = np.ones((41, 41), bool)
    rng = np.random.default_rng(1)
    for target in (0.3, 0.8):
        p = oa.calibrate(free, (20, 20), (0, 1), target, 20, rng)
        assert p is not None
        got = np.mean([oa.straightness(oa.persistent_walk(free, (20, 20), (0, 1), p, 20, rng), (20, 20))
                       for _ in range(40)])
        assert abs(got - target) < 0.3, (target, got)
