"""Long-lived and search-straightness analyses: the fitting pieces and the per-life measures."""
import importlib.util
import pathlib
from types import SimpleNamespace

import numpy as np


def _load(name):
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_logistic_fit_recovers_a_planted_slope_and_straightness_scores_a_straight_walk_one():
    ll = _load("long_lived")
    rng = np.random.default_rng(0)
    z = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(0.3 + 0.8 * z)))).astype(float)
    w = ll.logit_fit(np.column_stack([np.ones_like(z), z]), y)
    assert abs(w[1] - 0.8) < 0.06
    straight = np.array([(0, k) for k in range(40)])
    assert ll.straightness(straight, 0, 39) == 1.0
    back_and_forth = np.array([(0, k % 2) for k in range(40)])
    assert ll.straightness(back_and_forth, 0, 39) == 0.0
    assert np.isnan(ll.straightness(straight, 0, 10))


def test_search_life_table_splits_before_and_after_the_first_drink():
    ss = _load("search_straightness")
    tiles = np.full((10, 60), 2)
    traj = np.array([(5, k) for k in range(30)] + [(5, 29 - (k % 2)) for k in range(1, 31)])  # straight, then pacing
    water = np.full(len(traj), 50)
    water[30:] = 90                                                                             # drinks at age 30
    records = SimpleNamespace(trajectories={(0, 1): traj},
                              vitals={(0, 1): np.stack([np.full(len(traj), 100), np.full(len(traj), 100), water], 1)},
                              tiles=[tiles])
    df = ss.life_table(records, "toy")
    row = df.iloc[0]
    assert row.first_drink == 30 and row.straight_pre == 1.0 and row.straight_post == 0.0
    assert row.stay_pre == 0.0
