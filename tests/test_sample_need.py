"""The design effect must track real clustering, and the analytic SE must match what subsampling measures."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "sample_need.py"
_spec = importlib.util.spec_from_file_location("sample_need", _path)
sn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sn)


def test_icc_recovers_the_intra_episode_correlation():
    rng = np.random.default_rng(0)
    episodes = np.repeat(np.arange(400), 10)
    independent = rng.normal(size=len(episodes))
    assert sn.icc(independent, episodes)[0] < 0.03
    shared = rng.normal(size=400)[episodes] + rng.normal(size=len(episodes))   # rho = 0.5 by construction
    rho, m = sn.icc(shared, episodes)
    assert abs(rho - 0.5) < 0.06 and m == 10


def test_analytic_se_matches_the_subsampled_spread_under_clustering():
    rng = np.random.default_rng(1)
    n_ep, per = 600, 6
    episodes = np.repeat(np.arange(n_ep), per)
    arm = np.tile([True, False, True, False, True, False], n_ep)
    y = 0.7 * rng.normal(size=n_ep)[episodes] + rng.normal(size=len(episodes)) + 0.1 * arm
    a = sn.analytic(y, episodes, arm, ~arm)
    assert a["design_effect"] > 1.5                                   # clustering is present and described
    sd, _ = sn.measured_se(y, episodes, arm, ~arm, 1.0, rng, repeats=400)
    assert 0.8 < sd / a["se_cluster"] < 1.25                           # arms share episodes: the sandwich SE holds
    naive = np.sqrt(y[arm].var() * a["design_effect"] / arm.sum() + y[~arm].var() * a["design_effect"] / (~arm).sum())
    assert naive > 1.3 * a["se_cluster"]                               # while the independent-arms formula overstates it


def test_cluster_se_matches_the_bootstrap_when_arms_are_in_separate_episodes():
    rng = np.random.default_rng(2)
    episodes = np.repeat(np.arange(800), 5)
    arm = np.repeat(rng.random(800) < 0.5, 5)                          # a whole episode is one arm
    y = 0.8 * rng.normal(size=800)[episodes] + rng.normal(size=len(episodes))
    se = sn.cluster_se(y, episodes, arm, ~arm)
    sd, _ = sn.measured_se(y, episodes, arm, ~arm, 1.0, rng, repeats=400)
    assert 0.8 < sd / se < 1.25
