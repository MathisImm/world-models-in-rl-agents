import importlib.util
import pathlib

import numpy as np
import pytest
import torch

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "survival.py"
spec = importlib.util.spec_from_file_location("survival", _path)
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)


def _episode(path, deaths, ticks=100, bad=False, final=True):
    """deaths: one entry per agent, an int death tick or None for alive at the end (censored, with the final position
    stored when final)."""
    agents = {}
    for k, d in enumerate(deaths):
        n = (ticks + int(final)) if d is None else d
        if bad and k == 0:
            n += 1
        agents[k + 1] = {"death_tick": -1 if d is None else d, "censored": d is None,
                         "trajectory": torch.zeros(n, 2, dtype=torch.int16)}
    torch.save({"meta": {"episode": 1, "ticks": ticks}, "agents": agents}, path)


def test_kaplan_meier_without_censoring_is_the_empirical_survival():
    t, s = sv.kaplan_meier(np.array([10, 20, 30, 40]), np.array([False] * 4))
    assert list(t) == [10, 20, 30, 40] and np.allclose(s, [0.75, 0.5, 0.25, 0.0])


def test_censored_lives_stay_at_risk_until_they_leave():
    median, alive, _ = sv.summary(np.array([10, 20, 100, 100]), np.array([False, False, True, True]), [15, 50], 100)
    assert median == 20 and alive == pytest.approx([0.75, 0.5])


def test_pool_rows_reads_run_checkpoint_and_lives(tmp_path):
    pool = tmp_path / "mt2_test_s1_002000" / "pool"
    pool.mkdir(parents=True)
    _episode(pool / "episode_000000.pt", [10, 20, None])
    _episode(pool / "episode_000001.pt", [30, None, None])
    r = sv.pool_rows(str(pool), [8, 25], 20, np.random.default_rng(0))
    assert (r["run"], r["ckp"], r["episodes"], r["lives"]) == ("mt2_test_s1", 2000, 2, 6)
    assert r["censored_share"] == pytest.approx(0.5) and r["alive_8"] == 1.0 and r["alive_25"] == pytest.approx(4 / 6)
    assert r["median"] == 30            # three of six lives end by age 30


def test_trajectory_that_disagrees_with_its_death_stops(tmp_path):
    pool = tmp_path / "mt2_test_s1_002000" / "pool"
    pool.mkdir(parents=True)
    _episode(pool / "episode_000000.pt", [10, 20], bad=True)
    with pytest.raises(SystemExit, match="trajectory has 11 steps"):
        sv.pool_rows(str(pool), [8], 5, np.random.default_rng(0))


def test_pool_name_needs_the_update(tmp_path):
    pool = tmp_path / "mt2_test_s1" / "pool"
    pool.mkdir(parents=True)
    _episode(pool / "episode_000000.pt", [10])
    with pytest.raises(SystemExit, match="6-digit update"):
        sv.pool_rows(str(pool), [8], 5, np.random.default_rng(0))


def test_censored_life_lasts_the_episode_with_or_without_the_final_position(tmp_path):
    for final in (True, False):
        pool = tmp_path / f"mt2_test_s1_00200{int(final)}" / "pool"
        pool.mkdir(parents=True)
        _episode(pool / "episode_000000.pt", [None, 40], ticks=100, final=final)
        dur, cen = sv.lives(str(pool / "episode_000000.pt"))
        assert list(dur) == [100, 40] and list(cen) == [True, False]


def test_censored_trajectory_longer_than_the_episode_stops(tmp_path):
    p = tmp_path / "episode_000000.pt"
    torch.save({"meta": {"episode": 0, "ticks": 100},
                "agents": {1: {"death_tick": -1, "censored": True, "trajectory": torch.zeros(102, 2)}}}, p)
    with pytest.raises(SystemExit, match="102 positions"):
        sv.lives(str(p))
