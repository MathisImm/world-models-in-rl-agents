"""Agents that sit where water and food are together must show up as longer remaining life, and agents that merely
sit at a resource must not."""
import importlib.util
import pathlib

import numpy as np
import torch

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "oasis_value.py"
_spec = importlib.util.spec_from_file_location("oasis_value", _path)
ov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ov)

WATER, FOLIAGE = 1, 4


def _map():
    tiles = np.zeros((40, 40), dtype=np.int64)
    tiles[10, 10] = WATER
    tiles[10, 12] = FOLIAGE          # two apart: an oasis at radius 2
    tiles[30, 30] = WATER            # far from any foliage: a plain resource
    tiles[35, 5] = FOLIAGE
    return tiles


def test_oasis_and_plain_cells_are_separated_by_the_radius():
    oasis, plain = ov.resource_cells(_map(), radius=2)
    assert sorted(map(tuple, oasis)) == [(10, 10), (10, 12)]
    assert sorted(map(tuple, plain)) == [(30, 30), (35, 5)]
    tight, loose = ov.resource_cells(_map(), radius=1)
    assert len(tight) == 0 and len(loose) == 4        # at radius 1 the pair no longer counts


def _write(tmp_path, rng, n_episodes=30, oasis_pays=True):
    """Half the agents sit at the oasis, half at the plain water; oasis dwellers live longer when `oasis_pays`."""
    directory = tmp_path / "episodes"
    directory.mkdir()
    for episode in range(n_episodes):
        agents = {}
        for agent in range(10):
            at_oasis = agent % 2 == 0
            spot = (10, 11) if at_oasis else (30, 31)
            death = 200 + (120 if at_oasis and oasis_pays else 0) + int(rng.integers(0, 30))
            track = np.tile(np.array(spot), (death, 1))
            agents[agent + 1] = {"death_tick": death, "censored": False,
                                 "trajectory": torch.as_tensor(track), "vitals": torch.zeros(death, 3)}
        agents[11] = {"death_tick": None, "censored": True,          # alive at the end: must be dropped
                      "trajectory": torch.as_tensor(np.tile(np.array([10, 11]), (400, 1))),
                      "vitals": torch.zeros(400, 3)}
        torch.save({"meta": {"episode": episode}, "tiles": torch.as_tensor(_map()), "agents": agents},
                   directory / f"episode_{episode:06d}.pt")
    return directory


def test_the_landmark_design_finds_the_oasis_advantage_and_the_control_stays_flat(tmp_path):
    rng = np.random.default_rng(0)
    directory = _write(tmp_path, rng)
    frame = ov.lives(directory, radius=2, landmark=60, window=40)
    assert len(frame) == 300                                     # the censored agent of each episode is dropped
    rows = {r["metric"]: r for r in ov.summarise(frame, "test", np.random.default_rng(1))}
    oasis = rows["ticks of life per unit oasis_share"]
    plain = rows["ticks of life per unit plain_share"]
    assert oasis["ci_low"] > 80                                  # sitting at an oasis buys life
    assert plain["ci_high"] < -80                                # sitting at a plain resource does not
    assert rows["remaining life, oasis-share quartile 4"]["value"] > \
           rows["remaining life, oasis-share quartile 1"]["value"] + 50


def test_no_advantage_when_the_oasis_pays_nothing(tmp_path):
    rng = np.random.default_rng(2)
    directory = _write(tmp_path, rng, oasis_pays=False)
    frame = ov.lives(directory, radius=2, landmark=60, window=40)
    rows = {r["metric"]: r for r in ov.summarise(frame, "test", np.random.default_rng(3))}
    oasis = rows["ticks of life per unit oasis_share"]
    assert oasis["ci_low"] < 0 < oasis["ci_high"]
