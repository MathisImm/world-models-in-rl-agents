"""Drinking sites: which water an agent drank from, which it treats as home, and the probe targets built on them."""
from types import SimpleNamespace

import numpy as np
import pytest

from rlmt_repro.drink_sites import DrinkMemory, drinking_cells


def test_drinks_are_credited_to_edge_neighbours_once_per_bout_and_home_breaks_ties_by_the_latest_use():
    water = {(2, 5), (4, 5), (8, 5)}
    assert drinking_cells({(1, 1)}, (0, 0)) == []                    # a diagonal water cell is not drunk from
    assert drinking_cells(water, (3, 5)) == [(2, 5), (4, 5)]         # row-major
    memory = DrinkMemory()
    assert memory.home() is None and memory.last_site((0, 0)) is None
    memory.drink(3, (1, 5), water)
    memory.drink(4, (1, 5), water)                                   # the same bout
    assert memory.home() == ((2, 5), 1)
    memory.drink(20, (9, 5), water)
    assert memory.home() == ((8, 5), 1)                              # one bout each: the one used last
    memory.drink(50, (3, 5), water)                                  # next to two cells: both credited
    memory.drink(52, (3, 5), water)                                  # still the same bout (gap 2)
    assert memory.home() == ((2, 5), 2) and memory.bouts[(4, 5)][0] == 1
    assert memory.last_site((6, 5)) == (4, 5) and memory.last_site((0, 5)) == (2, 5)
    with pytest.raises(ValueError, match="without a water cell"):
        memory.drink(60, (0, 0), water)
    with pytest.raises(ValueError, match="age order"):
        memory.drink(52, (3, 5), water)


def _records(lives, tiles):
    """Records for (trajectory, water levels, record ages) lives on one map."""
    meta = {k: [] for k in ("episode", "agent", "age", "row", "col")}
    trajectories, vitals = {}, {}
    for agent, (traj, water, ages) in enumerate(lives, start=1):
        traj = np.asarray(traj)
        trajectories[(0, agent)] = traj
        vitals[(0, agent)] = np.stack([np.full(len(traj), 100), np.full(len(traj), 100), water], 1)
        for age in ages:
            for key, value in (("episode", 0), ("agent", agent), ("age", age), ("row", traj[age][0]),
                               ("col", traj[age][1])):
                meta[key].append(value)
    return SimpleNamespace(meta={k: np.asarray(v) for k, v in meta.items()}, trajectories=trajectories, vitals=vitals,
                           tiles=[tiles])


def test_drink_site_targets_follow_the_home_and_the_latest_drink():
    from rlmt_repro.probing.memory_probes import drink_site_targets

    tiles = np.full((12, 12), 2)
    tiles[2, 5] = tiles[9, 5] = 1
    traj = [(3, 5), (3, 5), (4, 5), (5, 5), (6, 5), (7, 5), (8, 5), (8, 5), (7, 5), (6, 5)]
    water = np.array([90, 85, 95, 90, 85, 80, 75, 70, 80, 75])      # drinks at age 2 (from (3, 5)) and 8 (from (8, 5))
    got = drink_site_targets(_records([(traj, water, [1, 5, 7, 9])], tiles))
    home, ok = got["home_water"]
    last, ok_last = got["last_drink_water"]
    assert ok.tolist() == [False, True, False, True] and ok_last.tolist() == ok.tolist()  # none yet / water in view
    assert home[1].tolist() == [-5.0, 0.0] and last[1].tolist() == [-5.0, 0.0]
    assert home[3].tolist() == [3.0, 0.0] and last[3].tolist() == [3.0, 0.0]            # tie on bouts: the latest
    assert got["home_bouts"].tolist() == [0, 1, 1, 1]

    bad = np.array([90, 85, 95, 90, 85, 99, 75, 70, 80, 75])        # a rise at age 5 with no water next to (5, 5)
    with pytest.raises(ValueError, match="without a water cell"):
        drink_site_targets(_records([(traj, bad, [9])], tiles))


def test_memory_probes_decode_the_drinking_sites_end_to_end(tmp_path, monkeypatch):
    import csv

    from test_memory_probes import write_collection

    from rlmt_repro.probing import memory_probes as mp

    d, config = write_collection(tmp_path, n_episodes=80, steps=12)

    def stand_in(records):  # the synthetic collection refills water at random, which the drinking rule rejects
        y, ok, _, _ = mp.nearest_targets(records, 1)
        return {"home_water": (y, ok), "last_drink_water": (y, ok), "home_bouts": ok.astype(np.int64)}

    monkeypatch.setattr(mp, "drink_site_targets", stand_in)
    out = tmp_path / "out"
    mp.main(["--episodes-dir", str(d), "--config-path", str(config), "--run-id", "synthetic", "--ckp", "1",
             "--record-set", "sampled", "--targets", "home_water,last_drink_water", "--inputs", "c,none",
             "--models", "ridge,mlp", "--patch-radius", "2", "--split-seed", "0", "--refits", "1", "--query-dim", "8", "--mlp-batch-size", "128",
             "--mlp-max-steps", "200", "--mlp-eval-every", "50", "--mlp-patience", "2", "--mlp-lrs", "1e-3",
             "--mlp-weight-decays", "0", "--device", "cpu", "--threads", "2", "--out-dir", str(out)])
    with open(out / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["target"] for r in rows} == {"home_water", "last_drink_water"}
    assert {r["input"] for r in rows} == {"c", "none"}


def test_nearest_available_foliage_skips_depleted_cells_and_flags_where_it_differs():
    from rlmt_repro.probing.memory_probes import available_foliage_targets

    tiles = np.full((14, 14), 2)
    tiles[6, 4] = tiles[6, 1] = tiles[2, 12] = 4                     # (2, 12) is never seen
    traj = np.array([(6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (6, 6), (6, 7), (6, 8)])
    events = np.array([(3, 6, 4, 1)], dtype=np.int32)               # (6, 4) eaten at tick 3, still depleted
    records = SimpleNamespace(
        meta={"episode": np.array([0, 0, 0]), "agent": np.array([1, 1, 1]), "age": np.array([2, 5, 7]),
              "row": np.array([6, 6, 6]), "col": np.array([3, 6, 8])},
        tiles=[tiles], trajectories={(0, 1): traj}, depletions=[events])
    offsets, ok, nearest_depleted = available_foliage_targets(records)
    assert ok.tolist() == [False, True, True]                        # at age 2 the foliage (6, 4) is in view
    assert offsets[1].tolist() == [0.0, -5.0] and offsets[2].tolist() == [0.0, -7.0]  # (6, 1), not the depleted (6, 4)
    assert nearest_depleted.tolist() == [False, True, True]


def test_eating_is_credited_to_the_tile_underfoot_not_a_neighbour():
    """NMMO's Food skill harvests the tile under the agent (Water harvests the four neighbours), so the meal memory
    looks at the cell itself: a neighbouring foliage cell does not explain a food rise, the one underfoot does."""
    foliage = {(5, 5)}
    assert drinking_cells(foliage, (5, 5), on_tile=True) == [(5, 5)]
    assert drinking_cells(foliage, (5, 4), on_tile=True) == []
    assert drinking_cells(foliage, (5, 4)) == [(5, 5)]           # the water rule would wrongly credit it
    meals = DrinkMemory(on_tile=True)
    meals.drink(3, (5, 5), foliage)
    assert meals.home() == ((5, 5), 1)
    with pytest.raises(ValueError, match="food rose at age 7 without a foliage cell under"):
        meals.drink(7, (5, 4), foliage)
