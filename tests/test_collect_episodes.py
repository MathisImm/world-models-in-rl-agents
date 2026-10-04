import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def fill(reservoir, n):
    for step in range(n):
        j = reservoir.slot()
        if j is not None:
            reservoir.items[j] = step
    return reservoir.items


def test_reservoir_keeps_all_steps_of_short_lives():
    import numpy as np

    from rlmt_repro.collection.collect_episodes import Reservoir

    assert fill(Reservoir(8, np.random.default_rng(0)), 5) == [0, 1, 2, 3, 4]


def test_reservoir_samples_ages_uniformly_and_deterministically():
    import numpy as np

    from rlmt_repro.collection.collect_episodes import Reservoir

    m, n, trials = 4, 40, 20000
    counts = np.zeros(n)
    for t in range(trials):
        items = fill(Reservoir(m, np.random.default_rng(t)), n)
        assert len(items) == m and len(set(items)) == m
        counts[items] += 1
    expected = trials * m / n
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))
    assert fill(Reservoir(m, np.random.default_rng(7)), n) == fill(Reservoir(m, np.random.default_rng(7)), n)


def test_reservoir_rejects_empty_sample():
    import numpy as np

    from rlmt_repro.collection.collect_episodes import Reservoir

    with pytest.raises(ValueError):
        Reservoir(0, np.random.default_rng(0))


def test_assign_split_is_stable_map_grouped_and_close_to_the_fractions():
    from collections import Counter

    from rlmt_repro.collection.collect_episodes import assign_split

    counts = Counter(assign_split(3, 10_000_000, map_id) for map_id in range(1, 20_001))
    assert abs(counts["train"] / 20_000 - 0.70) < 0.02
    assert abs(counts["validation"] / 20_000 - 0.15) < 0.02
    assert abs(counts["test"] / 20_000 - 0.15) < 0.02
    assert assign_split(3, 10_000_000, 42) == assign_split(3, 10_000_000, 42)
    changed = sum(assign_split(3, 0, m) != assign_split(4, 0, m) for m in range(1, 2001))
    assert changed > 500  # a new split seed re-splits the maps


def test_assign_split_rejects_fractions_not_summing_to_one():
    from rlmt_repro.collection.collect_episodes import assign_split

    with pytest.raises(ValueError):
        assign_split(0, 0, 1, fractions=(("train", 0.7), ("test", 0.2)))


def test_parse_fixed_ages_sorts_deduplicates_and_rejects_bad_input():
    import argparse

    from rlmt_repro.collection.collect_episodes import parse_fixed_ages

    assert parse_fixed_ages("32,8,16,8") == [8, 16, 32]
    for bad in ("0,8", "8,x", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_fixed_ages(bad)
