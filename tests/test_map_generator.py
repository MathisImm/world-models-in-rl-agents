import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("nmmo") is None, reason="NMMO dependency is not installed",
)


def _violations(cells, m=3, n=3):
    return sum(1 for i in range(len(cells)) for j in range(i + 1, len(cells))
               if abs(cells[i][0] - cells[j][0]) <= m - 1 and abs(cells[i][1] - cells[j][1]) <= n - 1)


def test_dense_placement_keeps_one_special_per_window_and_beats_jamming():
    import numpy as np

    from rlmt_repro.training.adapted_map_generator import place_specials_dense, place_specials_mxn

    size, target = 45, 184  # map 96: 45 x 45 placement area, 8 % of the 48 x 48 playable area
    placed_dense, placed_jam = [], []
    for seed in range(3):
        np.random.seed(seed)
        a, placed = place_specials_dense(size, size, target, 3, 3)
        cells = np.argwhere((a == 1) | (a == 4))
        assert _violations(cells) == 0  # at most one special per 3 x 3 window
        assert placed == len(cells) == target
        assert set(np.unique(a)) == {1, 2, 4}
        placed_dense.append(placed)
        np.random.seed(seed)
        _, jam = place_specials_mxn(size, size, target, 3, 3)
        placed_jam.append(jam)
    assert min(placed_dense) > max(placed_jam)  # random placement alone jams below the target

    # the packing stays disordered: no lattice phase dominates (a grid would put every special on one of the 9 phases)
    np.random.seed(0)
    a, _ = place_specials_dense(size, size, target, 3, 3)
    cells = np.argwhere((a == 1) | (a == 4))
    phases = np.bincount([(r % 3) * 3 + c % 3 for r, c in cells], minlength=9)
    assert phases.max() / len(cells) < 0.35

    np.random.seed(1)
    first, _ = place_specials_dense(size, size, target, 3, 3)
    np.random.seed(1)
    second, _ = place_specials_dense(size, size, target, 3, 3)
    assert np.array_equal(first, second)  # seeded, like the other generators


def test_dense_placement_reports_what_it_could_place():
    import numpy as np

    from rlmt_repro.training.adapted_map_generator import place_specials_dense

    np.random.seed(0)
    a, placed = place_specials_dense(9, 9, 100, 3, 3)  # far above what the constraint allows
    cells = np.argwhere((a == 1) | (a == 4))
    assert placed == len(cells) < 100 and _violations(cells) == 0


def test_shuffled_dense_placement_assigns_types_at_random_and_refuses_to_come_up_short():
    """structured_dense alternates water and foliage in row order; the shuffled variant must not, must keep the 50/50
    split, and must raise rather than return a map with fewer tiles than configured."""
    from types import SimpleNamespace

    import numpy as np

    from rlmt_repro.training.adapted_map_generator import (SEEDED_GENERATORS, generate_structured_terrain,
                                                           place_specials_dense)

    def row_order(a):
        cells = np.argwhere((a == 1) | (a == 4))  # row-major order
        kinds = a[cells[:, 0], cells[:, 1]]
        return float((kinds[1:] != kinds[:-1]).mean()), int((kinds == 1).sum()), int((kinds == 4).sum())

    legacy, shuffled = [], []
    for seed in range(50):
        np.random.seed(seed)
        legacy.append(row_order(place_specials_dense(29, 29, 45, 3, 3)[0]))
        np.random.seed(seed)
        shuffled.append(row_order(place_specials_dense(29, 29, 45, 3, 3, shuffle_types=True)[0]))
    assert all(share == 1.0 for share, _, _ in legacy)
    assert 0.45 < np.mean([share for share, _, _ in shuffled]) < 0.58  # independent types: 2 * 22 * 23 / (45 * 44) = 0.51
    assert all((water, foliage) == (22, 23) for _, water, foliage in shuffled)
    assert "structured_dense_shuffled" in SEEDED_GENERATORS

    config = SimpleNamespace(MAP_SIZE=64, MAP_BORDER=16, TILES=64, STRUCTURED_SHAPE=[1, 1], TRIES=100)
    np.random.seed(3)
    _, tiles = generate_structured_terrain(config, dense=True, shuffled=True)
    assert int(np.isin(tiles, (1, 4)).sum()) == 64
    config.TILES = 200
    with pytest.raises(ValueError):
        generate_structured_terrain(config, dense=True, shuffled=True)
