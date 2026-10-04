"""Learning curves drop whole training maps, nested across fractions, and never touch validation or test."""
import numpy as np
import pytest

from rlmt_repro.probing.episode_probes import splits_of, subsample_train_maps


def _labels():
    maps = np.repeat(np.arange(100), 5)
    split = np.where(maps < 70, "train", np.where(maps < 85, "validation", "test"))
    return split, maps


def test_fractions_drop_whole_maps_and_are_nested():
    split, maps = _labels()
    kept = {}
    for f in (0.1, 0.25, 0.5, 1.0):
        labels = subsample_train_maps(split, maps, f, seed=3)
        train_maps = set(np.unique(maps[labels == "train"]))
        assert len(train_maps) == round(f * 70)
        for m in train_maps:                                   # a map is kept or dropped as a whole
            assert (labels[maps == m] == "train").all()
        assert (labels[split == "validation"] == "validation").all() and (labels[split == "test"] == "test").all()
        kept[f] = train_maps
    assert kept[0.1] <= kept[0.25] <= kept[0.5] <= kept[1.0]   # nested, so the curve compares like with like
    idx = splits_of(subsample_train_maps(split, maps, 0.25, seed=3))
    assert len(idx["train"]) == round(0.25 * 70) * 5


def test_fraction_outside_the_unit_interval_is_refused():
    split, maps = _labels()
    with pytest.raises(ValueError):
        subsample_train_maps(split, maps, 0.0, seed=0)
