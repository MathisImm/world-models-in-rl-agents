"""Re-scoring a pooled fit inside an age bin leaves the composition difference in the *training* distribution.
Confining the band and matching the sample size removes it from both."""
import numpy as np
import pytest

from rlmt_repro.probing.episode_probes import cap_each_split, restrict_to_age_band

SPLITS = np.array(["train", "validation", "test"])


def _labels(n):
    return SPLITS[np.arange(n) % 3]


def test_records_outside_the_band_are_dropped_from_every_split():
    ages = np.arange(60)
    got = restrict_to_age_band(_labels(60), ages, 16, 32)
    kept = ages[got != "unused"]
    assert kept.min() == 16 and kept.max() == 31
    assert set(got[got != "unused"]) == {"train", "validation", "test"}   # the band spans all three, not just one


def test_the_upper_edge_is_exclusive_so_bins_do_not_overlap():
    ages = np.array([15, 16, 31, 32])
    got = restrict_to_age_band(_labels(4), ages, 16, 32)
    assert list(got == "unused") == [True, False, False, True]


def test_an_inverted_band_is_refused():
    with pytest.raises(ValueError, match="low < high"):
        restrict_to_age_band(_labels(9), np.arange(9), 32, 32)


def test_every_split_is_cut_to_exactly_the_cap():
    got = cap_each_split(_labels(300), 40, seed=0)
    assert [int((got == s).sum()) for s in SPLITS] == [40, 40, 40]


def test_a_split_that_cannot_reach_the_cap_is_refused_rather_than_fitted_on_less():
    with pytest.raises(ValueError, match="fewer than the cap"):
        cap_each_split(_labels(30), 40, seed=0)


def test_the_cap_is_deterministic_for_a_seed_and_moves_with_it():
    a = cap_each_split(_labels(300), 40, seed=0)
    assert np.array_equal(a, cap_each_split(_labels(300), 40, seed=0))
    assert not np.array_equal(a, cap_each_split(_labels(300), 40, seed=1))


def test_band_then_cap_leaves_two_runs_matched_in_age_and_in_amount():
    """The point of the pair: a young-heavy run and an old-heavy one end up indistinguishable as fitting problems."""
    young = np.random.default_rng(0).integers(8, 40, 3000)     # sparse rung: most records young
    old = np.random.default_rng(1).integers(24, 200, 3000)     # dense rung: most records old
    out = []
    for ages in (young, old):
        labels = restrict_to_age_band(_labels(3000), ages, 24, 40)
        out.append(cap_each_split(labels, 60, seed=3))
    for a, b in zip(out, out[1:]):
        assert [int((a == s).sum()) for s in SPLITS] == [int((b == s).sum()) for s in SPLITS] == [60, 60, 60]
