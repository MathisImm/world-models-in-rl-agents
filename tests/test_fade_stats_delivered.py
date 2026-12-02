"""Across the fade arms the removal and the write grow together; only the blind arm tells them apart."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "fade_stats.py"
_spec = importlib.util.spec_from_file_location("fade_stats", _path)
nec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nec)


def test_removal_is_measured_along_the_direction_the_offset_pointed():
    d = pd.DataFrame({"decoded_before_dr": [3.0, 3.0, 0.0], "decoded_before_dc": [4.0, 4.0, 0.0],
                      "decoded_after_dr": [3.0, 1.5, 1.0], "decoded_after_dc": [4.0, 2.0, 1.0]})
    got = nec.removed(d)
    assert got[0] == 0.0                      # untouched: length 5 kept entirely
    assert np.isclose(got[1], 2.5)            # halved along its own direction
    assert np.isnan(got[2])                   # nothing was remembered, so nothing could be removed


def test_a_sideways_change_removes_nothing_along_the_original_direction():
    d = pd.DataFrame({"decoded_before_dr": [5.0], "decoded_before_dc": [0.0],
                      "decoded_after_dr": [5.0], "decoded_after_dc": [9.0]})
    assert np.isclose(nec.removed(d)[0], 0.0)


def _events(rng, n, effect_of_removal, effect_of_writing):
    """Fade arms where removal and write rise together, plus a blind arm that writes fully and removes nothing."""
    arm = np.tile(["fade_000", "fade_025", "fade_050", "fade_075", "fade_100", "blind"], n // 6)
    alpha = np.array([0.0 if a == "blind" else int(a.split("_")[1]) / 100 for a in arm])
    rm = np.where(arm == "blind", 0.0, 2.0 * alpha)
    wr = np.where(arm == "blind", 1.12, 1.12 * alpha)
    value = effect_of_removal * rm + effect_of_writing * wr + rng.normal(0, 0.05, len(arm))
    return value, rm, wr, np.arange(len(arm)) // 6


def test_removal_and_writing_are_identified_separately():
    rng = np.random.default_rng(0)
    value, rm, wr, ep = _events(rng, 6000, effect_of_removal=0.30, effect_of_writing=0.0)
    got = nec.partial_slopes(value, [rm, wr], ep, np.random.default_rng(1), draws=200)
    (r_point, r_lo, r_hi, _), (w_point, w_lo, w_hi, _) = got
    assert r_lo < 0.30 < r_hi and r_lo > 0            # removal recovered and clearly non-zero
    assert w_lo < 0.0 < w_hi                          # writing correctly reads as null


def test_damage_that_is_really_the_write_does_not_load_on_removal():
    rng = np.random.default_rng(2)
    value, rm, wr, ep = _events(rng, 6000, effect_of_removal=0.0, effect_of_writing=0.40)
    (r_point, r_lo, r_hi, _), (w_point, w_lo, w_hi, _) = nec.partial_slopes(
        value, [rm, wr], ep, np.random.default_rng(3), draws=200)
    assert r_lo < 0.0 < r_hi                          # removal null
    assert w_lo > 0.0                                 # the write carries it
