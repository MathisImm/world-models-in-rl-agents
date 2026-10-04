"""Four results were lost to writes far outside the training distribution, each one logged and none looked at."""
import types

import pytest

from rlmt_repro.collection.intervene import InterventionRollout


def _collector(cap=10.0):
    c = object.__new__(InterventionRollout)
    c.max_whitened, c.edit_target = cap, "water_level"
    return c


def test_a_dose_the_policy_never_sees_is_refused():
    with pytest.raises(ValueError, match="357.8 standard deviations"):
        _collector()._check_dose({"arm": "treated", "edit_whitened": 357.76})


def test_the_doses_that_produced_results_pass():
    for dose in (2.2, 4.5, 9.9):
        _collector()._check_dose({"arm": "treated", "edit_whitened": dose})


def test_the_h_write_is_checked_too_because_the_body_edit_went_wrong_there():
    with pytest.raises(ValueError, match="edit_whitened_h"):
        _collector()._check_dose({"arm": "placebo", "edit_whitened_h": 57.9})


def test_the_summed_held_dose_is_not_treated_as_a_single_write():
    """held_whitened adds up every top-up over the held window. On the Structured Big fade run it reaches 24 to 74
    while no individual write exceeds 4.6, so checking the total refuses a run that is entirely in distribution."""
    _collector()._check_dose({"arm": "fade_025", "edit_whitened": 0.28, "held_whitened": 74.0,
                              "held_whitened_h": 31.0})


def test_but_one_oversized_held_re_application_is_still_caught():
    with pytest.raises(ValueError, match="single held_whitened re-application is 12.7"):
        _collector()._check_step_dose("held_whitened", 12.7, {"arm": "fade_025"})
    _collector()._check_step_dose("held_whitened", 4.6, {"arm": "fade_025"})    # the real per-step maximum passes


def test_a_blank_dose_is_not_a_dose():
    """Experiments that write nothing - the sham arm, the observation patch - leave the column empty."""
    _collector()._check_dose({"arm": "sham", "edit_whitened": "", "held_whitened": ""})


def test_the_cap_can_be_raised_deliberately():
    _collector(cap=400.0)._check_dose({"arm": "treated", "edit_whitened": 357.76})
