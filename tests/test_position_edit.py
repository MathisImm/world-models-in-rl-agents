"""position_edit.py: movement against a false shift, the belief left in the decoded position, and an undefined sham."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "position_edit.py"
_spec = importlib.util.spec_from_file_location("position_edit", _path)
pe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe)


def _rows(arm, n, shift, walk_back, belief, seed):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n)
    s = shift * np.stack([np.cos(ang), np.sin(ang)], 1)                      # own - injected
    own = rng.integers(-6, 7, (n, 2)).astype(float)
    u = pe.unit(-s)
    disp = walk_back * u                                                     # moves back along -s
    before = np.zeros((n, 2))
    dec = before + disp + belief * (-u)                                      # decoded = before + walk + remaining belief
    return pd.DataFrame({"arm": arm, "episode": np.arange(n) % 40, "own_dr": own[:, 0], "own_dc": own[:, 1],
                         "injected_dr": own[:, 0] - s[:, 0], "injected_dc": own[:, 1] - s[:, 1],
                         "decoded_before_dr": 0.0, "decoded_before_dc": 0.0,
                         "dr_4": disp[:, 0], "dc_4": disp[:, 1], "decoded_4_dr": dec[:, 0], "decoded_4_dc": dec[:, 1]})


def test_treated_walks_back_and_keeps_its_belief_while_placebo_does_neither_and_sham_is_undefined():
    d = pd.concat([_rows("treated", 400, 12.0, 1.5, 6.0, 0), _rows("placebo", 400, 12.0, 0.0, 0.0, 1),
                   _rows("sham", 400, 0.0, 0.0, 0.0, 2)], ignore_index=True)
    out = pe.release(d, np.random.default_rng(0), 200).set_index("arm")
    assert np.isclose(out.loc["treated", "walk"], 1.5) and np.isclose(out.loc["treated", "belief"], 6.0)
    assert np.isclose(out.loc["placebo", "walk"], 0.0)
    assert np.isnan(out.loc["sham", "walk"]) and np.isnan(out.loc["sham", "belief"])


def test_a_treated_row_without_a_shift_refuses():
    bad = _rows("treated", 50, 12.0, 1.0, 1.0, 3)
    bad.loc[0, ["injected_dr", "injected_dc"]] = bad.loc[0, ["own_dr", "own_dc"]].to_numpy()
    with pytest.raises(SystemExit):
        pe.release(bad, np.random.default_rng(0), 50)


def test_measures_without_a_direction_are_compared_with_placebo():
    d = pd.concat([_rows("treated", 300, 12.0, 1.5, 6.0, 0), _rows("placebo", 300, 12.0, 0.0, 0.0, 1),
                   _rows("sham", 300, 0.0, 0.0, 0.0, 2)], ignore_index=True)
    d["drank"] = np.r_[np.ones(300), np.zeros(300), np.zeros(300)]
    out = pe.direction_free(d, np.random.default_rng(0), 100).set_index(["measure", "arm"])
    assert np.isclose(out.loc[("drank", "treated"), "minus_placebo"], 1.0)
    assert np.isclose(out.loc[("drank", "sham"), "minus_placebo"], 0.0)
