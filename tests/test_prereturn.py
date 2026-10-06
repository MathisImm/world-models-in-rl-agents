"""prereturn.py: distance gained toward the main water, against the noop arm."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "prereturn.py"
_spec = importlib.util.spec_from_file_location("prereturn", _path)
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


def test_closer_is_the_manhattan_distance_gained_and_treated_is_compared_with_noop():
    n = 200
    d = pd.DataFrame({"arm": ["treated"] * n + ["noop"] * n, "episode": np.r_[np.arange(n), np.arange(n)] % 50,
                      "home_dr": 6.0, "home_dc": -2.0, "drank": np.r_[np.ones(n), np.zeros(n)], "ate": 0.0,
                      "dr_8": np.r_[np.full(n, 4.0), np.full(n, -2.0)], "dc_8": 0.0})
    assert np.allclose(pr.closer(d, 8)[:2], [4.0, 4.0]) and np.allclose(pr.closer(d, 8)[-1], -2.0)
    table, _ = pr.summarise(d, [8], np.random.default_rng(0), 100)
    t = table.set_index(["measure", "arm"])
    assert np.isclose(t.loc[("closer_8", "treated"), "minus_noop"], 6.0)
    assert np.isclose(t.loc[("drank", "treated"), "minus_noop"], 1.0)
