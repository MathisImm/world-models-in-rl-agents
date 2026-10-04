"""A value the agent re-creates by acting looks persistent; with the actions frozen only the recurrence's share is
left, and the script must notice when a "frozen" file did not actually follow the natural path."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "self_fulfilment.py"
_spec = importlib.util.spec_from_file_location("self_fulfilment", _path)
sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sf)

STEPS = (1, 2, 4, 8)


def _events(rng, n, gain, acted, frozen, path_matches=True):
    """Events whose installed deviation decays with `gain` per step and is topped up by `acted` when the agent may
    act on it."""
    angle = rng.uniform(0, 2 * np.pi, n)
    before = np.stack([rng.normal(0, 3, n), rng.normal(0, 3, n)], 1)
    installed = 5 * np.stack([np.cos(angle), np.sin(angle)], 1)
    after = before + installed
    cols = {"experiment": "edit", "run": "pilot_x_s1", "episode": np.arange(n) // 5,
            "arm": np.where(np.arange(n) % 2 == 0, "treated", "placebo"), "frozen_actions": int(frozen),
            "decoded_before_dr": before[:, 0], "decoded_before_dc": before[:, 1],
            "decoded_after_dr": after[:, 0], "decoded_after_dc": after[:, 1]}
    natural = np.stack([rng.normal(0, 3, n), rng.normal(0, 3, n)], 1)
    for k in STEPS:
        share = gain ** k + (0.0 if frozen else acted * (1 - gain ** k))
        now = natural + share * installed + rng.normal(0, 0.2, (n, 2))
        cols[f"decoded_{k}_dr"], cols[f"decoded_{k}_dc"] = now[:, 0], now[:, 1]
        cols[f"nat_decoded_{k}_dr"], cols[f"nat_decoded_{k}_dc"] = natural[:, 0], natural[:, 1]
        step = rng.integers(-3, 4, (n, 2)).astype(float)
        cols[f"dr_{k}"], cols[f"dc_{k}"] = step[:, 0], step[:, 1]
        drift = 0.0 if path_matches else 1.0
        cols[f"cf_dr_{k}"], cols[f"cf_dc_{k}"] = step[:, 0] + drift, step[:, 1]
    return pd.DataFrame(cols)


def _curve(frame, rng):
    rows = pd.DataFrame(sf.summarise(frame, list(STEPS), rng, "f.csv"))
    return rows[rows.arm == "treated"].set_index("step")


def test_freezing_the_actions_leaves_only_what_the_recurrence_keeps():
    rng = np.random.default_rng(0)
    free = _curve(_events(rng, 4000, gain=0.6, acted=0.8, frozen=False), np.random.default_rng(1))
    frozen = _curve(_events(rng, 4000, gain=0.6, acted=0.8, frozen=True), np.random.default_rng(1))
    assert abs(frozen.loc[1, "kept"] - 0.6) < 0.05 and abs(frozen.loc[8, "kept"] - 0.6 ** 8) < 0.05
    assert free.loc[8, "ci_low"] > frozen.loc[8, "ci_high"] + 0.5      # the agent re-creates most of it
    assert set(free.actions) == {"free"} and set(frozen.actions) == {"frozen"}


def test_without_behaviour_to_re_create_it_the_two_runs_agree():
    rng = np.random.default_rng(2)
    free = _curve(_events(rng, 3000, gain=0.6, acted=0.0, frozen=False), np.random.default_rng(3))
    frozen = _curve(_events(rng, 3000, gain=0.6, acted=0.0, frozen=True), np.random.default_rng(3))
    for k in STEPS:
        assert abs(free.loc[k, "kept"] - frozen.loc[k, "kept"]) < 0.05


def test_a_frozen_file_whose_path_left_the_natural_run_is_refused():
    rng = np.random.default_rng(4)
    frame = _events(rng, 200, gain=0.6, acted=0.0, frozen=True, path_matches=False)
    with pytest.raises(SystemExit, match="left the natural path"):
        sf.summarise(frame, list(STEPS), np.random.default_rng(5), "bad.csv")


def test_a_run_without_the_natural_trace_is_refused():
    rng = np.random.default_rng(6)
    frame = _events(rng, 100, gain=0.6, acted=0.0, frozen=False).drop(
        columns=[c for c in _events(rng, 1, 0.6, 0.0, False).columns if c.startswith("nat_decoded_")])
    with pytest.raises(SystemExit, match="--replay"):
        sf.summarise(frame, list(STEPS), np.random.default_rng(7), "no_trace.csv")
