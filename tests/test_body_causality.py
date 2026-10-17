"""An internal need effect has to separate from the damage of writing, and has to be specific to the need edited."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "body_causality.py"
_spec = importlib.util.spec_from_file_location("body_causality", _path)
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

SIGMAS = (0.0, 1.0, 2.0, 4.0)


def _events(rng, n, drink_per_level, drink_per_sigma, eat_per_sigma=0.0):
    """Doses plus a blind arm: blind writes the largest dose and delivers no level change at all."""
    arms = [f"sigma_{s:g}" for s in SIGMAS] + ["blind"]
    arm = np.array(arms)[np.arange(n) % len(arms)]
    sigma = np.array([SIGMAS[-1] if a == "blind" else float(a.split("_")[1]) for a in arm])
    level = np.where(arm == "blind", 0.0, -9.0 * sigma)        # delivered level change, downward
    before = rng.uniform(70, 95, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    own = np.rint(6 * np.stack([np.cos(angle), np.sin(angle)], 1))
    p_drink = 0.45 + drink_per_level * level + drink_per_sigma * sigma
    p_eat = 0.45 + eat_per_sigma * sigma
    return pd.DataFrame({
        "experiment": "body", "run": "pilot_x_s1", "episode": np.arange(n) // 5, "arm": arm,
        "need": "fed", "own_dr": own[:, 0], "own_dc": own[:, 1],
        "dr_8": own[:, 0], "dc_8": own[:, 1],
        "decoded_before_dr": before, "decoded_after_dr": before + level, "edit_whitened": sigma,
        "drank": (rng.random(n) < np.clip(p_drink, 0, 1)).astype(int),
        "ate": (rng.random(n) < np.clip(p_eat, 0, 1)).astype(int)})


def _slope(rows, metric, arm):
    got = rows[(rows.metric == metric) & (rows.arm == arm)]
    return got.iloc[0]


def test_a_real_internal_effect_loads_on_the_delivered_level_not_the_write():
    rng = np.random.default_rng(0)
    frame = _events(rng, 8000, drink_per_level=-0.010, drink_per_sigma=0.0)
    rows = pd.DataFrame(bc.summarise(frame, [8], np.random.default_rng(1), "b.csv"))
    delivered = _slope(rows, "drank", "slope on delivered")
    assert delivered.ci_high < 0                       # a lower installed level means more drinking
    assert _slope(rows, "drank", "slope on written").ci_low < 0 < _slope(rows, "drank", "slope on written").ci_high


def test_damage_that_scales_with_the_write_does_not_masquerade_as_a_need_effect():
    rng = np.random.default_rng(2)
    frame = _events(rng, 8000, drink_per_level=0.0, drink_per_sigma=-0.08, eat_per_sigma=-0.08)
    rows = pd.DataFrame(bc.summarise(frame, [8], np.random.default_rng(3), "b.csv"))
    assert _slope(rows, "drank", "slope on delivered").ci_low < 0 < _slope(rows, "drank", "slope on delivered").ci_high
    assert _slope(rows, "drank", "slope on written").ci_high < 0
    assert _slope(rows, "ate", "slope on written").ci_high < 0     # eating falls too, which is the damage signature


def test_the_blind_arm_is_required_because_nothing_else_separates_the_two():
    rng = np.random.default_rng(4)
    frame = _events(rng, 500, -0.01, 0.0)
    with pytest.raises(SystemExit, match="no blind arm"):
        bc.summarise(frame[frame.arm != "blind"], [8], np.random.default_rng(5), "b.csv")


def test_the_delivered_level_is_reported_per_arm_so_delivery_is_never_invisible():
    rng = np.random.default_rng(6)
    rows = pd.DataFrame(bc.summarise(_events(rng, 500, -0.01, 0.0), [8], np.random.default_rng(7), "b.csv"))
    got = rows[rows.metric == "delivered level"].set_index("arm").value
    assert got["blind"] == 0 and got["sigma_4"] < got["sigma_2"] < got["sigma_1"] < 0


def test_within_reads_drinking_in_the_first_k_steps_against_sigma_0_and_needs_the_per_step_gains():
    rng = np.random.default_rng(11)
    d = _events(rng, 500, 0.0, 0.0)
    top = (d.arm == "sigma_4").to_numpy()
    for k in (2, 4):
        d[f"dr_{k}"], d[f"dc_{k}"] = d.own_dr, d.own_dc
    for j in range(1, 5):   # the largest dose drinks at step 2, every other arm at step 4
        d[f"water_gain_{j}"] = np.where(top, 3.0 if j == 2 else 0.0, 3.0 if j == 4 else 0.0)
        d[f"food_gain_{j}"] = 0.0
    rows = pd.DataFrame(bc.summarise(d, [2, 4], np.random.default_rng(1), "b.csv", within=True))
    pick = lambda k, arm: rows[(rows.metric == "drank_within") & (rows.step == k) & (rows.arm == arm)].value.iloc[0]
    assert np.isclose(pick(2, "sigma_4 - sigma_0"), 1.0) and np.isclose(pick(4, "sigma_4 - sigma_0"), 0.0)
    assert np.isclose(pick(2, "blind - sigma_0"), 0.0)
    with pytest.raises(SystemExit):
        bc.summarise(d.drop(columns="food_gain_3"), [4], np.random.default_rng(1), "b.csv", within=True)
