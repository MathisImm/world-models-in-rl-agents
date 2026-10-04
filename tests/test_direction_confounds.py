"""The joint regression must drop a water effect that is really a correlated path effect, and keep a real one."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "direction_confounds.py"
_spec = importlib.util.spec_from_file_location("direction_confounds", _path)
dc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dc)


def _frame(rng, n, driver):
    """Events whose donor water and donor path directions are correlated, with the outcome driven by one of them."""
    water_angle = rng.uniform(0, np.pi, n)
    path_angle = water_angle + rng.normal(0, 0.6, n)                  # correlated, not identical
    free_angle = rng.uniform(0, np.pi, n)                             # a direction unrelated to either
    u = {"water": 1 - np.cos(water_angle), "path8": 1 - np.cos(path_angle), "spawn": 1 - np.cos(free_angle)}
    y = -0.45 + 0.3 * u[driver] + 0.25 * rng.normal(size=n)
    return pd.DataFrame({"episode": np.arange(n) // 4, "y": y, **u})


def test_a_path_effect_is_not_mistaken_for_a_water_effect():
    rng = np.random.default_rng(0)
    frame = _frame(rng, 4000, "path8")
    alone = dc.fit_terms(frame, ["water"], rng, draws=200)
    joint = dc.fit_terms(frame, ["water", "path8", "spawn"], rng, draws=200)
    assert alone["water"][1] > 0                                       # on its own water looks like it matters
    assert joint["water"][1] < 0 < joint["water"][2]                    # with path in the model it does not
    assert joint["path8"][1] > 0.2


def test_a_real_water_effect_survives_the_correlated_directions():
    rng = np.random.default_rng(1)
    frame = _frame(rng, 4000, "water")
    joint = dc.fit_terms(frame, ["water", "path8", "spawn"], rng, draws=200)
    assert joint["water"][1] > 0.2 and joint["path8"][1] < 0 < joint["path8"][2]


def _swap_csv(rng, n, with_drinks=True):
    """Swap events whose movement after 4 steps depends on the mismatch of the home water only; a quarter of the agents
    have not drunk yet."""
    angle = lambda: rng.uniform(-np.pi, np.pi, n)
    vec = lambda a: (np.sin(a), np.cos(a))
    cols = {"run": "pilot_test_s1", "need": "thirsty", "episode": np.arange(n) // 3}
    for prefix, name in (("own", "own"), ("injected", "injected"), ("heading", "heading"),
                         ("donor_heading", "donor_heading"), ("past8", "past8"), ("donor_past8", "donor_past8"),
                         ("past16", "past16"), ("donor_past16", "donor_past16"), ("spawn", "spawn"),
                         ("donor_spawn", "donor_spawn"), ("last_drink", "last_drink"),
                         ("donor_last_drink", "donor_last_drink")):
        cols[f"{name}_dr"], cols[f"{name}_dc"] = vec(angle())
    home, donor_home = angle(), angle()
    cols["home_dr"], cols["home_dc"] = (6 * v for v in vec(home))              # far enough to count as a trip
    cols["donor_home_dr"], cols["donor_home_dc"] = (6 * v for v in vec(donor_home))
    own = np.arctan2(cols["own_dr"], cols["own_dc"])
    mismatch = 1 - np.cos(home - donor_home)
    target = np.clip(-0.2 + 0.4 * mismatch + 0.2 * rng.normal(size=n), -1, 1)   # cos of the movement to the own water
    move = own + np.arccos(target) * rng.choice([-1, 1], n)
    cols["dr_4"], cols["dc_4"] = 3 * np.sin(move), 3 * np.cos(move)
    frame = pd.DataFrame(cols)
    never = rng.random(n) < 0.25
    for name in ("home", "last_drink"):
        frame.loc[never, [f"{name}_dr", f"{name}_dc"]] = np.nan
    assert "last_drink" not in dc.DRINK_TERMS                          # logged, but collinear with the home
    if not with_drinks:
        frame = frame.drop(columns=[c for c in frame.columns if "home" in c or "last_drink" in c])
    return frame


def _interval(text):
    point, lo, hi = text.replace("[", "").replace("]", "").replace(",", "").split()
    return float(point), float(lo), float(hi)


def test_the_home_water_carries_an_effect_that_is_about_the_home_and_old_files_are_summarised_as_before():
    rng = np.random.default_rng(2)
    rows = pd.DataFrame(dc.summarise(_swap_csv(rng, 3000), 4, np.random.default_rng(0)))
    assert set(rows["sample"]) == {"all events", "drink sites"}
    joint = rows[(rows["sample"] == "drink sites") & (rows.stratum == "all") & (rows.model == "with drink sites")].iloc[0]
    assert joint.events < 3000 * 0.8                                   # agents that never drank drop out of this fit
    assert _interval(joint.b_home)[1] > 0.2 and abs(_interval(joint.b_water)[0]) < 0.1
    assert dc.HOME_OFF in set(rows.stratum) and dc.ON_TRIP in set(rows.stratum)
    assert rows[rows.stratum == dc.HOME_OFF]["sample"].eq("drink sites").all()

    old = pd.DataFrame(dc.summarise(_swap_csv(np.random.default_rng(2), 3000, with_drinks=False), 4,
                                    np.random.default_rng(0)))
    assert set(old["sample"]) == {"all events"} and "b_home" not in old.columns
    same = rows[rows["sample"] == "all events"].reset_index(drop=True)
    pd.testing.assert_frame_equal(same[old.columns].drop(columns="events"), old.drop(columns="events"))


def test_the_home_outcome_needs_home_columns_and_is_undefined_before_the_first_drink():
    import pytest

    rng = np.random.default_rng(3)
    frame = _swap_csv(rng, 200)
    y = dc.design(frame, 4, outcome="home").y
    assert y[frame.home_dr.isna()].isna().all() and y[frame.home_dr.notna()].notna().all()
    with pytest.raises(SystemExit):
        dc.design(_swap_csv(rng, 50, with_drinks=False), 4, outcome="home")


def test_landmarks_join_the_fit_and_rows_split_by_donor_need_and_mode():
    rng = np.random.default_rng(4)
    frame = _swap_csv(rng, 2400)
    n = len(frame)
    for name in ("centre", "explored", "foliage"):
        for prefix in ("", "donor_"):
            a = rng.uniform(-np.pi, np.pi, n)
            frame[f"{prefix}{name}_dr"], frame[f"{prefix}{name}_dc"] = np.sin(a), np.cos(a)
    frame["since_drink"], frame["donor_since_drink"] = rng.integers(0, 40, n), rng.integers(0, 40, n)
    frame["donor_need"] = np.where(np.arange(n) % 2, "sated", "thirsty")
    frame["mode"] = np.where(np.arange(n) % 4 < 2, "subspace", "complement")
    rows = pd.DataFrame(dc.summarise(frame, 4, np.random.default_rng(0)))
    assert {"donor_need", "mode"} <= set(rows.columns)
    assert set(zip(rows.donor_need, rows["mode"])) == {(a, b) for a in ("sated", "thirsty") for b in ("subspace", "complement")}
    with_landmarks = rows[rows.model == "with landmarks"]
    assert len(with_landmarks) and with_landmarks.b_since_drink_gap.notna().all() and with_landmarks.b_foliage.notna().all()
