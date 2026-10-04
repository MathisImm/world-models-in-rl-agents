"""One place code shows up as effects in the cross cells of the 2x2; two separate codes leave them empty."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "cross_resource.py"
_spec = importlib.util.spec_from_file_location("cross_resource", _path)
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)


def _events(rng, n, resource, own_effect, cross_effect):
    """Edits of one resource's memory, where reading the edit costs the agent `own_effect` of its own consumption and
    `cross_effect` of the other resource's."""
    arm = np.where(np.arange(n) % 2 == 0, "treated", "placebo")
    treated = arm == "treated"
    angle = rng.uniform(0, 2 * np.pi, n)
    own = 6 * np.stack([np.cos(angle), np.sin(angle)], 1)
    # a treated agent walks away from its own remembered cell, a placebo towards it
    direction = np.where(treated[:, None], -own, own)
    step = 3 * direction / np.linalg.norm(direction, axis=1, keepdims=True)
    base_drank, base_ate = 0.7, 0.7
    own_outcome = "drank" if resource == "water" else "ate"
    rates = {"drank": np.full(n, base_drank), "ate": np.full(n, base_ate)}
    rates[own_outcome] = rates[own_outcome] - own_effect * treated
    other = "ate" if own_outcome == "drank" else "drank"
    rates[other] = rates[other] - cross_effect * treated
    return pd.DataFrame({
        "experiment": "edit", "run": "pilot_x_s1", "episode": np.arange(n) // 5, "arm": arm,
        "need": np.where(np.arange(n) % 4 < 2, "thirsty", "hungry"), "resource": resource,
        "own_dr": own[:, 0], "own_dc": own[:, 1],
        "dr_4": step[:, 0], "dc_4": step[:, 1], "dr_8": step[:, 0], "dc_8": step[:, 1],
        "drank": (rng.random(n) < rates["drank"]).astype(int), "ate": (rng.random(n) < rates["ate"]).astype(int)})


def _cell(rows, metric, reference="placebo"):
    row = rows[(rows.metric == metric) & (rows.need == "thirsty") & (rows.reference == reference)]
    return row.iloc[0]


def test_two_separate_codes_leave_the_cross_cells_empty():
    rng = np.random.default_rng(0)
    frame = _events(rng, 6000, "water", own_effect=0.25, cross_effect=0.0)
    rows = pd.DataFrame(cr.summarise(frame, [4], np.random.default_rng(1), "w.csv"))
    own, cross = _cell(rows, "drank"), _cell(rows, "ate")
    assert own.cell == "own" and cross.cell == "cross"
    assert own.ci_high < -0.1                                   # editing water costs drinking
    assert cross.ci_low < 0 < cross.ci_high                     # and leaves eating alone
    toward = _cell(rows, "toward_own")
    assert toward.ci_high < -0.5                                # treated agents walk away from their own water


def test_one_shared_code_fills_them():
    rng = np.random.default_rng(2)
    frame = _events(rng, 6000, "foliage", own_effect=0.25, cross_effect=0.2)
    rows = pd.DataFrame(cr.summarise(frame, [4], np.random.default_rng(3), "f.csv"))
    assert _cell(rows, "ate").cell == "own" and _cell(rows, "drank").cell == "cross"
    assert _cell(rows, "ate").ci_high < -0.1 and _cell(rows, "drank").ci_high < -0.05


def test_a_run_without_the_eating_outcome_is_refused():
    rng = np.random.default_rng(4)
    frame = _events(rng, 100, "water", 0.2, 0.0).drop(columns=["ate"])
    with pytest.raises(SystemExit, match="'ate' column"):
        cr.summarise(frame, [4], np.random.default_rng(5), "old.csv")


def test_arrival_separates_going_to_the_wrong_place_from_finding_nothing():
    """Drinking works from a 4-neighbour of the water; eating needs the agent to stand on the foliage, and the tile
    may be empty when it gets there. Arrival scores the first half on its own."""
    rng = np.random.default_rng(6)
    frame = _events(rng, 400, "foliage", own_effect=0.0, cross_effect=0.0)
    own = frame[["own_dr", "own_dc"]].to_numpy(float)
    frame["dr_4"], frame["dc_4"] = own[:, 0], own[:, 1]              # everyone walks exactly onto the cell
    assert np.allclose(cr.arrived(frame, 4, "foliage"), 1.0)
    assert np.allclose(cr.arrived(frame, 4, "water"), 1.0)
    frame["dr_4"] = own[:, 0] - 1                                    # one tile short
    assert np.allclose(cr.arrived(frame, 4, "water"), 1.0)           # still within a drink
    assert np.allclose(cr.arrived(frame, 4, "foliage"), 0.0)         # but not standing on the food
    frame.loc[frame.index[:10], "dr_4"] = np.nan
    assert np.isnan(cr.arrived(frame, 4, "water")[:10]).all()        # agents that died do not count

    rows = pd.DataFrame(cr.summarise(frame, [4], np.random.default_rng(7), "f.csv"))
    assert "arrived" in set(rows.metric)



def test_a_sham_arm_becomes_the_reference_and_the_placebo_is_reported_against_it():
    """The contrast that matters once a sham exists: same writing, true value, so only the information differs."""
    rng = np.random.default_rng(8)
    frame = _events(rng, 6000, "water", own_effect=0.25, cross_effect=0.0)
    sham = frame.index[frame.arm == "placebo"][:2000]
    frame.loc[sham, "arm"] = "sham"
    frame.loc[sham, "drank"] = (rng.random(len(sham)) < 0.7).astype(int)     # sham behaves like an untouched agent
    rows = pd.DataFrame(cr.summarise(frame, [4], np.random.default_rng(9), "s.csv"))
    assert set(zip(rows.arm, rows.reference)) == {("treated", "sham"), ("placebo", "sham"), ("treated", "placebo")}
    assert _cell(rows, "drank", "sham").ci_high < 0          # the false value still costs drinking against the sham
    assert "arrived" in set(rows.metric)


def test_foliage_availability_is_logged_and_water_is_always_available():
    """A foliage tile that has been eaten is still a location but no longer worth going to, so a dwell-time
    comparison cannot tell 'the agent stayed near it' from 'it was worth staying near' without this."""
    import numpy as np

    from rlmt_repro.collection.intervene import InterventionRollout

    stub = type("S", (), {"resource": "water", "_depleted": lambda self: {(4, 5)},
                          "_target_available": InterventionRollout._target_available})()
    assert stub._target_available({"start": (4, 4), "own": (0, 1)}) is True   # water never depletes

    stub.resource = "foliage"
    assert stub._target_available({"start": (4, 4), "own": (0, 1)}) is False  # (4,5) is depleted
    assert stub._target_available({"start": (4, 4), "own": (0, 2)}) is True   # (4,6) is not
    # an event with no usable target must not be scored as available
    assert stub._target_available({"start": (4, 4), "own": (np.nan, 1)}) is False
    assert stub._target_available({"start": None, "own": (0, 1)}) is False
