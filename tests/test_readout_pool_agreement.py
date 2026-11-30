import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "readout_pool_agreement.py"
_spec = importlib.util.spec_from_file_location("readout_pool_agreement", _path)
rpa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rpa)


def _save(tmp, name, w, cov, r2=0.8, n=1000, target="past_offset_8", inp="c"):
    np.savez(tmp / f"{name}.npz", input=inp, state_cov=cov, **{f"{target}_weights": w, f"{target}_bias": np.zeros(2)})
    pd.DataFrame([{"target": target, "metric": "r2", "value": r2, "input": inp, "n_train": n},
                  {"target": target, "metric": "error", "value": 1.0, "input": inp, "n_train": n}]
                 ).to_csv(tmp / f"{name}.csv", index=False)
    return str(tmp / f"{name}.npz")


def _cov(rng, d=8):
    a = rng.normal(size=(d, d))
    return a @ a.T + d * np.eye(d)


def test_identical_readouts_agree_fully(tmp_path):
    rng = np.random.default_rng(0)
    cov, w = _cov(rng), rng.normal(size=(8, 2))
    a, b = _save(tmp_path, "a", w, cov, r2=0.7, n=500), _save(tmp_path, "b", w, cov, r2=0.9, n=1500)
    row = rpa.compare("p", a, b, "past_offset_8")
    for key in ("cos1", "cos2", "corr_1", "corr_2", "seen_1", "seen_2", "seen_rev_1", "seen_rev_2"):
        assert row[key] == pytest.approx(1.0)
    assert (row["r2_small"], row["r2_large"], row["n_train_small"], row["n_train_large"]) == (0.7, 0.9, 500, 1500)


def test_scaled_readout_changes_neither_plane_nor_seen_share(tmp_path):
    rng = np.random.default_rng(1)
    cov, w = _cov(rng), rng.normal(size=(8, 2))
    row = rpa.compare("p", _save(tmp_path, "a", w, cov), _save(tmp_path, "b", w @ np.diag([1.0, 1.0]), 2 * cov),
                      "past_offset_8")
    assert row["cos1"] == pytest.approx(1.0) and row["seen_1"] == pytest.approx(1.0)


def test_orthogonal_readouts_share_nothing(tmp_path):
    cov = np.eye(4)
    ws = np.array([[1.0, 0], [0, 1.0], [0, 0], [0, 0]])
    wl = np.array([[0, 0], [0, 0], [1.0, 0], [0, 1.0]])
    row = rpa.compare("p", _save(tmp_path, "a", ws, cov), _save(tmp_path, "b", wl, cov), "past_offset_8")
    assert row["cos1"] == pytest.approx(0.0) and row["seen_1"] == pytest.approx(0.0)
    assert row["corr_2"] == pytest.approx(0.0)


def test_partial_overlap_is_measured(tmp_path):
    cov = np.eye(3)
    ws = np.array([[1.0], [0.0], [0.0]])
    wl = np.array([[1.0], [1.0], [0.0]]) / np.sqrt(2)
    row = rpa.compare("p", _save(tmp_path, "a", ws, cov), _save(tmp_path, "b", wl, cov), "past_offset_8")
    assert row["cos1"] == pytest.approx(np.sqrt(0.5))
    assert row["seen_1"] == pytest.approx(np.sqrt(0.5))       # the unit edit along e1, read by (e1+e2)/sqrt2
    assert row["seen_rev_1"] == pytest.approx(np.sqrt(0.5))


def test_missing_csv_stops(tmp_path):
    rng = np.random.default_rng(2)
    a = _save(tmp_path, "a", rng.normal(size=(8, 2)), _cov(rng))
    (tmp_path / "a.csv").unlink()
    with pytest.raises(SystemExit, match="missing"):
        rpa.load(a, "past_offset_8")


def test_other_input_stops(tmp_path):
    rng = np.random.default_rng(3)
    cov, w = _cov(rng), rng.normal(size=(8, 2))
    with pytest.raises(SystemExit, match="different inputs"):
        rpa.compare("p", _save(tmp_path, "a", w, cov), _save(tmp_path, "b", w, cov, inp="h"), "past_offset_8")


def test_missing_target_stops(tmp_path):
    rng = np.random.default_rng(4)
    a = _save(tmp_path, "a", rng.normal(size=(8, 2)), _cov(rng))
    with pytest.raises(SystemExit, match="no read-out"):
        rpa.load(a, "nearest_water")
