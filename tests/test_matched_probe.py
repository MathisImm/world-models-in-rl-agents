"""The control only works if a record index in a prediction file lines up with the same record's age."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "matched_probe.py"
_spec = importlib.util.spec_from_file_location("matched_probe", _path)
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


def test_ages_land_in_the_bin_that_contains_them():
    got = mp.bin_of(np.array([7, 8, 15, 16, 31, 64, 127, 128, 5000]))
    assert list(got) == ["", "8-15", "8-15", "16-31", "16-31", "64-127", "64-127", "128+", "128+"]


def test_a_prediction_file_indexing_past_the_records_is_refused(tmp_path):
    np.savez(tmp_path / "pred_sampled_position_c_mlp_split0_refit0.npz",
             pred=np.zeros((3, 2), int), true=np.zeros((3, 2), int), record=np.array([0, 1, 99]))
    got = mp.predictions(str(tmp_path), "position")
    record, correct = got["c"]
    assert record.max() == 99 and np.allclose(correct, 1.0)     # rung_rows is what rejects it, against real ages


def test_accuracy_is_per_coordinate_not_all_or_nothing(tmp_path):
    np.savez(tmp_path / "pred_sampled_position_c_mlp_split0_refit0.npz",
             pred=np.array([[1, 2], [1, 9]]), true=np.array([[1, 2], [1, 2]]), record=np.array([0, 1]))
    _, correct = mp.predictions(str(tmp_path), "position")["c"]
    assert list(correct) == [1.0, 0.5]                          # one coordinate right counts as a half
