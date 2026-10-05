"""matched_distance.py: bins on the true distance, and file names parsed for both probe models."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "matched_distance.py"
_spec = importlib.util.spec_from_file_location("matched_distance", _path)
md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md)


def test_bins_are_closed_on_the_right():
    assert list(md.distance_bins(np.array([0, 2, 3, 5, 6, 30]), [2, 5])) == [0, 0, 1, 1, 2, 2]
    assert md.bin_labels([2, 5]) == ["0-2", "2-5", "5+"]


def test_file_names_parse_for_ridge_and_coordinate_ridge():
    m = md.PATTERN.fullmatch("pred_fixed32_spawn_offset_c+obs_ridge_coord_split0_refit0.npz")
    assert m.group(2) == "spawn_offset" and m.group(3) == "c+obs" and m.group(4) == "ridge_coord"
    m = md.PATTERN.fullmatch("pred_fixed16_past_offset_8_c_shuffled+obs_hist8_ridge_split0_refit0.npz")
    assert m.group(2) == "past_offset_8" and m.group(3) == "c_shuffled+obs_hist8" and m.group(4) == "ridge"


def test_straightness_counts_moves_not_stays():
    from types import SimpleNamespace

    walk = np.array([[5, 5], [5, 6], [5, 6], [5, 7], [6, 7], [5, 7]])      # a stay, then a step back
    records = SimpleNamespace(meta={"episode": np.array([0]), "agent": np.array([1]), "age": np.array([5])},
                              trajectories={(0, 1): walk})
    # from age 1 to 5: 3 moves (the stay is not one), net displacement |(5,7)-(5,6)| = 1
    assert np.isclose(md.straightness(records, np.array([0]), 4), 1 / 3)
    assert np.isclose(md.straightness(records, np.array([0]), None), 2 / 4)
