"""figdata_fig5 writes one playable map per map type and stops on a missing episode file or one whose stored episode
is not the one in its name."""
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "figures"))
import figdata_fig5 as fd  # noqa: E402


def _episode(path, episode, tiles):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": {"episode": episode}, "tiles": torch.tensor(tiles)}, path)


def test_maps_are_cut_to_the_playable_area(tmp_path):
    tiles = np.zeros((6, 6), int)
    tiles[1:5, 1:5] = 2
    tiles[2, 3] = 1
    for item, episode in fd.MAPS.values():
        _episode(tmp_path / item / "raw" / episode, int(episode[-9:-3]), tiles)
    fd.main(["--results", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    m = np.loadtxt(tmp_path / "out" / "map_u45.csv", delimiter=",").astype(int)
    assert m.shape == (4, 4) and m[1, 2] == 1


def test_a_missing_or_wrong_episode_stops(tmp_path):
    with pytest.raises(SystemExit, match="missing"):
        fd.load_map(str(tmp_path), "main/fig5/m0_fig5_maps", "x/episode_000001.pt")
    _episode(tmp_path / "main/fig5/m0_fig5_maps/raw/x/episode_000001.pt", 2, np.ones((3, 3), int))
    with pytest.raises(SystemExit, match="expected 1"):
        fd.load_map(str(tmp_path), "main/fig5/m0_fig5_maps", "x/episode_000001.pt")
    _episode(tmp_path / "main/fig5/m0_fig5_maps/raw/x/episode_000002.pt", 1, np.ones((3, 3), int))
    with pytest.raises(SystemExit, match="expected 2"):
        fd.load_map(str(tmp_path), "main/fig5/m0_fig5_maps", "x/episode_000002.pt")
