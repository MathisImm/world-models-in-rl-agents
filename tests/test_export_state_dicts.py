import importlib.util
import os

import pandas as pd
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location("export_state_dicts",
                                              os.path.join(REPO, "scripts", "mt2", "export_state_dicts.py"))
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

RUN = "mt2_s64_structds_tiles0064_s1"     # hidden 64
WIDE = "mt2_s64_structds_tiles0064_h256_s1"


def _pickle(tmp_path, run, update):
    """A network built from the run config with random weights, saved as training saves checkpoints."""
    net, _ = ex.build(os.path.join(REPO, ex.run_config(REPO, RUN)), str(tmp_path / "maps_src"))
    torch.manual_seed(0)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p))
    path = tmp_path / "pulled" / "runs" / run / f"model_{update:06d}.pt"
    path.parent.mkdir(parents=True)
    torch.save(net, path)
    return path


def _args(tmp_path, run, update):
    pd.DataFrame([(run, update, f"runs/{run}/model_{update:06d}.pt")],
                 columns=["run", "update", "checkpoint"]).to_csv(tmp_path / "list.csv", index=False)
    return ["--list", str(tmp_path / "list.csv"), "--pulled", str(tmp_path / "pulled"), "--repo", REPO,
            "--maps-dir", str(tmp_path / "maps"), "--out", str(tmp_path / "out")]


def test_exports_a_state_dict_that_rebuilds_the_network(tmp_path):
    src = _pickle(tmp_path, RUN, 7)
    assert ex.main(_args(tmp_path, RUN, 7)) == 0
    table = pd.read_csv(tmp_path / "out" / "CHECKPOINTS.csv")
    assert list(table.config) == [f"configs/mt2/sweep64/{RUN}.yaml"]
    assert table.checkpoint_sha256[0] == ex.sha256(src)
    saved = torch.load(tmp_path / "out" / RUN / "state_dict_000007.pt", weights_only=True)
    assert (saved["run"], saved["update"]) == (RUN, 7)
    original = torch.load(src, weights_only=False).state_dict()
    assert all(torch.equal(saved["state_dict"][k], v) for k, v in original.items())


def test_a_checkpoint_that_does_not_fit_its_config_fails(tmp_path):
    _pickle(tmp_path, WIDE, 5000)   # a hidden-64 network filed under a hidden-256 run
    with pytest.raises(SystemExit, match="does not fit the network of its config"):
        ex.main(_args(tmp_path, WIDE, 5000))


def test_a_missing_checkpoint_fails(tmp_path):
    (tmp_path / "pulled").mkdir()
    with pytest.raises(SystemExit, match="missing"):
        ex.main(_args(tmp_path, RUN, 2000))
