"""matched_refit.py: the balanced draw takes the common count per bin, and a shrunk probe stays right in direction."""
import importlib.util
import pathlib

import numpy as np
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "matched_refit.py"
_spec = importlib.util.spec_from_file_location("matched_refit", _path)
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)


def test_balanced_take_draws_the_quota_of_every_bin_and_refuses_a_short_bin():
    rng = np.random.default_rng(0)
    bins = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    index = np.arange(9)
    got = mr.balanced_take(index, bins, {0: 2, 2: 3}, rng)
    assert sorted(np.bincount(bins[got], minlength=3).tolist()) == [0, 2, 3] and (bins[got] != 1).all()
    with pytest.raises(ValueError, match="bin 1"):
        mr.balanced_take(index, bins, {1: 3}, rng)


def test_direction_score_ignores_length_and_error_does_not():
    true = np.array([[10.0, 0.0], [0.0, -6.0]])
    shrunk = 0.4 * true
    err, within = mr.scores(shrunk, true)
    assert within == 1.0 and err > 3


def test_fit_predict_recovers_a_linear_offset():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((600, 5))
    y = x[:, :2] * 3.0
    pred = mr.fit_predict(x, y, np.arange(400), np.arange(400, 500), np.arange(500, 600))
    assert np.abs(pred - y[500:]).mean() < 0.1


def test_pool_mode_refuses_mixed_arguments_and_missing_pools(tmp_path):
    import pytest
    import yaml

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"basic": {"env": {"map_size": 64, "map_center": 32}}}))
    common = ["--config-path", str(cfg), "--target", "past_offset_8", "--fixed-age", "32", "--edges", "2,4",
              "--inputs", "c", "--split-seed", "0", "--seed", "0", "--out-csv", str(tmp_path / "o.csv")]
    with pytest.raises(SystemExit, match="not both"):
        mr.main(["--pool", f"a={tmp_path}", "--run", "r"] + common)
    with pytest.raises(SystemExit, match="no such pool"):
        mr.main(["--pool", f"a={tmp_path / 'missing'}"] + common)
    with pytest.raises(SystemExit, match="unique"):
        mr.main(["--pool", f"a={tmp_path}", "--pool", f"a={tmp_path}"] + common)


def test_bin_mean_gain_weights_bins_equally_and_refuses_missing_bins():
    import importlib.util, pathlib
    import pandas as pd
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "refit_summary.py"
    spec = importlib.util.spec_from_file_location("refit_summary", p)
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    rows = []
    for ckp, bins in ((100, {"0-2": (1.0, 2.0, 10), "2-5": (3.0, 4.0, 1000)}), (200, {"0-2": (1.0, 2.0, 10)})):
        for b, (e_c, e_s, n) in bins.items():
            rows += [dict(ckp=ckp, input="c+obs_hist8", mode="balanced", bin=b, n=n, error=e_c),
                     dict(ckp=ckp, input="c_shuffled+obs_hist8", mode="balanced", bin=b, n=n, error=e_s)]
    g = rs.bin_mean_gain(pd.DataFrame(rows), "obs_hist8").set_index("ckp")
    assert g.loc[100, "gain"] == pytest.approx((0.5 + 0.25) / 2)     # not weighted by the 10 against 1000 records
    assert pd.isna(g.loc[200, "gain"])
    assert rs.well_sampled_bins(pd.DataFrame(rows), "obs_hist8") == []      # 0-2 has 10 records, 2-5 lacks ckp 200
    g = rs.bin_mean_gain(pd.DataFrame(rows), "obs_hist8", bins=["0-2"]).set_index("ckp")
    assert g.loc[200, "gain"] == pytest.approx(0.5)
