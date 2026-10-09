import importlib.util
import pathlib

import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "water_fade_training.py"
spec = importlib.util.spec_from_file_location("water_fade_training", _path)
wft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wft)


def _shard(path, run, ckp):
    pd.DataFrame({"run": [run, run], "ckp": [ckp, ckp], "episode": [0, 1]}).to_csv(path, index=False)
    return str(path)


def test_groups_by_the_run_and_checkpoint_stored_in_the_shard(tmp_path):
    a = _shard(tmp_path / "a.csv", "r_s1", 1000)
    b = _shard(tmp_path / "b.csv", "r_s1", 1000)
    c = _shard(tmp_path / "c.csv", "r_s1", 2000)
    g = wft.groups([a, b, c])
    assert g == {("r_s1", 1000): [a, b], ("r_s1", 2000): [c]}


def _summary(drop=None):
    rows = []
    for metric in ("drank", "toward_own"):
        rows.append(dict(metric=metric, arm="fade_000", value=0.8, ci_low=float("nan"), ci_high=float("nan"),
                         events=5000))
        for arm in wft.ARMS.values():
            if (metric, arm) != drop:
                rows.append(dict(metric=metric, arm=arm, value=-0.02, ci_low=-0.03, ci_high=-0.01, events=5000))
    return pd.DataFrame(rows)


def test_row_in_points_and_share_as_fraction():
    r = wft.row(_summary(), "r_s1", 1000, 8)
    assert r["events"] == 5000 and r["drank_unedited"] == pytest.approx(80.0)
    assert r["drank_slope"] == pytest.approx(-2.0) and r["drank_share"] == pytest.approx(-0.02)
    assert r["heading_blind_lo"] == pytest.approx(-3.0)


def test_row_refuses_a_missing_arm_but_not_a_missing_share():
    with pytest.raises(SystemExit, match="blind - fade_000"):
        wft.row(_summary(drop=("drank", "blind - fade_000")), "r_s1", 1000, 8)
    r = wft.row(_summary(drop=("toward_own", "share accounted (scramble floor)")), "r_s1", 1000, 8)
    assert "heading_share" not in r


def test_exclude_that_matches_nothing_stops(tmp_path):
    a = _shard(tmp_path / "a.csv", "r_s1", 1000)
    with pytest.raises(SystemExit, match="matched no shard"):
        wft.main([a, "--exclude", "shard3"])
