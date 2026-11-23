import json
import importlib.util
import pathlib

import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "edit_limit_shares.py"
_spec = importlib.util.spec_from_file_location("els", _path)
els = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(els)


def table(tmp_path, name, arms, ended, skipped, gaps=None):
    p = tmp_path / name
    cols = {"arm": arms, "hold_ended_at": ended, "other": 0}
    if gaps is not None:
        cols["shadow_gap_max"] = gaps
    pd.DataFrame(cols).to_csv(p, index=False)
    if skipped is not None:
        (tmp_path / (name + ".skipped.json")).write_text(json.dumps({"skipped_events": skipped, "max_whitened": 10.0}))
    return str(p)


def test_shares_per_network(tmp_path):
    table(tmp_path, "mt2_s64_structds_tiles0064_s1_002000_path_fade_shard1.csv",
          ["fade_000", "fade_100", "blind", "scramble"], [None, 3, None, None], 4)
    table(tmp_path, "mt2_s64_structds_tiles0064_s1_002000_path_fade_shard2.csv",
          ["fade_100", "fade_100", "blind", "fade_050"], [None, None, None, 7], 0)
    d, missing = els.collect([("a", str(tmp_path / "*.csv"))], "fail")
    net = els.per_network(d)
    assert len(net) == 1 and not missing
    r = net.iloc[0]
    assert r.events == 8 and r.skipped == 4
    assert r.skipped_share == pytest.approx(4 / 12)
    assert r.ended_share == pytest.approx(2 / 8)


def test_missing_skip_file(tmp_path):
    table(tmp_path, "mt2_s64_unstr_tiles0045_s2_001000_path_fade_shard1.csv", ["fade_000", "blind"], [None, None], 2)
    table(tmp_path, "mt2_s64_unstr_tiles0045_s2_001000_path_fade_shard2.csv", ["fade_000", "fade_100"], [None, 1], None)
    with pytest.raises(SystemExit):
        els.collect([("a", str(tmp_path / "*.csv"))], "fail")
    d, missing = els.collect([("a", str(tmp_path / "*.csv"))], "exclude")
    net = els.per_network(d)
    r = net.iloc[0]
    assert len(missing) == 1 and r.events == 4 and r.events_skipfile == 2
    assert r.skipped_share == pytest.approx(2 / 4)       # only the shard with a skip file
    assert r.ended_share == pytest.approx(1 / 4)          # every shard


def test_rejects_other_experiments(tmp_path):
    table(tmp_path, "mt2_s64_structds_tiles0064_s1_002000_position_hold16.csv", ["treated", "placebo"], [None, None], 0)
    with pytest.raises(SystemExit):
        els.collect([("a", str(tmp_path / "*.csv"))], "fail")


def test_shadow_share(tmp_path):
    table(tmp_path, "mt2_s64_structds_tiles0064_s3_002000_path_fade_shard1.csv",
          ["fade_000", "fade_000", "fade_000", "blind"], [None] * 4, 0, [2e-3, 1e-5, None, None])
    table(tmp_path, "mt2_s64_structds_tiles0064_s3_002000_path_fade_shard2.csv",
          ["fade_000", "fade_100"], [None, None], 0)                     # collected before the gap was logged
    d, _ = els.collect([("a", str(tmp_path / "*.csv"))], "fail")
    r = els.per_network(d).iloc[0]
    assert r.gap_measured == 2 and r.gap_flagged == 1 and r.shadow_share == pytest.approx(0.5)
    table(tmp_path, "mt2_s64_structds_tiles0064_s3_002000_path_fade_shard3.csv",
          ["fade_000", "blind"], [None, None], 0, [1e-5, 1e-5])          # a gap on an edited event is wrong
    with pytest.raises(SystemExit):
        els.collect([("a", str(tmp_path / "*.csv"))], "fail")
