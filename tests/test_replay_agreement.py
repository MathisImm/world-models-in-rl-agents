import importlib.util
import pathlib

import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "replay_agreement.py"
_spec = importlib.util.spec_from_file_location("replay_agreement", _path)
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)


def write(path, ok):
    pd.DataFrame({"arm": ["treated"] * len(ok), "replay_prefix_ok": ok}).to_csv(path, index=False)


def test_a_shard_and_its_continuation_are_one_run(tmp_path):
    write(tmp_path / "mt2_s64_structds_tiles0064_s1_002000_water_thirst_lead12.csv", [1, 1, 0, 1])
    write(tmp_path / "mt2_s64_structds_tiles0064_s1_002000_water_thirst_lead12_from900.csv", [1, 0])
    write(tmp_path / "mt2_s64_unstr_tiles0045_s2_002000_water_thirst_lead12.csv", [1, 1])
    out = ra.collect([("a", str(tmp_path / "*.csv"))])
    assert len(out) == 2
    r = out.set_index("run").loc["mt2_s64_structds_tiles0064_s1"]
    assert r.files == 2 and r.events == 6 and r.agreed_share == pytest.approx(4 / 6)


def test_a_table_without_the_replay_column_stops(tmp_path):
    pd.DataFrame({"arm": ["treated"]}).to_csv(tmp_path / "mt2_s64_structds_tiles0064_s1_002000_water_thirst_lead12.csv",
                                              index=False)
    with pytest.raises(SystemExit):
        ra.collect([("a", str(tmp_path / "*.csv"))])
    write(tmp_path / "mt2_s64_structds_tiles0064_s1_002000_water_thirst_lead12.csv", [1, None])
    with pytest.raises(SystemExit):
        ra.collect([("a", str(tmp_path / "*.csv"))])
