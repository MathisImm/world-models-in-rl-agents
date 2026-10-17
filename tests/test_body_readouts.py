"""body_readouts gathers the body rows of the read-out scores per map, seed and state, and stops on a missing seed."""
import importlib.util
import pathlib

import pandas as pd
import pytest


def _load():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "body_readouts.py"
    spec = importlib.util.spec_from_file_location("body_readouts", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _write(root, maps=("structds_tiles0064", "structds_tiles0045", "unstr_tiles0064", "unstr_tiles0045"),
           seeds=(1, 2, 3, 4, 5)):
    for m in maps:
        for s in seeds:
            for state in ("c", "h"):
                rows = [{"run": f"mt2_s64_{m}_s{s}", "ckp": 2000, "record_set": "sampled", "input": state, "target": t,
                         "split_seed": 0, "metric": k, "value": v, "n_train": 10, "n_test": 5, "selected": "lambda=1"}
                        for t in ("hp", "food", "water", "past_offset_8")
                        for k, v in (("r2", 0.6 + 0.01 * s), ("error", 10.0 + s), ("constant_predictor_error", 25.0),
                                     ("edit_norm", 3.0))]
                d = root / f"dir{s % 2}"
                d.mkdir(exist_ok=True)
                pd.DataFrame(rows).to_csv(d / f"mt2_s64_{m}_s{s}_readout_{state}.csv", index=False)


def test_rows_keep_the_body_scores_and_the_table_spans_the_seeds(tmp_path):
    br = _load()
    _write(tmp_path)
    r = br.rows(str(tmp_path))
    assert set(r.target) == {"hp", "food", "water"} and set(r.metric) == set(br.METRICS)
    assert len(r) == 4 * 5 * 2 * 3 * 3
    t = br.tex(r)
    assert "0.61--0.65 & 11.0--15.0 & 0.61--0.65 & 11.0--15.0 & 25.0" in t


def test_a_missing_seed_stops(tmp_path):
    br = _load()
    _write(tmp_path, seeds=(1, 2, 3, 4))
    with pytest.raises(SystemExit, match="seeds"):
        br.rows(str(tmp_path))
