"""path_integration_summary.py: ranges over seeds, zero-excluding and null counts, and its refusals."""
import importlib.util
import pathlib

import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "path_integration_summary.py"
_spec = importlib.util.spec_from_file_location("path_integration_summary", _path)
pis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pis)

COLS = ["target", "analysis", "subset", "horizon", "steps", "lives", "confidence_cut", "regressor", "value", "share",
        "ci_low", "ci_high", "share_low", "share_high", "null_low", "null_high", "move_agreement", "tile_agreement"]


def table(tmp_path, seed, fav_value, fav_ci, mapname="structds_tiles0064", agreement=1.0):
    rows = [["spawn_offset", "step", "agree_obsview", 1, 100, 10, 0.6, "real", -0.3, 1.0, -0.35, -0.25, 0.9, 1.1,
             None, None, agreement, 1.0],
            ["spawn_offset", "step", "mismatch_obsblind", 1, 50, 10, 0.6, "favoured", fav_value, fav_value / -0.3,
             fav_ci[0], fav_ci[1], None, None, -0.01, 0.01, agreement, 1.0]]
    p = tmp_path / f"mt2_s64_{mapname}_s{seed}_002000.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(p, index=False)
    return str(p)


def test_ranges_and_counts_over_seeds(tmp_path):
    paths = [table(tmp_path, 1, -0.15, (-0.2, -0.1)), table(tmp_path, 2, -0.003, (-0.02, 0.01))]
    s = pis.summarise(pis.load(paths))
    r = s[(s.subset == "mismatch_obsblind") & (s.regressor == "favoured")].iloc[0]
    assert r.seeds == 2 and r.excludes_zero == 1 and r.outside_null == 1 and r.with_null == 2
    assert r.share_min == pytest.approx(0.01) and r.share_max == pytest.approx(0.5)
    assert "structured 64" in pis.report(s)


def test_refuses_failed_checks_and_duplicates(tmp_path):
    with pytest.raises(SystemExit):
        pis.load([table(tmp_path, 1, -0.1, (-0.2, 0.0), agreement=0.99)])
    p = table(tmp_path, 1, -0.1, (-0.2, 0.0))
    with pytest.raises(SystemExit):
        pis.load([p, p])
    bad = tmp_path / "other.csv"
    bad.write_text("x\n")
    with pytest.raises(SystemExit):
        pis.load([str(bad)])
