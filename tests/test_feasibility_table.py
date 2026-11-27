import csv
import importlib.util
import pathlib

import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "feasibility_table.py"
_spec = importlib.util.spec_from_file_location("feasibility_table", _path)
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)

COUNTS = {"steps": (1000, ""), "steps_water_in_view": (250, ""), "thirsty_water_4_8": (30, "50.000"),
          "returns": (12, "20.000"), "lives": (100, ""), "lives_age_128": (40, ""), "median_life_steps": (97.5, "")}


def _write(d, run, drop=()):
    with open(d / f"{run}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "episodes", "count", "n", "per_1000_episodes"])
        for k, (n, rate) in COUNTS.items():
            if k not in drop:
                w.writerow([run, 600, k, n, rate])


def test_rows_and_tex(tmp_path):
    runs = ["mt2_s64_structds_tiles0064_s1", "mt2_s64_unstr_tiles0256_s1"]
    for r in runs:
        _write(tmp_path, r)
    rows = ft.table_rows(tmp_path, runs, ["mt2_s64_structds_tiles0064_s1"])
    assert [r["map"] for r in rows] == ["structured 64", "unstructured 256"]
    assert rows[0]["chosen"] and not rows[1]["chosen"]
    assert rows[0]["in_view"] == pytest.approx(25.0) and rows[0]["age128"] == pytest.approx(40.0)
    assert rows[0]["thirsty"] == pytest.approx(50.0) and rows[0]["life"] == pytest.approx(97.5)
    out = tmp_path / "t.tex"
    ft.write_tex(rows, out)
    text = out.read_text()
    assert "\\textbf{structured 64} & 25 & 98 & 50 & 20 & 40" in text
    assert "unstructured 256 & 25" in text and "\\textbf{unstructured 256}" not in text


def test_missing_count_raises(tmp_path):
    _write(tmp_path, "mt2_s64_structds_tiles0064_s1", drop=("returns",))
    with pytest.raises(SystemExit, match="counts missing"):
        ft.table_rows(tmp_path, ["mt2_s64_structds_tiles0064_s1"], [])


def test_chosen_must_be_listed_and_run_must_exist(tmp_path):
    with pytest.raises(SystemExit, match="not in --runs"):
        ft.table_rows(tmp_path, ["mt2_s64_structds_tiles0064_s1"], ["mt2_s64_unstr_tiles0045_s1"])
    with pytest.raises(SystemExit, match="missing"):
        ft.table_rows(tmp_path, ["mt2_s64_structds_tiles0064_s1"], [])


def test_pilot_is_not_a_map_type():
    with pytest.raises(SystemExit, match="not a sweep run"):
        ft.map_label("pilot_m64_struct_tiles0063_s1")


def test_caption_episodes_and_mixed_episodes_raise(tmp_path):
    runs = ["mt2_s64_structds_tiles0064_s1", "mt2_s64_unstr_tiles0256_s1"]
    for r in runs:
        _write(tmp_path, r)
    rows = ft.table_rows(tmp_path, runs, [])
    out = tmp_path / "t.tex"
    ft.write_tex(rows, out)
    assert "600 episodes per map" in out.read_text()
    rows[1]["episodes"] = 1200
    with pytest.raises(SystemExit, match="different episode numbers"):
        ft.write_tex(rows, out)
