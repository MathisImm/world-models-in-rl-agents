"""probe_tables marks cells with a withheld seed, shows absent cells as a dash and typesets negative gains."""
import importlib.util
import pathlib

import pandas as pd


def _load():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "probe_tables.py"
    spec = importlib.util.spec_from_file_location("probe_tables", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_withheld_seed_dagger_absent_dash_and_minus():
    pt = _load()
    cell = lambda m, age, mean, lo, hi, n: {"part": "position", "baseline": "frame", "map": m, "target": "position",
                                            "age": age, "mean": mean, "lo": lo, "hi": hi, "seeds": n,
                                            "err_c_x": 5.0, "err_shuffled_x": 6.0}
    d = pd.DataFrame([cell("structds_tiles0064", 8, 0.38, 0.37, 0.41, 5), cell("structds_tiles0064", 64, 0.08, 0.04, 0.11, 4),
                      cell("structds_tiles0064_nomem", 8, 0.0, -0.02, 0.01, 5)])
    tex = pt.tables(d, ("gain", "errors"))
    row64 = [l for l in tex.splitlines() if l.startswith("position & 64")][0]
    assert r"$^\dagger$" in row64 and row64.rstrip(r" \\").endswith("--")   # s64 lost a seed; memoryless absent
    row8 = [l for l in tex.splitlines() if l.startswith("position & 8")][0]
    assert "0.38 (.37--.41)" in row8 and "($-$.02--.01)" in row8
    assert "_other" not in tex   # no other-map cells, so no second column group


def test_a_target_no_map_of_a_group_has_gets_no_rows_there():
    pt = _load()
    cell = lambda m, t, age: {"part": "memory", "baseline": "buffer32", "map": m, "target": t, "age": age,
                              "mean": 0.2, "lo": 0.1, "hi": 0.3, "seeds": 5, "err_c_x": 3.0, "err_shuffled_x": 4.0}
    d = pd.DataFrame([cell("structds_tiles0064", "home_water", 16), cell("structds_tiles0064", "nearest_water", 16),
                      cell("structds_tiles0016", "nearest_water", 16)])
    tables = pt.tables(d, ("gain", "errors")).split(r"\begin{longtable}")[1:]   # gains and errors, each for both column groups
    main = [t for t in tables if "_other}" not in t]
    other = [t for t in tables if "_other}" in t]
    assert len(main) == len(other) == 2
    assert all("main water & 16" in t for t in main) and not any("main water" in t for t in other)   # only s64 has it
    assert all("nearest water & 16" in t for t in other)


def test_gains_only_typesets_no_error_tables():
    pt = _load()
    d = pd.DataFrame([{"part": "position", "baseline": "frame", "map": "structds_tiles0064", "target": "position",
                       "age": 8, "mean": 0.38, "lo": 0.37, "hi": 0.41, "seeds": 5, "err_c_x": 5.0,
                       "err_shuffled_x": 6.0}])
    tex = pt.tables(d, ("gain",))
    assert "tab:supp_probe_gain_frame" in tex and "errors" not in tex.split("Generated")[0].lower().replace(
        "the errors behind", "")


def test_kinds_must_be_gain_and_or_errors(tmp_path):
    pt = _load()
    for bad in ("gains", "gain,gain", ""):
        try:
            pt.main(["--results", str(tmp_path), "--out-tex", str(tmp_path / "t.tex"), "--kinds", bad])
        except SystemExit as e:
            assert "--kinds" in str(e)
        else:
            raise AssertionError(f"--kinds {bad!r} accepted")
