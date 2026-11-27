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


def test_original_maps_only_where_used_and_one_table_per_baseline():
    pt = _load()
    cell = lambda m, b, t: {"part": "memory", "baseline": b, "map": m, "target": t, "age": 16,
                            "mean": 0.2, "lo": 0.1, "hi": 0.3, "seeds": 5, "err_c_x": 3.0, "err_shuffled_x": 4.0}
    d = pd.DataFrame([cell(m, b, "past_offset_8") for b in ("buffer8", "buffer32")
                      for m in ("structds_tiles0064", "orig_easy_h64")])
    tex = pt.tables(d, ("gain",))
    t8, t32 = tex.split(r"\begin{longtable}")[1:]
    assert "Easy (5)" in t8 and "Easy" not in t32          # the Original maps only beyond the last 8 views
    assert "not matched for trip length" in t8 and "_other" not in tex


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


def _fake(pt, monkeypatch, pools, c256):
    """seed_values with the rounds replaced: pools and c256 are lists of (run, age, gain) for the position part."""
    monkeypatch.setattr(pt, "ROUNDS", (("main", "act1", "pool", "r"),))
    monkeypatch.setattr(pt, "PARTS", (("position", "frame", "the current view", "frame"),))
    monkeypatch.setattr(pt, "_root", lambda results, section, place, item, folder: item)
    frame = lambda rows: pd.DataFrame([{"run": r, "age": a, "target": "position", "gain": g, "flag": ""}
                                       for r, a, g in rows])
    monkeypatch.setattr(pt, "_gains", lambda root, part, baseline: frame(pools if root == "pool" else c256).assign(
        part=part, baseline=baseline))


def test_control_at_256_comes_from_its_own_collection(monkeypatch):
    pt = _load()
    nm = "mt2_s64_structds_tiles0064_nomem_s1"
    _fake(pt, monkeypatch, [(nm, 8, 0.01), (nm, 256, float("nan")), ("mt2_s64_structds_tiles0064_s1", 256, 0.05)],
          [(nm, 256, 0.02)])
    v = pt.seed_values("R")
    got = v[(v.run == nm) & (v.age == 256)]
    assert len(got) == 1 and got.gain.iloc[0] == 0.02          # the 2,000 pool's fit at 256 is dropped
    assert len(v[(v.run == nm) & (v.age == 8)]) == 1           # other ages are kept
    assert len(v[v.run == "mt2_s64_structds_tiles0064_s1"]) == 1  # the trained agents at 256 are kept


def test_control_collection_with_other_fits_is_refused(monkeypatch):
    pt = _load()
    nm = "mt2_s64_structds_tiles0064_nomem_s1"
    _fake(pt, monkeypatch, [(nm, 8, 0.01)], [(nm, 128, 0.02)])
    try:
        pt.seed_values("R")
    except SystemExit as e:
        assert "other than the memoryless control at 256" in str(e)
    else:
        raise AssertionError("a control collection with an age-128 fit accepted")


def test_caption_explains_only_the_marks_the_table_uses():
    pt = _load()
    cell = lambda m, n: {"part": "position", "baseline": "frame", "map": m, "target": "position", "age": 8,
                         "mean": 0.38, "lo": 0.37, "hi": 0.41, "seeds": n, "err_c_x": 5.0, "err_shuffled_x": 6.0}
    plain = pt.tables(pd.DataFrame([cell("structds_tiles0064", 5)]), ("gain",))
    assert r"\dagger$:" not in plain and "--: no value" not in plain
    marked = pt.tables(pd.DataFrame([cell("structds_tiles0064", 5), cell("structds_tiles0064_nomem", 5),
                                     {**cell("structds_tiles0064", 4), "age": 64}]), ("gain",))
    assert r"$\dagger$: fewer seeds" in marked and "not probed at this age" in marked and "every seed" not in marked


def test_a_cell_with_every_seed_withheld_is_keyed_as_withheld():
    pt = _load()
    d = pd.DataFrame([{"part": "position", "baseline": "frame", "map": "structds_tiles0064", "target": "position",
                       "age": 8, "mean": 0.38, "lo": 0.37, "hi": 0.41, "seeds": 5, "err_c_x": 5.0, "err_shuffled_x": 6.0},
                      {"part": "position", "baseline": "frame", "map": "structds_tiles0064", "target": "position",
                       "age": 64, "seeds": 0}])
    tex = pt.tables(d, ("gain",))
    assert r"position & 64 & $<$100 " in tex and "every seed withheld" in tex and "not probed" not in tex


def test_longer_training_table_pairs_updates_per_map_and_marks_withheld():
    pt = _load()
    rows = [{"map": m, "target": "past_offset_32", "age": a, "update": u,
             "gain": float("nan") if (m == pt.COMPARE_MAPS[-1] and a == 64) else 0.1 + u / 1e5}
            for m in pt.COMPARE_MAPS for a in (32, 64) for u in (2000, 5000)]
    tex = pt.compare_table(pd.DataFrame(rows))
    assert tex.count("2{,}000 & 5{,}000") == 2 * len(pt.COMPARE_MAPS)   # both header copies of longtable
    row64 = [l for l in tex.splitlines() if l.startswith("32 steps back & 64")][0]
    assert row64.count(pt.WITHHELD) == 2 and "0.12 & 0.15" in row64     # the last map withheld at both updates
    assert "fewer than 100 test records" in tex
