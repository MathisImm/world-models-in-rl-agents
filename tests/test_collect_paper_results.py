import csv
import importlib.util
import pathlib

import pytest

_dir = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis"
_repo = pathlib.Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _manifest(tmp_path, rows):
    p = tmp_path / "m.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_module("collect_paper_results").COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return str(p)


def _row(item, files, exclude="", section="main", status="ready", summaries=""):
    return {"item": item, "section": section, "place": "act1", "tree": "I.1", "claim": "c", "files": files,
            "exclude": exclude, "summaries": summaries, "status": status}


def test_assign_owns_each_file_once_and_applies_excludes(tmp_path):
    cp = _module("collect_paper_results")
    rows = cp.read_manifest(_manifest(tmp_path, [
        _row("a", "x/*.csv; y/*.txt", exclude="x/bad.csv"), _row("b", "z/*.csv")]))
    listing = ["a\t0\t5\tx/good.csv", "a\t0\t1\tx/bad.csv", "a\t0\t9\tx/pred.npz", "a\t1\t2\ty/log.txt", "b\t0\t3\tz/r.csv"]
    files, sizes = cp.assign(rows, listing)
    assert files == {"a": ["x/good.csv", "y/log.txt"], "b": ["z/r.csv"]}
    assert sizes["x/good.csv"] == 5
    raw = tmp_path / "raw"
    (raw / "x").mkdir(parents=True)
    (raw / "x" / "good.csv").write_text("12345")
    (raw / "z").mkdir()
    (raw / "z" / "r.csv").write_text("1")
    assert cp.incomplete(str(raw), ["x/good.csv", "y/log.txt", "z/r.csv"], sizes) == ["y/log.txt", "z/r.csv"]


def test_overlap_empty_pattern_and_bad_manifest_raise(tmp_path):
    cp = _module("collect_paper_results")
    rows = cp.read_manifest(_manifest(tmp_path, [_row("a", "x/*.csv"), _row("b", "x/r*.csv")]))
    with pytest.raises(ValueError, match="claimed by a and b"):
        cp.assign(rows, ["a\t0\t1\tx/r.csv", "b\t0\t1\tx/r.csv"])
    with pytest.raises(ValueError, match="matches no"):
        cp.assign(rows, ["a\t0\t1\tx/r.csv"])
    with pytest.raises(ValueError, match="appears twice"):
        cp.read_manifest(_manifest(tmp_path, [_row("a", "x"), _row("a", "y")]))
    with pytest.raises(ValueError, match="not allowed"):
        cp.read_manifest(_manifest(tmp_path, [_row("a", "x", section="supplement")]))


def test_expand_substitutes_raw_and_other_items():
    cp = _module("collect_paper_results")
    cmd = cp.expand("{A}/seed_summary.py --root {raw}/p --other {raw:b}/q", "/d/a/raw", {"b": "/d/b/raw"}, "/r/an")
    assert "/r/an/seed_summary.py --root /d/a/raw/p --other /d/b/raw/q" in cmd
    with pytest.raises(ValueError, match="unknown item"):
        cp.expand("{raw:zz}/x", "/d/a/raw", {}, "/r/an")


def test_the_paper_manifest_parses():
    cp = _module("collect_paper_results")
    rows = cp.read_manifest(str(_repo / "paper" / "results_manifest.csv"))
    assert {r["section"] for r in rows} == {"main", "appendix"}
    assert all(r["patterns"] for r in rows)
