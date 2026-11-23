import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "figures"))
import figdata_units as fu   # noqa: E402  (by name, as the scripts import it: the worker pool pickles by name)


def draws(rng, n):
    return pd.DataFrame({"x": rng.normal(size=n)})


def test_unit_rng_depends_on_key_only():
    a = fu.unit_rng(("path", "a.csv")).normal(size=5)
    b = fu.unit_rng(("path", "a.csv")).normal(size=5)
    c = fu.unit_rng(("path", "b.csv")).normal(size=5)
    assert (a == b).all() and not (a == c).all()


def test_results_do_not_depend_on_order_or_workers():
    units = [fu.Unit(("u", i), draws, n=4) for i in range(6)]
    serial = fu.compute(units, 1)
    reverse = fu.compute(units[::-1], 1)
    parallel = fu.compute(units, 3)
    for u in units:
        assert serial[u.key].equals(reverse[u.key]) and serial[u.key].equals(parallel[u.key])


def test_shared_key_is_computed_once_and_must_agree():
    out = fu.compute([fu.Unit(("u",), draws, n=3), fu.Unit(("u",), draws, n=3)], 1)
    assert len(out) == 1
    with pytest.raises(ValueError):
        fu.compute([fu.Unit(("u",), draws, n=3), fu.Unit(("u",), draws, n=4)], 1)


def test_only_builds_the_named_outputs(tmp_path):
    shared = fu.Unit(("shared",), draws, n=2)
    outputs = {"a": ([shared], lambda r: r[shared.key]),
               "b": ([shared, fu.Unit(("b",), draws, n=2)], lambda r: pd.concat(list(r.values())))}
    fu.build(outputs, fu.parse_args("x", ["--results", "r", "--out-dir", str(tmp_path), "--all", "--workers", "1"]))
    whole = pd.read_csv(tmp_path / "a.csv")
    (tmp_path / "a.csv").unlink()
    fu.build(outputs, fu.parse_args("x", ["--results", "r", "--out-dir", str(tmp_path), "--only", "a", "--workers", "1"]))
    assert pd.read_csv(tmp_path / "a.csv").equals(whole)     # alone, the same draws as with every output
    with pytest.raises(SystemExit):
        fu.build(outputs, fu.parse_args("x", ["--results", "r", "--out-dir", str(tmp_path), "--only", "c",
                                              "--workers", "1"]))
