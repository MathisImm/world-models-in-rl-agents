"""The two formatting rules the generated supplement tables rest on."""
import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "mt2" / "paper_tables.py"
_spec = importlib.util.spec_from_file_location("paper_tables", _path)
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)


def test_seeds_with_the_same_update_merge_only_when_consecutive():
    assert pt.seeds_cell({1: 5000, 2: 2000, 3: 2000, 4: 2000, 5: 2000}) == "1: 5{,}000; 2--5: 2{,}000"
    assert pt.seeds_cell({1: 4679, 2: 1266, 3: 2000, 4: 2000, 5: 1922}) == "1: 4{,}679; 2: 1{,}266; 3--4: 2{,}000; 5: 1{,}922"


def test_numbers_read_from_yaml_strings_and_small_values_in_powers_of_ten():
    assert pt.num("1.5e-4") == "$1.5\\times 10^{-4}$"
    assert pt.num(65536) == "65{,}536"
    assert pt.num(0.33) == "0.33"
