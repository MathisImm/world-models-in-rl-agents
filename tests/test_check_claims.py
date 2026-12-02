"""check_claims reads typed numbers the way the paper writes them and catches a number that drifted."""
import importlib.util
import pathlib
import types


def _load():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "check_claims.py"
    spec = importlib.util.spec_from_file_location("check_claims", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_numbers_read_latex_signs_ranges_thousands_and_words():
    cc = _load()
    vals = lambda t: [v for v, _ in cc.numbers(t)]
    assert vals("$-$2.1 to $-$7.0") == [-2.1, -7.0]
    assert vals("1.4--5.5") == [1.4, 5.5]
    assert vals("+5 to +11") == [5, 11]
    assert vals("2{,}000") == [2000]
    assert vals("38 of 40") == [38, 40]
    assert vals("three") == [3]
    assert vals("No") == [0] and vals("none") == [0]
    assert vals("Nov") == [] and vals("noop") == []                 # only the whole word
    assert cc.check("No", [0]) is None and cc.check("No", [1]) is not None
    assert [p for _, p in cc.numbers("0.20--0.73")] == [2, 2]


def test_check_rounds_to_the_typed_decimals_and_catches_drift():
    cc = _load()
    assert cc.check("1.4--5.5", [1.449, 5.47]) is None
    assert cc.check("$-$8 to $-$22", [-22.4, -8.2]) is None      # order-free
    assert cc.check("0.20--0.73", [0.1946, 0.734]) is not None   # 0.19, not 0.20
    assert cc.check("1.65", [1.645]) is None                     # half-up on the decimal representation
    assert cc.check("1.3", [1.3, 2.8]) is not None               # a number missing from the text


def test_main_fails_on_an_unknown_key_and_on_a_mismatch(tmp_path, capsys):
    cc = _load()
    tex = tmp_path / "main.tex"
    tex.write_text("\\section{Results}\n by \\claim{k.ok}{1.4--5.5} and \\claim{k.bad}{3.2} and \\claim{k.none}{1}\n")
    cc._claims = lambda: types.SimpleNamespace(CLAIMS={"k.ok": ("", "", lambda r: [1.44, 5.5]),
                                                       "k.bad": ("", "", lambda r: [3.0])})
    assert cc.main(["--results", str(tmp_path), "--tex", str(tex)]) == 1
    out = capsys.readouterr().out
    assert "k.bad" in out and "k.none: not in claims.CLAIMS" in out and "k.ok" not in out.split("FAIL")[1]


def test_a_claim_broken_across_lines_leaves_no_loose_number():
    cc = _load()
    src = "intro\n\\section{Results}\nwe saw \\claim{k}{0.12 to\n0.34} and 0.56 here\n0.78 too\n\\section{Discussion}\n0.99"
    assert cc.unwrapped(src, "main.tex") == [(4, "0.56"), (5, "0.78")]


def test_only_computes_matching_claims_and_refuses_an_empty_match(tmp_path, capsys):
    cc = _load()
    tex = tmp_path / "t.tex"
    tex.write_text(r"\claim{s.param.broken_control}{1.5} and \claim{s.param.min_records}{100}")
    assert cc.main(["--results", str(tmp_path), "--tex", str(tex), "--only", "min_records"]) == 0
    assert "1 others not computed" in capsys.readouterr().out
    assert cc.main(["--results", str(tmp_path), "--tex", str(tex), "--only", "nothing_like_this"]) == 1
