"""check_claims reads typed numbers the way the paper writes them and catches a number that drifted."""
import csv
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


def test_write_claims_lists_each_claim_with_its_section_and_printed_text(tmp_path, capsys):
    cc = _load()
    tex = tmp_path / "main.tex"
    tex.write_text("\\section*{Main}\nintro\n\\section{Results}\n\\subsection{Act one}\nfell from \\claim{k.a}{$-$0.12--0.34}"
                   " in \\claim{k.b}{2{,}254} runs, \\claim{k.c}{56\\,\\%}\n\\section{Discussion}\n")
    cc._claims = lambda: types.SimpleNamespace(CLAIMS={"k.a": ("", "", lambda r: [-0.12, 0.34]),
                                                       "k.b": ("", "", lambda r: [2254]),
                                                       "k.c": ("", "", lambda r: [56.2])})
    out = tmp_path / "claims.csv"
    assert cc.main(["--results", str(tmp_path), "--tex", str(tex), "--write-claims", str(out)]) == 0
    rows = list(csv.DictReader(open(out)))
    assert [(r["document"], r["section"], r["key"]) for r in rows] == [("main", "Results > Act one", "k.a")] + \
        [("main", "Results > Act one", k) for k in ("k.b", "k.c")]
    assert [r["text"] for r in rows] == ["\u22120.12\u20130.34", "2,254", "56\u2009%"]
    assert cc.main(["--results", str(tmp_path), "--claims", str(out)]) == 0      # the list checks as the sources do
    cc._claims = lambda: types.SimpleNamespace(CLAIMS={"k.a": ("", "", lambda r: [-0.12, 0.35]),
                                                       "k.b": ("", "", lambda r: [2254]),
                                                       "k.c": ("", "", lambda r: [56.2])})
    capsys.readouterr()
    assert cc.main(["--results", str(tmp_path), "--claims", str(out)]) == 1      # a drifted number fails from the list
    assert "k.a" in capsys.readouterr().out


def test_write_claims_refuses_a_failing_check_and_unknown_latex(tmp_path):
    cc = _load()
    tex = tmp_path / "main.tex"
    out = tmp_path / "claims.csv"
    cc._claims = lambda: types.SimpleNamespace(CLAIMS={"k.a": ("", "", lambda r: [1.0])})
    tex.write_text("\\section{Results}\n\\claim{k.a}{2.0}\n")
    assert cc.main(["--results", str(tmp_path), "--tex", str(tex), "--write-claims", str(out)]) == 1
    assert not out.exists()
    tex.write_text("\\section{Results}\n\\claim{k.a}{1.0$\\pm$}\n")
    assert cc.main(["--results", str(tmp_path), "--tex", str(tex), "--write-claims", str(out)]) == 1
    assert not out.exists()


def test_a_claims_list_needs_its_columns(tmp_path):
    cc = _load()
    bad = tmp_path / "claims.csv"
    bad.write_text("key,text\nk.a,1.0\n")
    try:
        cc.list_claims(str(bad))
    except ValueError as e:
        assert "columns" in str(e)
    else:
        raise AssertionError("a list without its columns was read")
