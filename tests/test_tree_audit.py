import importlib.util
import json
import pathlib

_dir = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TREE = {"nodes": [{"id": "I", "title": "act", "children": [
    {"id": "I.1", "status": "done", "where": "probe_round_abc_1234567", "note": "gain 0.4",
     "scripts": ["scripts/analysis/tree_audit.py"]},
    {"id": "I.2", "status": "done", "where": "", "note": "x", "scripts": ["scripts/analysis/missing.py"]},
    {"id": "I.3", "status": "running", "title": "a curve"},
    {"id": "I.4", "status": "rejected"},
    {"id": "I.5", "status": "maybe"},
    {"id": "P.1", "status": "done", "note": "relative gain"},
]}]}


def test_audit_flags_incomplete_leaves_and_lists_open_items():
    ta = _module("tree_audit")
    repo = pathlib.Path(__file__).resolve().parents[1]
    problems, open_items = ta.audit(TREE, repo, existing={"probe_round_abc_1234567"})
    msgs = {(i, m) for i, m in problems}
    assert ("I.2", "done without where") in msgs
    assert ("I.2", "script scripts/analysis/missing.py not in the repo") in msgs
    assert ("I.4", "rejected without a note saying why") in msgs
    assert any(i == "I.5" and "not one of" in m for i, m in problems)
    assert not any(i in ("I.1", "P.1") for i, _ in problems)
    assert [i for i, _ in open_items] == ["I.3"]


def test_missing_result_folder_is_a_problem_and_no_listing_is_not_a_pass(tmp_path, capsys):
    ta = _module("tree_audit")
    repo = pathlib.Path(__file__).resolve().parents[1]
    problems, _ = ta.audit(TREE, repo, existing=set())
    assert ("I.1", "result folder probe_round_abc_1234567 not in the listing") in problems
    path = tmp_path / "progress.json"
    path.write_text(json.dumps(TREE))
    assert ta.main([str(path), "--repo", str(repo)]) == 1
    assert "result folders: not checked" in capsys.readouterr().out
