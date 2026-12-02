import csv
import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_source_data", ROOT / "scripts" / "release" / "build_source_data.py")
bsd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bsd)

COLUMNS = ["item", "section", "place", "claim", "files", "exclude", "summaries", "status"]
SECRET = "SECRETUSER"


def _git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "a.txt").write_text("a")
    subprocess.run(git + ["add", "a.txt"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "a"], check=True)
    full = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    return repo, full


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _tree(tmp_path, short, summary_text="python seed_summary.py --root raw\n", pull_commit=None):
    """A results folder with one main item (raw + summary), figdata, textdata and top-level files."""
    res = tmp_path / "paper_results"
    raw = res / "main" / "act1" / "m1_x" / "raw" / f"probe_round_{short}" / "age_16"
    raw.mkdir(parents=True)
    data = b"a,b\n1,2\n"
    (raw / "results.csv").write_bytes(data)
    plain = res / "main" / "act1" / "m1_x" / "raw" / "plain"
    plain.mkdir(parents=True)
    (plain / "x.csv").write_bytes(b"x\n")
    summ = res / "main" / "act1" / "m1_x" / "summary"
    summ.mkdir()
    (summ / "01.txt").write_text(summary_text)
    (res / "figdata" / "act1").mkdir(parents=True)
    (res / "figdata" / "act1" / "b_age.csv").write_text("age\n16\n")
    (res / "textdata").mkdir()
    (res / "textdata" / "gates.csv").write_text("g\n1\n")
    with open(res / "CHECKSUMS.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "path", "bytes", "sha256"])
        w.writerow(["m1_x", f"probe_round_{short}/age_16/results.csv", len(data), _sha(data)])
        w.writerow(["m1_x", "plain/x.csv", 2, _sha(b"x\n")])
    with open(res / "MANIFEST.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS + ["files_count", "bytes", "pulled_at", "repo_commit", "summaries"])
        w.writerow(["m1_x", "main", "act1", "c", "p/*.csv", "", "s", "ready", 2, 10, "t", pull_commit or short,
                    "01.txt"])
    manifest = tmp_path / "results_manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerow(["m1_x", "main", "act1", "c", "p/*.csv", "", "s", "ready"])
    return res, manifest


def _run(res, manifest, repo, out, *extra):
    return bsd.main(["--results", str(res), "--manifest", str(manifest), "--repo", str(repo), "--out", str(out),
                     "--forbid", SECRET, "--archive-by", "item", "--workers", "2", *extra])


def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_list_only_records_commits_and_checksums(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7])
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--list-only") == 0
    rows = {r["path"]: r for r in _rows(out / "deposit_manifest.csv")}
    raw = rows[f"main/act1/m1_x/raw/probe_round_{full[:7]}/age_16/results.csv"]
    assert raw["commit_full"] == full and raw["commit"] == full[:7]
    assert raw["archive"] == "main_act1_m1_x" and raw["sha256"] == _sha(b"a,b\n1,2\n")
    assert rows["main/act1/m1_x/raw/plain/x.csv"]["commit"] == ""
    assert rows["main/act1/m1_x/summary/01.txt"]["commit_full"] == full
    assert rows["figdata/act1/b_age.csv"]["archive"] == "figdata"
    assert rows["CHECKSUMS.csv"]["archive"] == "" and rows["CHECKSUMS.csv"]["section"] == "top-level"
    assert _rows(out / "deposit_problems.csv") == []
    assert not (out / "files").exists()


def test_problems_fail_loudly_and_block_the_copy(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7], summary_text=f"--root /x/{SECRET}/raw\n", pull_commit="deadbee")
    (res / "stray").mkdir()
    (res / "main" / "act1" / "m1_x" / "raw" / "plain" / "x.csv").write_bytes(b"changed\n")
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--copy") == 1
    problems = {(p["path"], p["problem"]) for p in _rows(out / "deposit_problems.csv")}
    assert ("stray", "unexpected directory in the results folder") in problems
    assert ("main/act1/m1_x/raw/plain/x.csv", "size or sha256 differs from CHECKSUMS.csv") in problems
    assert ("main/act1/m1_x/summary/01.txt", "holds a forbidden text") in problems
    assert any(p == "main/act1/m1_x/summary/01.txt" and "deadbee" in q for p, q in problems)
    assert not (out / "files").exists()
    assert SECRET not in (out / "deposit_problems.csv").read_text()
    assert SECRET not in (out / "deposit_manifest.csv").read_text()


def test_rewrite_cleans_the_copy_only(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7], summary_text=f"--root /x/{SECRET}/raw\n")
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--copy", "--rewrite", f"/x/{SECRET}=<RESULTS>") == 0
    copied = out / "files" / "main" / "act1" / "m1_x" / "summary" / "01.txt"
    assert copied.read_text() == "--root <RESULTS>/raw\n"
    assert SECRET in (res / "main" / "act1" / "m1_x" / "summary" / "01.txt").read_text()
    row = {r["path"]: r for r in _rows(out / "deposit_manifest.csv")}["main/act1/m1_x/summary/01.txt"]
    assert row["rewritten"] == "yes" and row["sha256"] == _sha(copied.read_bytes())


def test_missing_item_folder_and_nonempty_out(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7])
    with open(manifest, "a", newline="") as fh:
        csv.writer(fh).writerow(["m1_y", "main", "act1", "c", "p/*.csv", "", "s", "ready"])
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--list-only") == 1
    assert ("main/act1/m1_y", "results manifest item without its folder") in {
        (p["path"], p["problem"]) for p in _rows(out / "deposit_problems.csv")}
    with pytest.raises(SystemExit, match="not an empty folder"):
        _run(res, manifest, repo, out, "--list-only")


def test_skip_unpulled_lists_leftovers(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7])
    (res / "main" / "act1" / "m1_x" / "raw" / "plain" / "old.csv").write_bytes(b"old\n")
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--list-only") == 1
    assert ("main/act1/m1_x/raw/plain/old.csv", "raw file without a row in CHECKSUMS.csv") in {
        (p["path"], p["problem"]) for p in _rows(out / "deposit_problems.csv")}
    out2 = tmp_path / "stage2"
    assert _run(res, manifest, repo, out2, "--copy", "--skip-unpulled") == 0
    assert [r["path"] for r in _rows(out2 / "deposit_excluded.csv")] == ["main/act1/m1_x/raw/plain/old.csv"]
    assert not (out2 / "files" / "main" / "act1" / "m1_x" / "raw" / "plain" / "old.csv").exists()
    assert (out2 / "files" / "main" / "act1" / "m1_x" / "raw" / "plain" / "x.csv").exists()


def test_include_extra_and_commit_map(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7])
    keep = [f"main/act1/m1_x/raw/probe_round_{full[:7]}/age_16/results.csv", "main/act1/m1_x/summary/01.txt",
            "figdata/act1/b_age.csv", "MANIFEST.csv"]
    include = tmp_path / "include.csv"
    with open(include, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path"])
        w.writerows([[p] for p in keep])
    extra = tmp_path / "collection_sources.csv"
    extra.write_text("root,run\nr,x\n")
    cmap = tmp_path / "commit_map.csv"
    cmap.write_text(f"commit,commit_public\n{full},{'b' * 40}\n")
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--copy", "--include", str(include), "--extra",
                f"collection_sources.csv={extra}", "--commit-map", str(cmap)) == 0
    rows = {r["path"]: r for r in _rows(out / "deposit_manifest.csv")}
    assert set(rows) == set(keep) | {"collection_sources.csv"}
    assert rows[keep[0]]["commit_public"] == "b" * 40 and rows[keep[1]]["commit_public"] == "b" * 40
    assert rows["collection_sources.csv"]["commit_public"] == ""
    assert (out / "files" / "collection_sources.csv").read_text() == "root,run\nr,x\n"
    excluded = {r["path"]: r["reason"] for r in _rows(out / "deposit_excluded.csv")}
    assert excluded["main/act1/m1_x/raw/plain/x.csv"] == "not read by a reported result"
    assert not (out / "files" / "main" / "act1" / "m1_x" / "raw" / "plain").exists()


def test_include_unknown_path_and_unmapped_commit_are_problems(tmp_path):
    repo, full = _git_repo(tmp_path)
    res, manifest = _tree(tmp_path, full[:7])
    include = tmp_path / "include.csv"
    include.write_text(f"path\nmain/act1/m1_x/raw/probe_round_{full[:7]}/age_16/results.csv\nnot/there.csv\n")
    cmap = tmp_path / "commit_map.csv"
    cmap.write_text(f"commit,commit_public\n{'a' * 40},{'b' * 40}\n")
    out = tmp_path / "stage"
    assert _run(res, manifest, repo, out, "--list-only", "--include", str(include), "--commit-map", str(cmap)) == 1
    problems = {(p["path"], p["problem"]) for p in _rows(out / "deposit_problems.csv")}
    assert ("not/there.csv", "--include path is not a file of the results folder") in problems
    assert any("has no snapshot in --commit-map" in q for _, q in problems)
