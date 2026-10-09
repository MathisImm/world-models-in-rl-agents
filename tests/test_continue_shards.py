import importlib.util
import pathlib

import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "cluster" / "continue_shards.py"
spec = importlib.util.spec_from_file_location("continue_shards", _path)
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

SUBMIT = ("/usr/bin/sbatch -M tinyfat --parsable --job-name=pf_B2_4 scripts/cluster/mt2_intervene_tinyfat.slurm "
          "--experiment fade --episodes 2500 --collection-seed 3214 --out-csv /w/iv/run_path_fade_shard4.csv")


def test_continuation_keeps_the_design_and_starts_where_the_job_stopped():
    args, new = cs.continuation(SUBMIT, 1014, 2500, "/w/iv/run_path_fade_shard4.csv")
    assert new == "/w/iv/run_path_fade_shard4_from1014.csv"
    assert args[:2] == ["--experiment", "fade"] and "--collection-seed" in args
    assert args[args.index("--out-csv") + 1] == new and args[-2:] == ["--first-episode", "1014"]


def test_continuation_refuses_mismatches():
    with pytest.raises(ValueError, match="disagree"):
        cs.continuation(SUBMIT, 1014, 2000, "/w/iv/run_path_fade_shard4.csv")
    with pytest.raises(ValueError, match="nothing to continue"):
        cs.continuation(SUBMIT, 2500, 2500, "/w/iv/run_path_fade_shard4.csv")
    with pytest.raises(ValueError, match="itself a continuation"):
        cs.continuation(SUBMIT + " --first-episode 3", 1014, 2500, "/w/iv/run_path_fade_shard4.csv")
    with pytest.raises(ValueError, match="not an intervention job"):
        cs.continuation("sbatch x.slurm --episodes 3", 1, 3, "/w/x.csv")


ARGS = ["--experiment", "fade", "--episodes", "2500", "--collection-seed", "3214", "--out-csv",
        "/w/iv/run_path_fade_shard4.csv"]


def _log(tmp_path, lines):
    p = tmp_path / "intervene_pf_B2_4_77.log"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_resume_continues_a_stopped_job_from_its_log(tmp_path):
    log = _log(tmp_path, ["host=x", "episode 0: 3 events so far (1.0 s)", "episode 1013: 900 events so far (9 s)"])
    args, new = cs.resume(log, ARGS)
    assert new == "/w/iv/run_path_fade_shard4_from1014.csv" and args[-2:] == ["--first-episode", "1014"]


def test_resume_leaves_a_finished_job(tmp_path):
    log = _log(tmp_path, ["episode 2499: 2000 events so far (9 s)", "2000 events -> /w/iv/run_path_fade_shard4.csv"])
    assert cs.resume(log, ARGS) is None


def test_resume_refuses_a_missing_log_or_no_episode(tmp_path):
    with pytest.raises(SystemExit, match="no log"):
        cs.resume(str(tmp_path / "absent.log"), ARGS)
    with pytest.raises(SystemExit, match="no episode"):
        cs.resume(_log(tmp_path, ["host=x"]), ARGS)


def test_resume_cli_prints_args_and_the_line_shard_status_reads(tmp_path, capsys):
    log = _log(tmp_path, ["episode 1013: 900 events so far (9 s)"])
    assert cs.main(["--resume-from-log", log, "--"] + ARGS) == 0
    out = capsys.readouterr()
    assert out.out.splitlines()[-2:] == ["--first-episode", "1014"]
    assert f"continuation of {log}: episodes 1014-2499 -> /w/iv/run_path_fade_shard4_from1014.csv" in out.err
    log2 = _log(tmp_path, ["2000 events -> /w/iv/run_path_fade_shard4.csv"])
    assert cs.main(["--resume-from-log", log2, "--"] + ARGS) == 0
    out = capsys.readouterr()
    assert out.out == "" and "nothing to continue" in out.err
