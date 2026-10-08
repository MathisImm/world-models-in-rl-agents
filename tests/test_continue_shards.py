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
