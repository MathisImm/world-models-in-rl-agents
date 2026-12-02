import importlib.util
import os

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "collection_sources", os.path.join(HERE, "..", "scripts", "analysis", "collection_sources.py"))
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

W = "/work/mt2"
POOL = f"{W}/seeds2000_x/activations/episodes/mt2_a_s1_002000/pool"


def _setup(tmp_path, jobs, used, listed):
    (tmp_path / "jobs.psv").write_text("".join(f"{i}|j{i}|COMPLETED|{line}\n" for i, line in enumerate(jobs)))
    pd.DataFrame(used, columns=["path", "main"]).to_csv(tmp_path / "used.csv", index=False)
    (tmp_path / "list.csv").write_text("".join(f"{r},{run},{u},100,32,8-16\n" for r, run, u in listed))
    args = ["--jobs", str(tmp_path / "jobs.psv"), "--work", W, "--used", str(tmp_path / "used.csv"),
            "--collections", str(tmp_path / "list.csv"), "--out", str(tmp_path / "out.csv"),
            "--unresolved", str(tmp_path / "lost.csv")]
    return args


def test_traces_through_readouts_continuations_and_labels(tmp_path):
    jobs = [
        # a read-out fitted on the pool, then an intervention reading it, then its continuation
        f"sbatch x.slurm linear_readout --episodes-dir {POOL} --save-readout {W}/seeds2000_x/readouts/a_c.npz",
        f"sbatch x.slurm intervene --readout {W}/seeds2000_x/readouts/a_c.npz --runs-dir {W}/runs "
        f"--out-csv {W}/interventions/fade_1/a_shard1.csv",
        # a refit over a whole root and a labelled pool
        f"sbatch x.slurm refit.py --episodes-root {W}/trainlen_y/activations/episodes --out-csv {W}/refit_2/r.csv",
        f"sbatch x.slurm matched.py --pool B_s1={POOL} --out-dir {W}/matched_3",
    ]
    used = [("main/act2/m2_fade/raw/interventions/fade_1/a_shard1_from40.csv", True),
            ("appendix/A6/a6/raw/refit_2/r.csv", False),
            ("main/act1/m1_x/raw/matched_3/s1/out.csv", False)]
    listed = [("seeds2000_x", "mt2_a_s1", 2000), ("trainlen_y", "mt2_a_s1", 25), ("trainlen_y", "mt2_a_s1", 50),
              ("unused_z", "mt2_a_s1", 2000)]
    assert cs.main(_setup(tmp_path, jobs, used, listed)) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    got = {(r.root, r.update): (r.files, bool(r.main)) for r in out.itertuples()}
    assert got == {("seeds2000_x", 2000): (2, True), ("trainlen_y", 25): (1, False), ("trainlen_y", 50): (1, False)}


def test_a_job_writing_with_out_is_traced(tmp_path):
    jobs = [f"sbatch x.slurm linear_readout --episodes-dir {POOL} --save-readout {W}/seeds2000_x/readouts/a_c.npz",
            f"sbatch x.slurm agreement.py --pair s1 {W}/seeds2000_x/readouts/a_c.npz --out {W}/agree_4/agree.csv"]
    used = [("appendix/act2/a_pool/raw/agree_4/agree.csv", False)]
    assert cs.main(_setup(tmp_path, jobs, used, [("seeds2000_x", "mt2_a_s1", 2000)])) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    assert [(r.root, r.update, r.files) for r in out.itertuples()] == [("seeds2000_x", 2000, 1)]


def test_untraceable_files_fail_loudly(tmp_path):
    jobs = [f"sbatch x.slurm intervene --readout {W}/elsewhere/r.npz --out-csv {W}/interventions/f/a.csv"]
    used = [("main/act2/m/raw/interventions/f/a.csv", True), ("main/act2/m/raw/nobody/b.csv", True)]
    assert cs.main(_setup(tmp_path, jobs, used, [("seeds2000_x", "mt2_a_s1", 2000)])) == 1
    lost = pd.read_csv(tmp_path / "lost.csv")
    assert set(lost.unresolved) == {"elsewhere/r.npz", "nobody/b.csv"}


def test_collection_missing_from_the_list(tmp_path):
    jobs = [f"sbatch x.slurm probe --episodes-dir {POOL} --out-dir {W}/probes_1"]
    assert cs.main(_setup(tmp_path, jobs, [("main/act1/m/raw/probes_1/x.csv", True)], [])) == 1
    assert "(collection not in the list)" in set(pd.read_csv(tmp_path / "lost.csv").used_file)


def test_not_a_raw_file(tmp_path):
    with pytest.raises(SystemExit, match="not a raw result file"):
        cs.main(_setup(tmp_path, [], [("main/act1/summary.csv", True)], []))
