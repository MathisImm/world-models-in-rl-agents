import importlib.util
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "analysis"))
spec = importlib.util.spec_from_file_location(
    "checkpoint_sources", os.path.join(HERE, "..", "scripts", "analysis", "checkpoint_sources.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

W = "/work/mt2"
POOL = f"{W}/seeds2000_x/activations/episodes/mt2_a_s1_002000/pool"


def _setup(tmp_path, jobs, used, listed, states=None):
    states = states or ["COMPLETED"] * len(jobs)
    (tmp_path / "jobs.psv").write_text("".join(f"{i}|j{i}|{s}|{line}\n" for i, (line, s) in enumerate(zip(jobs, states))))
    pd.DataFrame(used, columns=["path", "main"]).to_csv(tmp_path / "used.csv", index=False)
    (tmp_path / "list.csv").write_text("".join(f"{r},{run},{u},100,32,8-16\n" for r, run, u in listed))
    return ["--jobs", str(tmp_path / "jobs.psv"), "--work", W, "--used", str(tmp_path / "used.csv"),
            "--collections", str(tmp_path / "list.csv"), "--out", str(tmp_path / "out.csv"),
            "--unresolved", str(tmp_path / "lost.csv")]


def test_collections_and_loaded_networks(tmp_path):
    jobs = [
        # a read-out on the pool, then an edit at another update that loads its network from --runs-dir
        f"sbatch x.slurm linear_readout --episodes-dir {POOL} --run-id mt2_a_s1 --ckp 2000 "
        f"--save-readout {W}/seeds2000_x/readouts/a_c.npz",
        f"sbatch x.slurm --experiment fade --readout {W}/seeds2000_x/readouts/a_c.npz --runs-dir {W}/runs "
        f"--run-id mt2_a_s1 --ckp=400 --out-csv {W}/interventions/fade_1/a.csv",
        # a gate analysis that names the checkpoint file
        f"sbatch x.slurm gate_pathway.py --checkpoint {W}/runs/mt2_b_s2/model_005000.pt --out-csv {W}/gates_1/g.csv",
    ]
    used = [("main/act2/m2_fade/raw/interventions/fade_1/a.csv", True), ("appendix/A1/a1/raw/gates_1/g.csv", False)]
    args = _setup(tmp_path, jobs, used, [("seeds2000_x", "mt2_a_s1", 2000)],
                  states=["COMPLETED", "TIMEOUT", "COMPLETED"])
    assert ck.main(args) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    got = {(r.run, r.update): (bool(r.collection), bool(r.loaded), r.files, bool(r.main)) for r in out.itertuples()}
    # the read-out's --run-id/--ckp only label it: it loads no network
    assert got == {("mt2_a_s1", 2000): (True, False, 1, True), ("mt2_a_s1", 400): (False, True, 1, True),
                   ("mt2_b_s2", 5000): (False, True, 1, False)}
    assert out.set_index("update").loc[400, "job_states"] == "TIMEOUT"
    assert out.set_index("update").loc[5000, "checkpoint"] == "runs/mt2_b_s2/model_005000.pt"


def test_runs_dir_without_a_single_checkpoint_fails_loudly(tmp_path):
    jobs = [f"sbatch x.slurm --experiment fade --episodes-dir {POOL} --runs-dir {W}/runs --run-id mt2_a_s1 "
            f"--all-ckpts --out-csv {W}/interventions/f/a.csv"]
    args = _setup(tmp_path, jobs, [("main/act2/m/raw/interventions/f/a.csv", True)],
                  [("seeds2000_x", "mt2_a_s1", 2000)])
    assert ck.main(args) == 1
    assert pd.read_csv(tmp_path / "lost.csv").unresolved.str.startswith("--runs-dir without").all()


def test_checkpoint_outside_the_work_directory_fails_loudly(tmp_path):
    jobs = [f"sbatch x.slurm gate_pathway.py --checkpoint /elsewhere/runs/mt2_b_s2/model_005000.pt "
            f"--out-csv {W}/gates_1/g.csv"]
    assert ck.main(_setup(tmp_path, jobs, [("appendix/A1/a1/raw/gates_1/g.csv", False)], [])) == 1
