import gzip
import importlib.util
import json
import pathlib

import pandas as pd
import pytest

_dir = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


WORK = "/work/mt2"
SUBMIT = ("/usr/bin/sbatch --job-name={name} scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade "
          "--episodes {ep} --debug --out-csv {out}")


def _sacct(rows):
    return [f"{job}|{name}|{state}|{end}|" + SUBMIT.format(name=name, ep=ep, out=out) + "\n"
            for job, name, state, end, ep, out in rows]


def test_shard_status_reads_episodes_from_the_log_and_keeps_the_last_resubmission(tmp_path):
    ss = _module("shard_status")
    out = f"{WORK}/interventions/x_1234567/run_fade_shard1.csv"
    (tmp_path / "intervene_wf_1_11.log").write_text("episode 0: 2 events so far\nepisode 1: 5 events so far\n"
                                                     "*** CANCELLED DUE TO TIME LIMIT ***\n")
    (tmp_path / "intervene_wf_1_12.log").write_text("episode 0: 3 events so far\nepisode 2: 9 events so far\n"
                                                     f"9 events -> {out}\n")
    rows = ss.status(_sacct([("11", "wf_1", "TIMEOUT", "2026-10-06T10:00:00", 2500, out),
                             ("12", "wf_1", "COMPLETED", "2026-10-07T10:00:00", 2500, out),
                             ("13", "wf_2", "COMPLETED", "2026-10-07T11:00:00", 100, out.replace("1.csv", "2.csv"))]),
                     str(tmp_path))
    by_job = {r["job_id"]: r for r in rows}
    assert by_job["11"]["superseded"] and not by_job["12"]["superseded"]
    assert (by_job["11"]["completed_episodes"], by_job["11"]["finished"]) == (2, False)
    assert (by_job["12"]["completed_episodes"], by_job["12"]["finished"], by_job["12"]["events_logged"]) == (3, True, 9)
    assert by_job["13"]["log_missing"] and by_job["13"]["completed_episodes"] == ""


def test_shard_status_finds_a_deferred_continuation_through_its_log(tmp_path):
    ss = _module("shard_status")
    out = f"{WORK}/interventions/x_1234567/run_fade_shard1.csv"
    cont = ("/usr/bin/sbatch --dependency=afterany:11 --job-name=wf_1_cont scripts/cluster/mt2_continue_tinyfat.slurm "
            f"/logs/intervene_wf_1_11.log --experiment fade --episodes 2500 --debug --out-csv {out}")
    (tmp_path / "intervene_wf_1_cont_21.log").write_text(
        f"continuation of /logs/intervene_wf_1_11.log: episodes 2-2499 -> {out[:-4]}_from2.csv\n"
        "episode 2: 4 events so far\nepisode 2499: 900 events so far\n"
        f"900 events -> {out[:-4]}_from2.csv\n")
    (tmp_path / "intervene_wf_2_cont_22.log").write_text(
        "/logs/intervene_wf_2_12.log: the first job finished; nothing to continue\n")
    rows = ss.status([f"21|wf_1_cont|COMPLETED|2026-10-09T10:00:00|{cont}\n",
                      f"22|wf_2_cont|COMPLETED|2026-10-09T10:00:00|{cont.replace('wf_1', 'wf_2')}\n",
                      f"23|wf_3_cont|PENDING|Unknown|{cont.replace('wf_1', 'wf_3')}\n"], str(tmp_path))
    assert len(rows) == 1      # nothing to continue, and not started yet: no shard
    r = rows[0]
    assert r["out_csv"] == f"{out[:-4]}_from2.csv" and r["requested_episodes"] == 2500
    assert (r["completed_episodes"], r["finished"]) == (2500, True)


def _shard(path, rows, gz=False):
    text = "arm,episode,shadow_gap_max\n" + "".join(f"{a},{e},{g}\n" for a, e, g in rows)
    if gz:
        with gzip.open(str(path) + ".gz", "wt") as fh:
            fh.write(text)
        return str(path) + ".gz"
    path.write_text(text)
    return str(path)


def _status(tmp_path, rows):
    p = tmp_path / "status.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def test_sample_sizes_per_shard_and_item(tmp_path):
    sz = _module("sample_sizes")
    d = tmp_path / "root" / "interventions" / "x_1234567"
    d.mkdir(parents=True)
    a = _shard(d / "run_fade_shard1.csv", [("alpha0", 0, 0.0), ("alpha1", 0, 0.002), ("alpha0", 3, 0.0)], gz=True)
    b = _shard(d / "run_fade_shard2.csv", [("alpha0", 1, 0.0)])
    (d / "run_fade_shard2.csv.skipped.json").write_text(json.dumps({"skipped_events": 4}))
    st = _status(tmp_path, [
        {"out_csv": f"{WORK}/interventions/x_1234567/run_fade_shard1.csv", "requested_episodes": 2500,
         "completed_episodes": 4, "finished": False, "state": "TIMEOUT", "superseded": False},
        {"out_csv": f"{WORK}/interventions/x_1234567/run_fade_shard2.csv", "requested_episodes": 2500,
         "completed_episodes": 2500, "finished": True, "state": "COMPLETED", "superseded": False}])
    status = sz.load_status(st, WORK)
    rows = [sz.shard_row(p, str(tmp_path / "root"), status) for p in (a, b)]
    assert rows[0]["events_alpha0"] == 2 and rows[0]["events_alpha1"] == 1
    assert rows[0]["shadow_flagged_share"] == pytest.approx(1 / 3)
    assert rows[0]["skipped_at_cap"] == "not recorded" and rows[1]["skipped_at_cap"] == 4
    item = sz.by_item(rows).iloc[0]
    assert (item["item"], item["shards"], item["stopped_shards"], item["events"]) == ("run_fade", 2, 1, 4)
    assert (item["completed_episodes"], item["requested_episodes"]) == (2504, 5000)


def test_cut_off_row_and_unknown_shard_raise(tmp_path):
    sz = _module("sample_sizes")
    d = tmp_path / "root" / "interventions" / "x_1234567"
    d.mkdir(parents=True)
    p = d / "run_fade_shard1.csv"
    p.write_text("arm,episode,shadow_gap_max\nalpha0,0,0.0\nalpha1,0\n")
    st = sz.load_status(_status(tmp_path, [
        {"out_csv": f"{WORK}/interventions/x_1234567/run_fade_shard1.csv", "requested_episodes": 10,
         "completed_episodes": 1, "finished": False, "state": "TIMEOUT", "superseded": False}]), WORK)
    with pytest.raises(ValueError, match="cut off"):
        sz.shard_row(str(p), str(tmp_path / "root"), st)
    q = _shard(d / "other_shard1.csv", [("alpha0", 0, 0.0)])
    with pytest.raises(ValueError, match="no current job"):
        sz.shard_row(q, str(tmp_path / "root"), st)
