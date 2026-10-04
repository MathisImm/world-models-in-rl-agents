"""A collection is queued for deletion only when the collection and every probe fit are complete."""
import csv
import json

import pytest

from rlmt_repro.probing import verify_outputs as vo


def _setup(tmp_path, episodes=2, declared=2, inputs=("c", "obs"), drop_pred=None, nan_input=None):
    pool = tmp_path / "coll" / "pool"
    pool.mkdir(parents=True)
    (pool / "collection_meta_episodes_v3.json").write_text(json.dumps({"episodes": declared}))
    for e in range(episodes):
        (pool / f"episode_{e:05d}.pt").write_bytes(b"x" * 100)
    probe = tmp_path / "probe"
    probe.mkdir()
    with open(probe / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["target", "input", "metric", "stratum", "value", "n_test"])
        w.writeheader()
        for i in inputs:
            w.writerow({"target": "position", "input": i, "metric": "accuracy_per_coordinate", "stratum": "all",
                        "value": "nan" if i == nan_input else 0.1, "n_test": 50})
    for i in inputs:
        if i != drop_pred:
            (probe / f"pred_sampled_position_{i}_mlp_split0_refit0.npz").write_bytes(b"p")
    return pool, probe


def _run(pool, probe, queue):
    vo.main(["--episodes-dir", str(pool), "--probe-dir", str(probe), "--targets", "position", "--inputs", "c,obs",
             "--queue", str(queue)])


def test_a_complete_run_is_queued_once_with_the_collection_directory(tmp_path):
    pool, probe = _setup(tmp_path)
    queue = tmp_path / "queue.csv"
    _run(pool, probe, queue)
    rows = list(csv.DictReader(open(queue)))
    assert len(rows) == 1 and rows[0]["path"] == str(pool.parent) and rows[0]["outputs_that_replace_it"] == str(probe)


@pytest.mark.parametrize("kwargs", [dict(episodes=1), dict(drop_pred="obs"), dict(nan_input="c")])
def test_any_gap_fails_loudly_and_queues_nothing(tmp_path, kwargs):
    pool, probe = _setup(tmp_path, **kwargs)
    queue = tmp_path / "queue.csv"
    with pytest.raises(SystemExit):
        _run(pool, probe, queue)
    assert not queue.exists()
