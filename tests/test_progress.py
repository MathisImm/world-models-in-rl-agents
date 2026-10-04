import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_write_progress_rewrites_the_heartbeat(tmp_path):
    from types import SimpleNamespace

    from rlmt_repro.training.reinforcement_learning.clean_pufferl import write_progress

    data = SimpleNamespace(config=SimpleNamespace(data_dir=str(tmp_path)), exp_name="run", update=3, agent_step=100)
    write_progress(data)
    path = tmp_path / "run" / "progress.txt"
    assert path.read_text().startswith("update 3 agent_step 100 time ")
    data.update, data.agent_step = 4, 200
    write_progress(data)
    assert path.read_text().startswith("update 4 agent_step 200 time ")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["progress.txt"]  # no temporary file left
