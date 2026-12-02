import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_run_seed_is_distinct_per_seed_and_resume_point():
    from rlmt_repro.training.reinforcement_learning.clean_pufferl import SEED_STRIDE, WORKER_STRIDE, run_seed

    num_envs = 15
    assert run_seed(1, 0, num_envs) == SEED_STRIDE and run_seed(1, 3, num_envs) == SEED_STRIDE + 3 * WORKER_STRIDE
    updates = [0, 1, 2, 100, 4577, 45776]
    # PufferLib seeds worker w with seed + w: every worker stream is distinct across seeds and resume points
    streams = [run_seed(seed, update, num_envs) + worker for seed in range(0, 6) for update in updates
               for worker in range(num_envs)]
    assert len(set(streams)) == len(streams)
    assert max(streams) < 2 ** 32 and run_seed(428, 45776, num_envs) + num_envs < 2 ** 32
    for bad in ((-1, 0, num_envs), (429, 99_999, num_envs), (1, SEED_STRIDE // WORKER_STRIDE, num_envs),
                (1, 0, WORKER_STRIDE + 1)):
        with pytest.raises(ValueError):
            run_seed(*bad)


def test_init_wandb_resumes_by_explicit_id_without_a_resume_file(monkeypatch):
    from types import SimpleNamespace

    from rlmt_repro.training import train_helper

    captured = {}
    monkeypatch.setattr(train_helper.wandb, "init", lambda **kwargs: captured.update(kwargs) or "run")
    args = SimpleNamespace(no_track=False, exp_name="pilot_x", wandb=SimpleNamespace(project="p", entity="e", group="g"),
                           train={}, env={}, agent="basic", policy={}, recurrent={}, reward_wrapper={}, syllabus=None)
    assert train_helper.init_wandb(args) == "run"
    assert captured["id"] == "pilot_x" and captured["resume"] == "allow" and captured["group"] == "g"
    train_helper.init_wandb(args, resume=False)
    assert captured["resume"] is None


def test_init_wandb_takes_the_entity_from_the_environment_and_stops_without_one(monkeypatch):
    from types import SimpleNamespace

    import pytest

    from rlmt_repro.training import train_helper

    captured = {}
    monkeypatch.setattr(train_helper.wandb, "init", lambda **kwargs: captured.update(kwargs) or "run")
    args = SimpleNamespace(no_track=False, exp_name="pilot_x", wandb=SimpleNamespace(project="p", entity=None, group=None),
                           train={}, env={}, agent="basic", policy={}, recurrent={}, reward_wrapper={}, syllabus=None)
    monkeypatch.setenv("WANDB_ENTITY", "from_env")
    train_helper.init_wandb(args)
    assert captured["entity"] == "from_env"
    args.wandb.entity = "from_config"
    train_helper.init_wandb(args)
    assert captured["entity"] == "from_config"
    args.wandb.entity = None
    monkeypatch.delenv("WANDB_ENTITY")
    with pytest.raises(SystemExit, match="W&B entity"):
        train_helper.init_wandb(args)
