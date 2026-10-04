import importlib.util
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None,
    reason="PufferLib is not installed",
)


def test_basic_config_loads():
    from rlmt_repro.training.train import load_from_config

    config = load_from_config("basic", Path("configs/config_basic.yaml"), debug=True)

    assert config.env["num_agents"] == 20
    assert config.train["total_timesteps"] == 10000
