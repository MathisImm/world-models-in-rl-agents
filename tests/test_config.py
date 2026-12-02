import importlib.util
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None,
    reason="PufferLib is not installed",
)


def test_study_config_loads():
    from rlmt_repro.training.train import load_from_config

    config = load_from_config("basic", Path("configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml"), debug=True)

    assert config.env["num_agents"] == 10
    assert config.env["map_seed"] == 10_000_000
