import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_public_clis_have_help():
    modules = [
        "rlmt_repro.training.train",
        "rlmt_repro.collection.collect",
        "rlmt_repro.probing.episode_probes",
    ]
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    for module in modules:
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            check=True,
            text=True,
            capture_output=True,
            env=env,
        )
        assert "usage:" in result.stdout
