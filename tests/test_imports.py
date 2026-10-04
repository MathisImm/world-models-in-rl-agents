import importlib.util

import pytest


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_training_imports():
    import rlmt_repro.training.train as train

    assert train.main


def test_collection_imports():
    import rlmt_repro.collection.collect as collect

    assert collect.ActivationCollector


def test_probing_imports():
    import rlmt_repro.probing.episode_probes as episode_probes

    assert episode_probes.parse_args

