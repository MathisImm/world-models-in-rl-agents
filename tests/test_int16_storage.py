"""Observations stored as int16 (2026-10-05): exact or refused, and converted pools load to the same records."""
import importlib.util
import os
import pathlib

import numpy as np
import pytest
import torch

from rlmt_repro.collection.collect_episodes import exact_int16

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "mt2" / "convert_pool_int16.py"
_spec = importlib.util.spec_from_file_location("convert_pool_int16", _path)
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)


def test_exact_int16_keeps_values_and_refuses_what_it_cannot_hold():
    t = torch.tensor([[0, 2048, 1921]], dtype=torch.int64)
    assert exact_int16(t, "obs").dtype == torch.int16 and torch.equal(exact_int16(t, "obs").long(), t)
    with pytest.raises(ValueError, match="outside the int16 range"):
        exact_int16(torch.tensor([40000]), "obs")
    with pytest.raises(ValueError, match="non-integer"):
        exact_int16(torch.tensor([1.5]), "obs")


def test_a_converted_pool_loads_to_identical_records(tmp_path):
    from test_memory_probes import write_collection

    from rlmt_repro.probing.episode_data import load_records

    d, _ = write_collection(tmp_path, n_episodes=12, steps=10)
    out = os.path.join(os.path.dirname(d), "pool_int16")
    conv.main(["--pool", str(d), "--out", out])
    assert os.path.exists(os.path.join(out, "VERIFIED"))
    first = sorted(f for f in os.listdir(out) if f.endswith(".pt"))[0]
    life = next(iter(torch.load(os.path.join(out, first), weights_only=True)["agents"].values()))
    assert life["sampled"]["obs_history"].dtype == torch.int16
    for record_set in ("sampled",):           # the synthetic pool holds sampled records only
        a, b = load_records(str(d), record_set, 0), load_records(out, record_set, 0)
        for k in a.inputs:
            assert np.array_equal(a.inputs[k], b.inputs[k]), k
        for k in a.meta:
            assert np.array_equal(np.asarray(a.meta[k]), np.asarray(b.meta[k])), k
    conv.main(["--pool", str(d), "--out", out])        # a rerun re-checks instead of rewriting


def test_the_converter_refuses_a_target_that_is_not_a_sibling(tmp_path):
    from test_memory_probes import write_collection

    d, _ = write_collection(tmp_path, n_episodes=4, steps=6)
    with pytest.raises(SystemExit, match="sibling"):
        conv.main(["--pool", str(d), "--out", str(tmp_path / "elsewhere" / "pool_int16")])
