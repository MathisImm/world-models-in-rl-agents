"""Regeneration scores: R^2 and cosine of a decoded offset against the true one."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "regeneration.py"
_spec = importlib.util.spec_from_file_location("regeneration", _path)
rg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rg)


def test_perfect_decoding_scores_one_and_a_constant_scores_zero():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(500, 2)) * 4
    w = np.ones(500)
    r2, cos = rg.scores(true.copy(), true, w)
    assert abs(r2 - 1) < 1e-12 and abs(cos - 1) < 1e-12
    r2, _ = rg.scores(np.broadcast_to(true.mean(0), true.shape).copy(), true, w)
    assert abs(r2) < 1e-12
