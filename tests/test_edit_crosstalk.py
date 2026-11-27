import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis"))
import edit_crosstalk as ec  # noqa: E402


def write(tmp_path, W, S, name="runA_readout_c.npz"):
    path = tmp_path / name
    np.savez(path, state_cov=S, **{f"{k}_weights": v for k, v in W.items()})
    return str(path)


def readouts(rng, d=6):
    A = rng.normal(size=(d, d))
    S = A @ A.T + d * np.eye(d)
    a = rng.normal(size=(d, 2))
    return S, {"a": a, "same": a @ np.array([[2.0, 0.0], [0.0, 3.0]]), "c": rng.normal(size=(d, 2))}


def test_an_edit_moves_a_rescaled_copy_of_its_read_out_by_the_scale(tmp_path):
    S, W = readouts(np.random.default_rng(0))
    out = tmp_path / "x.csv"
    ec.main([write(tmp_path, W, S), "--pairs", "a:a,a:same", "--cosine-pairs", "a:same,a:c", "--out-csv", str(out)])
    t = pd.read_csv(out, dtype={"entry": str})
    m = t[(t.kind == "crosstalk") & (t.read == "same")].set_index("entry").value
    assert m["xx"] == pytest.approx(2.0) and m["yy"] == pytest.approx(3.0)
    assert m["xy"] == pytest.approx(0.0, abs=1e-9) and m["yx"] == pytest.approx(0.0, abs=1e-9)
    self_ = t[(t.kind == "crosstalk") & (t.read == "a")].set_index("entry").value
    assert self_["xx"] == pytest.approx(1.0) and self_["xy"] == pytest.approx(0.0, abs=1e-9)
    cos = t[(t.kind == "cosine") & (t.read == "same")].value
    assert np.allclose(cos, 1.0)
    assert set(t.run) == {"runA"} and len(t[(t.kind == "cosine") & (t.read == "c")]) == 2


def test_a_missing_read_out_stops_the_script(tmp_path):
    S, W = readouts(np.random.default_rng(1))
    with pytest.raises(SystemExit, match="missing"):
        ec.main([write(tmp_path, W, S), "--pairs", "a:nope", "--cosine-pairs", "a:c", "--out-csv", str(tmp_path / "x.csv")])
