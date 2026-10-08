import importlib.util
import pathlib

import pandas as pd
import pytest

_dir = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(run, model, values, refit=0):
    return [{"run": run, "fixed_age": 32, "target": "past_offset_8", "metric": "distance_error_tiles",
             "stratum": "all", "model": model, "input": inp, "value": v, "refit": refit, "n_test": 100}
            for inp, v in values.items()]


def test_gains_reads_the_primary_probe_or_the_mlp_averaged_over_refits():
    ps = _module("probe_summary")
    d = pd.DataFrame(rows("r", "ridge", {"c+obs_hist8": 2.0, "c_shuffled+obs_hist8": 4.0})
                     + rows("r", "mlp", {"c+obs_hist8": 1.0, "c_shuffled+obs_hist8": 4.0})
                     + rows("r", "mlp", {"c+obs_hist8": 3.0, "c_shuffled+obs_hist8": 4.0}, refit=1))
    assert ps.gains(d, "memory", "buffer8").gain.item() == pytest.approx(0.5)
    assert ps.gains(d, "memory", "buffer8", model="mlp").gain.item() == pytest.approx(0.5)   # (1 + 3) / 2 = 2
    with pytest.raises(ValueError, match="model must be one of"):
        ps.gains(d, "memory", "buffer8", model="ridge")
    with pytest.raises(SystemExit, match="no mlp"):
        ps.gains(d[d.model == "ridge"], "memory", "buffer8", model="mlp")


def test_width_pairs_splits_one_root_holding_both_widths(tmp_path, capsys):
    wp = _module("width_pairs")
    for run, err in (("mt2_s64_x_h256_s1", 1.0), ("mt2_s64_x_s1", 3.0)):
        for part, inputs, model, target in (("memory", ("c+obs_hist8", "c_shuffled+obs_hist8"), "mlp", "past_offset_8"),
                                            ("position", ("c+obs", "c_shuffled+obs"), "mlp_coord", "spawn_offset")):
            out = tmp_path / part / "age_32" / run
            out.mkdir(parents=True)
            r = rows(run, model, dict(zip(inputs, (err, 4.0))))
            for x in r:
                x["target"] = target
            pd.DataFrame(r).to_csv(out / "results.csv", index=False)
    wp.main(["--twins", str(tmp_path), "--partners", str(tmp_path), "--model", "mlp"])
    out = capsys.readouterr().out
    assert "0.75 / 0.25" in out          # twin 1 - 1/4 against partner 1 - 3/4, not twin against twin


def test_gains_withholds_tiny_splits_and_broken_controls():
    ps = _module("probe_summary")

    def cell(run, shuffled, n, constant=3.6):
        r = rows(run, "ridge", {"c+obs_hist8": 3.5, "c_shuffled+obs_hist8": shuffled, "none": constant})
        for x in r:
            x["n_test"] = n
        return r

    d = pd.DataFrame(cell("ok", 4.0, 500) + cell("tiny", 4.0, 35) + cell("broken", 25.5, 500)
                     + [x for x in cell("noconst", 4.0, 500) if x["input"] != "none"])
    g = ps.gains(d, "memory", "buffer8").set_index("run")
    assert g.gain["ok"] == pytest.approx(1 - 3.5 / 4.0) and g.flag["ok"] == ""
    assert g.gain.isna()["tiny"] and "test records" in g.flag["tiny"]
    assert g.gain.isna()["broken"] and "broken control" in g.flag["broken"]
    assert g.gain["noconst"] == pytest.approx(1 - 3.5 / 4.0) and g.flag["noconst"].startswith("unchecked")


def test_readout_consistency_cosines_ignore_scale_and_see_rotation():
    import numpy as np

    rc = _module("readout_consistency")
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 2))
    chol = np.linalg.cholesky(np.eye(6))
    assert np.allclose(rc.principal_cosines(a, 3.0 * a, chol), 1.0)          # same subspace, any scale
    a2 = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    assert np.allclose(rc.principal_cosines(a2[:, :2], a2[:, 2:4], chol), 0.0, atol=1e-9)


def test_position_mlp_is_the_coordinate_regression_and_an_overfitted_control_is_withheld():
    ps = _module("probe_summary")
    classifier = pd.DataFrame(rows("r", "mlp", {"c+obs": 2.0, "c_shuffled+obs": 4.0}))
    with pytest.raises(SystemExit, match="classifier over cells - rerun with mlp_coord"):
        ps.gains(classifier, "position", "frame", model="mlp")
    d = pd.DataFrame(rows("r", "mlp_coord", {"c+obs": 2.0, "c_shuffled+obs": 4.0})
                     + rows("r", "ridge_coord", {"none": 3.5}))
    g = ps.gains(d, "position", "frame", model="mlp")
    assert g.gain.isna().all() and "MLP control above the constant" in g.flag.item()
    d = pd.DataFrame(rows("r", "mlp_coord", {"c+obs": 2.0, "c_shuffled+obs": 3.0})
                     + rows("r", "ridge_coord", {"none": 3.5}))
    assert ps.gains(d, "position", "frame", model="mlp").gain.item() == pytest.approx(1 / 3)
