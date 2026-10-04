import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_ridge_readout_recovers_a_linear_map_and_the_edit_installs_the_value():
    import numpy as np

    from rlmt_repro.probing.linear_readout import ROTATE_90, counterfactual, fit_ridge

    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 12))
    w_true, b_true = rng.standard_normal((12, 2)), np.array([3.0, -1.0])
    y = x @ w_true + b_true
    splits = {"train": np.arange(0, 400), "validation": np.arange(400, 500), "test": np.arange(500, 600)}
    w, b, lam = fit_ridge(x, y, splits)
    te = splits["test"]
    assert np.abs(x[te] @ w + b - y[te]).max() < 0.05 and lam > 0

    # the minimum-norm edit installs the counterfactual value exactly for a linear read-out
    true = x[te] @ w + b
    target = counterfactual(true, "offset", rng)
    assert np.allclose((target * true).sum(1), 0, atol=1e-6)  # rotated by 90 degrees
    delta = (target - true) @ np.linalg.pinv(w)
    assert np.abs((x[te] + delta) @ w + b - target).max() < 1e-6
    assert np.allclose(counterfactual(np.array([[20.0], [90.0]]), "level", rng), [[80.0], [10.0]])
    assert np.array_equal(np.sort(counterfactual(y[te], "position", rng), axis=0), np.sort(y[te], axis=0))


def test_linear_readout_cli_reports_every_target(tmp_path):
    import csv

    import numpy as np

    from test_memory_probes import write_collection

    from rlmt_repro.probing.linear_readout import RESULT_FIELDS, main

    d, config = write_collection(tmp_path, n_episodes=60, steps=12)
    out = tmp_path / "readout.csv"
    main(["--episodes-dir", str(d), "--config-path", str(config), "--run-id", "synthetic", "--ckp", "1",
          "--split-seed", "0", "--record-set", "sampled", "--input", "c", "--seed", "0", "--out-csv", str(out)])
    with open(out) as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == RESULT_FIELDS
    got = {(r["target"], r["metric"]): float(r["value"]) for r in rows}
    targets = {"nearest_water", "nearest_foliage", "past_offset_8", "spawn_offset", "position", "hp", "food", "water"}
    assert {t for t, _ in got} == targets
    scored = {t for t in targets if (t, "insufficient_records") not in got}
    assert "nearest_water" in scored and "position" in scored
    for target in scored:
        assert got[(target, "error")] >= 0 and got[(target, "edit_norm")] >= 0
        assert 0 <= got[(target, "share_edits_above_one_spread")] <= 1
    # foliage is nearly always in view on these dense synthetic maps, so its target has no eligible records
    assert got[("nearest_foliage", "insufficient_records")] == 0
    # hp is constant in this collection, so its read-out is constant and no edit can move it - the weight norm says so
    assert got[("hp", "readout_weight_norm")] == 0 and got[("hp", "edit_norm")] == 0
    assert got[("nearest_water", "readout_weight_norm")] > 0 and got[("nearest_water", "edit_norm")] > 0
    # the synthetic c is only a 5x5 window, so a linear read-out need not beat the constant here; what matters is that
    # every scored target reports a finite quality and a finite edit size (the maths itself is checked above)
    assert all(np.isfinite([got[(t, "error")], got[(t, "edit_norm")], got[(t, "state_spread")]]).all() for t in scored)


def test_steer_reaches_the_target_and_mean_difference_stays_on_the_data_axes():
    """Both routes install the requested change; the difference-of-means edit is longer in Euclidean terms but
    smaller in standard deviations of the data, which is the property we want for an on-manifold edit."""
    import numpy as np

    from rlmt_repro.probing.linear_readout import mahalanobis_norm, mean_difference, state_covariance, steer

    rng = np.random.default_rng(0)
    n, d = 4000, 12
    scale = np.concatenate([np.full(2, 5.0), np.full(d - 2, 0.02)])  # two broad axes, the rest nearly constant
    x = rng.normal(size=(n, d)) * scale
    y = x[:, :2] @ np.array([[1.0, 0.0], [0.0, 1.0]]) + 0.1 * rng.normal(size=(n, 2))
    w = np.linalg.lstsq(np.column_stack([x, np.ones(n)]), y, rcond=None)[0][:d]
    splits = {"train": np.arange(n)}
    dim = mean_difference(x, y, splits)
    delta_y = rng.normal(size=(200, 2))
    for direction in ("pinv", dim):
        delta = steer(delta_y, w, direction)
        assert np.allclose(delta @ w, delta_y, atol=1e-6)  # the read-out lands on the requested value either way

    cov = state_covariance(x, splits["train"])
    maha = lambda delta: np.median(mahalanobis_norm(delta, cov))
    pinv_edit, dim_edit = steer(delta_y, w, "pinv"), steer(delta_y, w, dim)
    assert np.median(np.linalg.norm(pinv_edit, axis=1)) <= np.median(np.linalg.norm(dim_edit, axis=1))
    assert maha(dim_edit) < maha(pinv_edit)


def test_crosstalk_slope_separates_a_derived_target_from_a_stored_one():
    """A target computed from the edited one in a common frame is dragged by exactly minus the shift (slope 1); a
    target held in its own directions is untouched (slope 0)."""
    import numpy as np

    from rlmt_repro.probing.linear_readout import steer

    rng = np.random.default_rng(1)
    n, d = 3000, 8
    x = rng.normal(size=(n, d))
    w_pos = np.zeros((d, 2))
    w_pos[0, 0] = w_pos[1, 1] = 1.0                    # position lives on dimensions 0 and 1
    w_derived = -w_pos                                  # an offset measured from that same position
    w_stored = np.zeros((d, 2))
    w_stored[2, 0] = w_stored[3, 1] = 1.0               # an offset held on its own dimensions
    shift = rng.normal(size=(n, 2))
    delta = steer(shift, w_pos, "pinv")
    slope = lambda w_o: -float(((delta @ w_o) * shift).sum() / (shift ** 2).sum())
    assert abs(slope(w_derived) - 1.0) < 1e-6
    assert abs(slope(w_stored)) < 1e-6


def test_whitened_axes_give_the_smallest_edit_in_standard_deviations():
    """The Euclidean minimum-norm edit is not the gentlest one when the state is anisotropic: minimising in units of
    the data's own variance is, which is the metric LEACE erases under."""
    import numpy as np

    from rlmt_repro.probing.linear_readout import mahalanobis_norm, state_covariance, steer, whitened_axes

    rng = np.random.default_rng(2)
    n, d = 3000, 10
    scale = np.concatenate([np.full(3, 4.0), np.full(d - 3, 0.05)])
    x = rng.normal(size=(n, d)) * scale
    w = rng.normal(size=(d, 2))
    delta_y = rng.normal(size=(300, 2))
    cov = state_covariance(x, np.arange(n))
    maha = lambda delta: np.median(mahalanobis_norm(delta, cov))

    pinv_edit = steer(delta_y, w, "pinv")
    wht_edit = steer(delta_y, w, whitened_axes(w, cov))
    assert np.allclose(wht_edit @ w, delta_y, atol=1e-6)          # it still installs the requested value
    assert maha(wht_edit) < maha(pinv_edit)                        # and it is gentler where it counts
    assert np.median(np.linalg.norm(pinv_edit, axis=1)) <= np.median(np.linalg.norm(wht_edit, axis=1))


@pytest.mark.parametrize("missing", ["--record-set", "--input", "--seed"])
def test_linear_readout_requires_its_flags(missing):
    from rlmt_repro.probing.linear_readout import parse_args

    args = {"--episodes-dir": "e", "--config-path": "c", "--run-id": "r", "--ckp": "1", "--split-seed": "0",
            "--out-csv": "o.csv", "--record-set": "sampled", "--input": "c", "--seed": "0"}
    argv = [x for k, v in args.items() if k != missing for x in (k, v)]
    with pytest.raises(SystemExit):
        parse_args(argv)
