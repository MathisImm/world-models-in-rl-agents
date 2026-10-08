import csv
import importlib.util
import json

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)

MAP_SIZE, MAP_CENTER = 16, 8  # playable positions 4..12
MLP_ARGS = {"batch_size": 256, "max_steps": 4000, "eval_every": 50, "patience": 10, "lrs": (1e-3,), "weight_decays": (0.0,)}


def write_collection(tmp_path, n_episodes=40, steps=30, seed=0):
    """Synthetic collection: c encodes position (one-hot plus noise), enc_tiles encodes the playable map (one-hot
    per cell plus noise), hp sits in the observation, h is noise."""
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    d = tmp_path / "pool"
    d.mkdir()
    for e in range(n_episodes):
        traj = rng.integers(4, 13, size=(steps + 1, 2))
        ages = np.arange(1, steps + 1)
        pos = traj[ages]
        tiles = rng.choice([1, 2, 4], size=(MAP_SIZE, MAP_SIZE), p=[0.2, 0.6, 0.2])
        classes = np.searchsorted([1, 2, 4], tiles[4:13, 4:13].reshape(-1))
        map_code = np.eye(3)[classes].reshape(-1)
        onehot = np.concatenate([np.eye(9)[pos[:, 0] - 4], np.eye(9)[pos[:, 1] - 4]], 1)
        obs = np.zeros((steps, 180), dtype=np.float32)
        obs[:, 19] = obs[:, 21] = 1.0  # agent 1, its own entity row first
        obs[:, 27] = rng.uniform(0, 100, steps)
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32)
        rec = {"age": torch.as_tensor(ages, dtype=torch.int32), "row": torch.as_tensor(pos[:, 0], dtype=torch.int32),
               "col": torch.as_tensor(pos[:, 1], dtype=torch.int32), "obs": f32(obs),
               "tile_obs": f32(np.stack([tiles[r - 1:r + 2, c - 1:c + 2].reshape(-1) for r, c in pos])),
               "enc_obs": torch.zeros(steps, 4),
               "enc_tiles": f32(map_code[None] + 0.1 * rng.standard_normal((steps, len(map_code)))),
               "c": f32(onehot + 0.05 * rng.standard_normal(onehot.shape))[None],
               "h": f32(rng.standard_normal((1, steps, 18)))}
        agents = {1: {"death_tick": None, "censored": True, "trajectory": torch.as_tensor(traj, dtype=torch.int16),
                      "sampled": rec, "final": None, "fixed": None}}
        torch.save({"meta": {"episode": e, "map_id": 1000 + e}, "tiles": torch.as_tensor(tiles, dtype=torch.int16),
                    "agents": agents}, d / f"episode_{e:06d}.pt")
    (d / "collection_meta_episodes_v1.json").write_text(json.dumps({"episodes": n_episodes, "map_seed": 0, "fixed_ages": []}))
    config = tmp_path / "config.yaml"
    config.write_text(f"basic:\n  env:\n    map_size: {MAP_SIZE}\n    map_center: {MAP_CENTER}\n")
    return d, config


def _load(tmp_path, **collection):
    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.episode_probes import splits_of

    d, config = write_collection(tmp_path, **collection)
    rec = load_records(str(d), "sampled", split_seed=0)
    return rec, splits_of(rec.meta["split"]), config


def _space_for(x, splits, model, rff_dim=128):
    from rlmt_repro.probing.analytic_probes import FeatureSpace

    return lambda bandwidth: FeatureSpace(x, splits, "cpu", rff_dim=rff_dim if model == "rff" else None,
                                          bandwidth=bandwidth, seed=0)


def _metrics(result):
    return {(m, stratum): v for m, stratum, v, _ in result[0]}


def test_position_probes_recover_an_encoded_position_and_controls_do_not(tmp_path):
    from rlmt_repro.probing.episode_probes import probe_input, run_position

    rec, splits, _ = _load(tmp_path)
    acc = {}
    for inp in ("c", "none", "h"):
        x = probe_input(rec, inp, MAP_SIZE, MAP_CENTER, 8)
        for model in ("linear", "ridge", "rff", "mlp", "mlp_coord"):
            if inp == "none" and model == "rff":
                continue
            result = run_position(rec, splits, x, model, _space_for(x, splits, model), MAP_SIZE, MAP_CENTER, "cpu", 0,
                                  MLP_ARGS)
            acc[inp, model] = _metrics(result)["accuracy_per_coordinate", "all"]
            assert len(result[1]["pred"]) == len(splits["test"])
    for model in ("linear", "ridge", "mlp", "mlp_coord"):
        assert acc["c", model] > 0.9, (model, acc)
    assert acc["c", "rff"] > 0.6, acc
    assert all(acc[inp, m] < 0.25 for inp in ("none", "h") for m in ("linear", "ridge")), acc  # chance 1/9


def test_body_probes_and_constant_predictor(tmp_path):
    from rlmt_repro.probing.episode_probes import probe_input, run_body

    rec, splits, _ = _load(tmp_path)
    obs = probe_input(rec, "obs", MAP_SIZE, MAP_CENTER, 8)
    none = probe_input(rec, "none", MAP_SIZE, MAP_CENTER, 8)
    res = {(inp, model): _metrics(run_body(rec, splits, x, "hp", model, _space_for(x, splits, model), "cpu", 0, MLP_ARGS))
           for inp, x in (("obs", obs), ("none", none)) for model in ("linear", "ridge", "mlp")}
    assert res["obs", "linear"]["mae", "all"] < 0.01 and res["obs", "ridge"]["mae", "all"] < 0.01
    assert res["obs", "mlp"]["mae", "all"] < 0.2 * res["obs", "mlp"]["constant_predictor_mae", "all"]
    for model in ("linear", "ridge"):  # uniform hp: the mean predictor is close to the median predictor
        assert res["none", model]["mae", "all"] == pytest.approx(res["none", model]["constant_predictor_mae", "all"], rel=0.1)


def test_eigendecomposition_path_equals_a_direct_ridge_solve():
    import numpy as np
    import torch

    from rlmt_repro.probing.analytic_probes import LAMBDAS, FeatureSpace, fit_dense

    rng = np.random.default_rng(1)
    n, d = 300, 12
    x = rng.standard_normal((n, d)).astype(np.float32)
    x[:, 3] = 5.0  # constant column, dropped
    y = (x[:, :2] @ np.array([1.5, -2.0]) + 0.3 * rng.standard_normal(n))[:, None]
    splits = {"train": np.arange(200), "validation": np.arange(200, 250), "test": np.arange(250, 300)}
    space = FeatureSpace(x, splits, "cpu")
    assert space.dim == d - 1
    pred, (_, chosen) = fit_dense(space, y, splits, lambda p, yv: -float(np.abs(p - yv).mean()))
    assert chosen in LAMBDAS
    # direct solve at the selected strength on the same standardised features
    z_tr = space.z_train.double()
    z_te = space.proj["test"] @ space.Q.T
    y_tr = torch.as_tensor(y[splits["train"]], dtype=torch.float64)
    w = torch.linalg.solve(z_tr.T @ z_tr + len(z_tr) * chosen * torch.eye(space.dim, dtype=torch.float64),
                           z_tr.T @ (y_tr - y_tr.mean(0)))
    direct = (z_te @ w + y_tr.mean(0)).numpy()
    assert np.allclose(pred, direct, atol=1e-6)


def test_tile_type_whole_map_readout(tmp_path):
    from rlmt_repro.probing.episode_data import tile_type_queries
    from rlmt_repro.probing.episode_probes import probe_input, run_tile_type

    import numpy as np

    # a per-cell linear readout of a 243-dimensional map code needs more train maps than code dimensions
    rec, splits, _ = _load(tmp_path, n_episodes=400, steps=3)
    queries = tile_type_queries(rec, MAP_SIZE, MAP_CENTER, 2, np.random.default_rng(0))
    acc = {}
    for inp in ("enc_tiles", "none", "h"):
        x = probe_input(rec, inp, MAP_SIZE, MAP_CENTER, 8)
        for model in ("ridge", "rff"):
            m = _metrics(run_tile_type(rec, splits, x, model, _space_for(x, splits, model), queries, MAP_SIZE,
                                       MAP_CENTER, "cpu", 0, MLP_ARGS, 8, 128, "absolute"))
            acc[inp, model] = m["accuracy", "all"]
            assert ("accuracy", "seen") in m and ("accuracy", "never_seen") in m
    assert acc["enc_tiles", "ridge"] > 0.9, acc
    assert acc["none", "ridge"] < 0.45 and acc["h", "ridge"] < 0.45, acc


def test_egocentric_tile_probes_decode_the_current_view(tmp_path):
    """Positive control: with queries relative to the agent, the 3x3 tile view decodes in-view queries."""
    import numpy as np

    from rlmt_repro.probing.episode_data import tile_type_queries
    from rlmt_repro.probing.episode_probes import probe_input, run_tile_type

    rec, splits, _ = _load(tmp_path, n_episodes=400, steps=3)
    queries = tile_type_queries(rec, MAP_SIZE, MAP_CENTER, 3, np.random.default_rng(0))
    acc = {}
    for inp in ("tile_obs", "none"):
        x = probe_input(rec, inp, MAP_SIZE, MAP_CENTER, 8)
        for model in ("ridge", "rff", "mlp"):
            m = _metrics(run_tile_type(rec, splits, x, model, _space_for(x, splits, model, rff_dim=256), queries,
                                       MAP_SIZE, MAP_CENTER, "cpu", 0, MLP_ARGS, 8, 256, "egocentric"))
            acc[inp, model] = m["balanced_accuracy", "in_view"]
    # most train queries lie outside the view, and the view codes materials as 1/2/4: well above chance, not perfect
    assert acc["tile_obs", "ridge"] > 0.65 and acc["tile_obs", "mlp"] > 0.65, acc
    assert all(acc["none", model] < 0.45 for model in ("ridge", "rff", "mlp")), acc


def test_joint_random_feature_tile_probe_reads_state_and_query():
    import numpy as np

    from rlmt_repro.probing.analytic_probes import tile_type_joint

    rng = np.random.default_rng(3)
    n_rec, n_q = 400, 4000
    record = rng.integers(n_rec, size=n_q)
    query = rng.uniform(0, 1, size=(n_q, 2)).astype(np.float32)
    flag = rng.integers(2, size=n_rec)
    x = (np.eye(2)[flag] + 0.05 * rng.standard_normal((n_rec, 2))).astype(np.float32)
    labels = np.where(query[:, 0] < 0.5, flag[record], 2)  # needs both the record's flag and the queried side
    order = rng.permutation(n_q)
    splits = {"train": order[:2800], "validation": order[2800:3400], "test": order[3400:]}
    pred, (val_acc, _) = tile_type_joint(x, record, query, labels, splits, rff_dim=512, bandwidth=0.5, seed=0,
                                         device="cpu")
    assert len(pred) == 600 and val_acc > 0.9
    assert (pred == labels[splits["test"]]).mean() > 0.9


def test_cli_writes_long_results_and_predictions(tmp_path):
    from rlmt_repro.probing.episode_probes import RESULT_FIELDS, main

    d, config = write_collection(tmp_path)
    out = tmp_path / "out"
    argv = ["--episodes-dir", str(d), "--config-path", str(config), "--run-id", "synthetic", "--ckp", "7",
            "--record-set", "sampled", "--targets", "position,hp,tile_type", "--inputs", "c,none,agent_position",
            "--models", "linear,ridge,rff,mlp", "--split-seed", "0", "--refits", "2", "--queries-per-class", "2",
            "--query-dim", "8", "--query-frame", "absolute", "--query-strata", "all", "--mlp-batch-size", "64", "--mlp-max-steps", "40", "--mlp-eval-every", "10", "--mlp-patience", "2",
            "--mlp-lrs", "1e-3,3e-4", "--mlp-weight-decays", "0,1e-4", "--rff-dim", "64", "--device", "cpu",
            "--threads", "2", "--out-dir", str(out)]
    main(argv)
    with open(out / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == RESULT_FIELDS
    fits = {(r["target"], r["input"], r["model"], r["refit"]) for r in rows}
    # c and agent_position: position and hp with linear + ridge + 2 rff + 2 mlp, tile type with ridge + 2 rff + 2 mlp;
    # none: rff for tile type only
    assert len(fits) == 2 * (2 * 6 + 5) + (2 * 4 + 5)
    assert not any(inp == "none" and model == "rff" and target != "tile_type" for target, inp, model, _ in fits)
    strata = {r["stratum"] for r in rows if r["target"] == "tile_type"}
    assert {"all", "seen", "never_seen", "in_view"} <= strata and all(s.startswith("recency_") for s in strata - {"all", "seen", "never_seen", "in_view"})
    assert all(r["input_contains_target"] == "True" for r in rows if r["target"] == "position" and r["input"] == "agent_position")
    assert len(list(out.glob("pred_*.npz"))) == len(fits)
    with pytest.raises(SystemExit):
        main(argv)  # refuses to repeat fits whose predictions exist, so results are never duplicated or overwritten


def test_projected_inputs_pass_the_cli_validator():
    """probe_input handles c_pca64 by pattern, so the validator has to as well - otherwise the run dies at
    argument parsing with a list that does not mention the pattern at all."""
    import pytest

    from rlmt_repro.probing.episode_probes import CONTROL_INPUTS, _subset
    from rlmt_repro.probing.episode_data import INPUTS

    allowed = INPUTS + CONTROL_INPUTS
    _subset("c,c_pca64,c_rand64,h_pca64,obs,none", allowed, "inputs")     # must not raise
    with pytest.raises(SystemExit):
        _subset("c,c_pca64", allowed, "targets")                          # only inputs get the pattern
    with pytest.raises(SystemExit):
        _subset("c,c_banana64", allowed, "inputs")                        # a near-miss still fails loudly


def test_coordinate_ridge_passes_the_path_plus_spawn_control_on_400_lives_where_one_hot_ridge_does_not():
    """Position = spawn - displacement back to spawn: exactly linear in the input. A coordinate regression must
    recover it on a few hundred lives; a one-hot classifier over 33 cells per coordinate has ~12 lives per class."""
    import numpy as np

    from rlmt_repro.probing.analytic_probes import FeatureSpace, position, position_coordinates

    rng = np.random.default_rng(0)
    n, n_classes = 600, 33
    spawn = rng.integers(0, n_classes, (n, 2))
    pos = np.clip(spawn + rng.integers(-6, 7, (n, 2)), 0, n_classes - 1)
    noise = rng.standard_normal((n, 20))
    x = np.concatenate([spawn, spawn - pos, noise], 1).astype(np.float32)   # spawn, then (spawn - position), then junk
    splits = {"train": np.arange(400), "validation": np.arange(400, 500), "test": np.arange(500, 600)}
    space = FeatureSpace(x, splits, "cpu")
    coord, _ = position_coordinates(space, pos, n_classes, splits)
    onehot, _ = position(space, pos, n_classes, splits)
    assert (coord == pos[splits["test"]]).mean() > 0.95
    assert (onehot == pos[splits["test"]]).mean() < (coord == pos[splits["test"]]).mean()


def test_coordinate_ridge_refuses_targets_that_are_not_positions():
    import pytest as _pytest
    from rlmt_repro.probing import episode_probes
    for coord in ("ridge_coord", "mlp_coord"):
      with _pytest.raises(SystemExit, match=f"{coord} fits coordinates"):
        episode_probes.main(["--episodes-dir", "x", "--config-path", "x", "--run-id", "r", "--ckp", "1",
                             "--record-set", "sampled", "--targets", "water", "--inputs", "c", "--models", coord,
                             "--split-seed", "0", "--refits", "1", "--out-dir", "x", "--queries-per-class", "1",
                             "--query-dim", "4", "--mlp-batch-size", "8", "--mlp-max-steps", "1",
                             "--mlp-eval-every", "1", "--mlp-patience", "1", "--mlp-lrs", "1e-3",
                             "--mlp-weight-decays", "0", "--device", "cpu", "--threads", "1"])
