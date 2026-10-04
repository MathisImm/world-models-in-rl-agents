"""Linearised dynamics: gains of a real LSTM step recover what a hand-built step does with the state."""
import numpy as np
import torch

from rlmt_repro.collection import dynamics as dyn


def _memory_lstm(d, n_in, output_open=True):
    """An LSTM step that keeps c exactly (forget gate open, input gate shut) and shows it in h."""
    lstm = torch.nn.LSTM(n_in, d)
    with torch.no_grad():
        for p in lstm.parameters():
            p.zero_()
        bias = lstm.bias_ih_l0
        bias[0:d] = -30.0          # input gate shut
        bias[d:2 * d] = 30.0       # forget gate open
        bias[3 * d:] = 30.0 if output_open else -30.0
    return lstm


def _readouts(rng, d, names_dims):
    out = {}
    for name, k in names_dims.items():
        w = rng.normal(size=(d, k))
        out[name] = (w, rng.normal(size=k), w.copy())   # identity covariance: axes = W
    return out


def test_a_step_that_keeps_c_carries_c_perturbations_and_ignores_h_perturbations():
    rng = np.random.default_rng(0)
    d, n_in = 12, 5
    lstm = _memory_lstm(d, n_in)
    variables = ("position", "water")
    readouts_c = _readouts(rng, d, {"position": 2, "water": 1})
    readouts_h = _readouts(rng, d, {"position": 2, "water": 1})
    x, h_prev, c_prev = rng.normal(size=n_in), rng.normal(size=d) * 0.1, rng.normal(size=d) * 0.1
    gains, cross, base = dyn.step_gains(lstm, x, h_prev, c_prev, readouts_c, readouts_h, variables, eps=0.05)
    assert np.allclose(gains[("position", "c_only", "c")], np.eye(2), atol=1e-3)
    assert np.allclose(gains[("position", "h_only", "c")], 0, atol=1e-6)
    assert np.allclose(gains[("position", "both", "c")], np.eye(2), atol=1e-3)
    assert np.allclose(gains[("water", "c_only", "c")], [[1.0]], atol=1e-3)
    assert np.allclose(base["position"][0], c_prev @ readouts_c["position"][0] + readouts_c["position"][1], atol=1e-4)
    columns = dyn.gain_columns(variables, readouts_c)
    assert "gain_position_both_c_01" in columns and "gain_water_h_only_h_00" in columns


def test_a_step_that_overwrites_c_from_the_input_has_zero_gain():
    rng = np.random.default_rng(1)
    d, n_in = 10, 4
    lstm = torch.nn.LSTM(n_in, d)
    with torch.no_grad():
        for p in lstm.parameters():
            p.zero_()
        lstm.bias_ih_l0[0:d] = 30.0        # input gate open
        lstm.bias_ih_l0[d:2 * d] = -30.0   # forget gate shut
        lstm.weight_ih_l0[2 * d:3 * d] = torch.as_tensor(rng.normal(size=(d, n_in)), dtype=torch.float32)
    readouts_c = _readouts(rng, d, {"position": 2})
    readouts_h = _readouts(rng, d, {"position": 2})
    gains, _, _ = dyn.step_gains(lstm, rng.normal(size=n_in), rng.normal(size=d) * 0.1, rng.normal(size=d) * 0.1,
                                 readouts_c, readouts_h, ("position",), eps=0.05)
    assert np.allclose(gains[("position", "both", "c")], 0, atol=1e-4)


def test_edit_vectors_move_the_readout_by_one_unit_each():
    rng = np.random.default_rng(2)
    d = 9
    w = rng.normal(size=(d, 2))
    axes = rng.normal(size=(d, 2))
    vectors = dyn.edit_vectors((w, np.zeros(2), axes))
    assert np.allclose(vectors @ w, np.eye(2))


def test_summary_recovers_an_integrating_position_code_and_a_carried_gain():
    import importlib.util
    import pathlib

    import pandas as pd

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "dynamics_summary.py"
    spec = importlib.util.spec_from_file_location("dynamics_summary", path)
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    rng = np.random.default_rng(3)
    n = 600
    move = rng.integers(-1, 2, size=(n, 2))
    prev = rng.normal(size=(n, 2)) * 5
    frame = pd.DataFrame({"run": "pilot_x_s1", "episode": np.arange(n) // 10, "need": "sated", "home_known": 1,
                          "water_known": 1, "move_dr": move[:, 0], "move_dc": move[:, 1], "food_level": 90.0,
                          "water_level": 90.0,
                          "tick": rng.integers(0, 400, n), "home_dr": rng.integers(0, 20, n), "home_dc": 0})
    for i in range(2):
        frame[f"decoded_prev_position_c_{i}"] = prev[:, i]
        frame[f"decoded_now_position_c_{i}"] = prev[:, i] + move[:, i] + 0.1 * rng.normal(size=n)
        frame[f"decoded_prev_home_water_c_{i}"] = prev[:, i]
        frame[f"decoded_now_home_water_c_{i}"] = prev[:, i] - move[:, i]
        for j in range(2):
            frame[f"gain_position_both_c_{i}{j}"] = (0.9 if i == j else 0.0) + 0.01 * rng.normal(size=n)
    rows = pd.DataFrame(ds.summarise(frame, np.random.default_rng(4), 100))
    rows = rows[rows.need == "all"]
    integration = rows[rows.kind == "integration"].set_index("variable")
    assert abs(integration.loc["position", "value"] - 1) < 0.05 and abs(integration.loc["home_water", "value"] + 1) < 1e-6
    gain = rows[(rows.kind == "gain") & (rows.variable == "position")].iloc[0]
    assert abs(gain.value - 0.9) < 0.01 and gain.ci_low < 0.9 < gain.ci_high


def _need_frame(rng, n, age_effect, need_effect):
    """Gains that rise with age by `age_effect` and with thirst by `need_effect`; thirsty states are the older ones,
    as they are in the runs (median tick 473 against 318 on m96 struct 150). Half of the "sated" states are hungry,
    as 31-67 % of them are in the runs, so the contrast has to pick out the fed ones itself."""
    import pandas as pd

    need = np.where(rng.random(n) < 0.35, "thirsty", "sated")
    tick = np.where(need == "thirsty", rng.integers(120, 400, n), rng.integers(0, 280, n))
    home = rng.integers(0, 20, n)
    food = np.where(need == "thirsty", 90.0, np.where(rng.random(n) < 0.5, 20.0, 90.0))
    gain = 0.5 + age_effect * (tick / 400) + need_effect * (need == "thirsty") + 0.02 * rng.normal(size=n)
    frame = pd.DataFrame({"run": "pilot_x_s1", "episode": np.arange(n) // 10, "need": need, "tick": tick,
                          "home_known": 1, "home_dr": home, "home_dc": 0, "water_known": 1, "food_level": food,
                          "water_level": np.where(need == "thirsty", 20.0, 90.0),
                          "move_dr": 0.0, "move_dc": 0.0})
    for i in range(2):
        for j in range(2):
            frame[f"gain_home_water_both_c_{i}{j}"] = np.where(i == j, gain, 0.0)
    return frame


def test_the_need_gap_drops_a_gain_difference_that_is_really_an_age_difference():
    import importlib.util
    import pathlib

    import pandas as pd

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "dynamics_summary.py"
    spec = importlib.util.spec_from_file_location("dynamics_summary", path)
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)

    rng = np.random.default_rng(8)
    raw = _need_frame(rng, 6000, age_effect=0.4, need_effect=0.0)
    columns = [c for c in raw.columns if c.startswith("gain_") and c[-2] == c[-1]]   # the diagonal, as the summary
    unmatched = (raw[raw.need == "thirsty"][columns].to_numpy().mean()
                 - raw[raw.need == "sated"][columns].to_numpy().mean())
    groups = ds.need_groups(raw, 40, 70)
    assert set(groups.dropna()) == {"thirsty", "hungry", "fed"}               # "sated" is split, not trusted
    assert unmatched > 0.1                                                    # what a raw split would have reported
    thirsty = lambda rows: rows[rows["mode"] == "thirsty - fed"].set_index("variable")
    confounded = thirsty(pd.DataFrame(ds.need_rows(raw, np.random.default_rng(9), 200)))
    assert confounded.loc["home_water", "value"] < 0.3 * unmatched            # matching removes most of it
    real = thirsty(pd.DataFrame(ds.need_rows(_need_frame(rng, 6000, age_effect=0.4, need_effect=0.15),
                                             np.random.default_rng(9), 200)))
    assert real.loc["home_water", "ci_low"] > 0.1                             # a true need effect survives matching
