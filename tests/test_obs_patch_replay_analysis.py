"""The observation-patch and replay analyses recover effects planted in synthetic rows."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd


def _load(name):
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_obs_patch_analysis_finds_a_perceived_thirst_effect_and_no_food_effect():
    op = _load("obs_patch")
    rng = np.random.default_rng(0)
    n = 3000
    arm = np.array(["treated", "noop", "food"] * (n // 3))
    angle = rng.uniform(-np.pi, np.pi, n)
    own = 6 * np.stack([np.sin(angle), np.cos(angle)], 1)
    toward = np.where(arm == "treated", 0.6, -0.3) + 0.2 * rng.normal(size=n)   # sated agents shown thirst approach
    toward = np.clip(toward, -1, 1)
    move = angle + np.arccos(toward) * rng.choice([-1, 1], n)
    frame = pd.DataFrame({"experiment": "obs_patch", "run": "pilot_x_s1", "episode": np.arange(n) // 6, "arm": arm,
                          "need": "sated", "own_dr": own[:, 0], "own_dc": own[:, 1], "drank": (arm == "treated") * 1,
                          "dr_4": 4 * np.sin(move), "dc_4": 4 * np.cos(move)})
    rows = pd.DataFrame(op.summarise(frame, [4], np.random.default_rng(1)))
    get = lambda metric, contrast: rows[(rows.metric == metric) & (rows.contrast == contrast)].iloc[0]
    assert get("toward_water_4", "treated - noop").ci_low > 0.7
    food = get("toward_water_4", "food - noop")
    assert food.ci_low < 0 < food.ci_high


def test_replay_similarity_tells_a_donor_follower_from_an_own_path_follower():
    rs = _load("replay_similarity")
    rng = np.random.default_rng(2)
    n, steps = 1200, 4
    own_cf = np.cumsum(rng.choice([-1, 1], size=(n, steps, 2)), 1)
    donor_cf = np.cumsum(rng.choice([-1, 1], size=(n, steps, 2)), 1)
    arm = np.where(np.arange(n) % 2 == 0, "treated", "placebo")
    real = np.where((arm == "treated")[:, None, None], donor_cf, own_cf)
    cols = {"run": "pilot_x_s1", "episode": np.arange(n) // 4, "need": "thirsty", "arm": arm, "prior_events": 0,
            "replay_prefix_ok": 1, "donor_replay_prefix_ok": 1, "injected_dr": 5.0, "injected_dc": 0.0}
    for k in range(1, steps + 1):
        cols[f"dr_{k}"], cols[f"dc_{k}"] = real[:, k - 1, 0], real[:, k - 1, 1]
        cols[f"cf_dr_{k}"], cols[f"cf_dc_{k}"] = own_cf[:, k - 1, 0], own_cf[:, k - 1, 1]
        cols[f"donor_cf_dr_{k}"], cols[f"donor_cf_dc_{k}"] = donor_cf[:, k - 1, 0], donor_cf[:, k - 1, 1]
    rows = pd.DataFrame(rs.summarise(pd.DataFrame(cols), [4], np.random.default_rng(3)))
    closer = rows[rows.metric == "closer_to_donor"].set_index("arm").value
    assert closer["treated"] > 0.9 and closer["placebo"] < 0.2


def test_obs_patch_within_k_reads_the_per_step_gains_and_refuses_files_without_them():
    op = _load("obs_patch")
    n = 1200
    arm = np.array(["treated", "noop", "food"] * (n // 3))
    cols = {"experiment": "obs_patch", "run": "x_s1", "episode": np.arange(n) // 6, "arm": arm, "need": "thirsty",
            "own_dr": 3.0, "own_dc": 0.0, "dr_4": 1.0, "dc_4": 0.0, "dr_8": 1.0, "dc_8": 0.0}
    for j in range(1, 9):
        cols[f"water_gain_{j}"] = np.where((arm == "noop") & (j == 6), 20.0, 0.0)   # noop drinks at step 6 only
        cols[f"food_gain_{j}"] = 0.0
    cols["water_gain_8"] = np.where(np.arange(n) % 2 == 0, np.nan, cols["water_gain_8"])   # died before step 8
    frame = pd.DataFrame(cols).assign(drank=(arm == "noop") * 1)
    rows = pd.DataFrame(op.summarise(frame, [4, 8], np.random.default_rng(1), within=True))
    get = lambda metric, contrast: rows[(rows.metric == metric) & (rows.contrast == contrast)].iloc[0].value
    assert get("drank_4", "noop mean") == 0 and get("drank_8", "noop mean") == 1
    assert get("drank_8", "treated - noop") == -1 and get("ate_8", "treated - noop") == 0
    try:
        op.summarise(frame.drop(columns=["water_gain_3"]), [4], np.random.default_rng(1), within=True)
    except ValueError:
        pass
    else:
        raise AssertionError("a file without the per-step gains must raise")
