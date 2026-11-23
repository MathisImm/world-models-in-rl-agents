"""prereturn.py: distance gained toward the main water, against the noop arm."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "prereturn.py"
_spec = importlib.util.spec_from_file_location("prereturn", _path)
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


def test_closer_is_the_manhattan_distance_gained_and_treated_is_compared_with_noop():
    n = 200
    d = pd.DataFrame({"arm": ["treated"] * n + ["noop"] * n, "episode": np.r_[np.arange(n), np.arange(n)] % 50,
                      "home_dr": 6.0, "home_dc": -2.0, "drank": np.r_[np.ones(n), np.zeros(n)], "ate": 0.0, "resource": "water",
                      "dr_8": np.r_[np.full(n, 4.0), np.full(n, -2.0)], "dc_8": 0.0})
    assert np.allclose(pr.closer(d, 8)[:2], [4.0, 4.0]) and np.allclose(pr.closer(d, 8)[-1], -2.0)
    table, _ = pr.summarise(d, [8], np.random.default_rng(0), 100)
    t = table.set_index(["measure", "arm"])
    assert np.isclose(t.loc[("closer_8", "treated"), "minus_noop"], 6.0)
    assert np.isclose(t.loc[("drank", "treated"), "minus_noop"], 1.0)


def test_within_counts_consumption_in_the_first_k_steps_and_needs_the_per_step_gains():
    import pytest
    n = 40
    d = pd.DataFrame({"arm": ["treated"] * n + ["noop"] * n, "episode": np.r_[np.arange(n), np.arange(n)] % 10,
                      "home_dr": 3.0, "home_dc": 0.0, "drank": 1.0, "ate": 0.0, "resource": "water",
                      **{f"{c}_{j}": 0.0 for c in ("dr", "dc") for j in range(1, 5)}})
    for j in range(1, 5):   # treated drinks at step 1, noop at step 3; nobody eats
        d[f"water_gain_{j}"] = np.r_[np.full(n, 5.0 if j == 1 else 0.0), np.full(n, 5.0 if j == 3 else 0.0)]
        d[f"food_gain_{j}"] = np.nan if j == 2 else 0.0   # a step the agent did not live through counts as nothing
    table, _ = pr.summarise(d, [2, 4], np.random.default_rng(0), 50, within=True)
    t = table.set_index(["measure", "arm"])
    assert np.isclose(t.loc[("drank_2", "treated"), "minus_noop"], 1.0)
    assert np.isclose(t.loc[("drank_4", "treated"), "minus_noop"], 0.0)
    assert np.isclose(t.loc[("ate_4", "treated"), "minus_noop"], 0.0)
    with pytest.raises(SystemExit):
        pr.summarise(d.drop(columns="water_gain_4"), [4], np.random.default_rng(0), 50, within=True)


def test_arrival_is_first_passage_and_the_first_drink_is_placed_where_it_happened():
    # main water 4 tiles north; agent A walks there (arrives at step 3, next to the cell), drinks at step 4 (from the
    # cell of step 3) and walks off at step 5; agent B drinks elsewhere at step 2 and never arrives; agent C's life
    # ends after step 1; agent D stands diagonal to the main water at step 3, from where it cannot drink
    d = pd.DataFrame({"arm": ["treated", "treated", "noop", "noop"], "episode": [0, 1, 2, 3], "home_dr": -4.0,
                      "home_dc": 0.0})
    path = {"A": [-1, -2, -3, -3, -1], "B": [0, 1, 1, 1, 1], "C": [-1, np.nan, np.nan, np.nan, np.nan],
            "D": [-1, -2, -3, -3, -3]}
    side = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 1.0}
    drink = {"A": [0, 0, 0, 4, 0], "B": [0, 4, 0, 0, 0], "C": [0, 0, 0, 0, 0], "D": [0, 0, 0, 0, 0]}
    for j in range(1, 6):
        d[f"dr_{j}"] = [path[a][j - 1] for a in "ABCD"]
        d[f"dc_{j}"] = [side[a] if np.isfinite(path[a][j - 1]) else np.nan for a in "ABCD"]
        d[f"water_gain_{j}"] = [drink[a][j - 1] for a in "ABCD"]
        d[f"food_gain_{j}"] = 0.0
    assert pr.at_home(d, 2).tolist() == [0, 0, 0, 0] and pr.at_home(d, 3).tolist() == [1, 0, 0, 0]   # D diagonal
    assert pr.at_home(d, 0).tolist() == [0, 0, 0, 0]
    assert pr.reached(d, 5).tolist() == [1, 0, 0, 0]                   # A has left by step 5 and still counts
    assert pr.first_drink_at_home(d, 5).tolist() == [1, 0, 0, 0]       # B drank, but not at the main water
    assert pr.first_drink_at_home(d, 3).tolist() == [0, 0, 0, 0]       # A's drink comes at step 4
    c = pr.curves(d, 5).set_index(["step", "arm"])
    assert c.loc[(2, "treated"), "drank"] == 0.5 and c.loc[(2, "treated"), "drank_at_home"] == 0.0
    assert c.loc[(5, "treated"), ["reached", "drank", "drank_at_home"]].tolist() == [0.5, 1.0, 0.5]


def test_a_foliage_file_is_refused_toward_home_and_scored_toward_its_own_target():
    import numpy as np
    import pandas as pd
    import pytest

    n = 40
    d = pd.DataFrame({"arm": ["food"] * n + ["noop"] * n, "episode": np.r_[np.arange(n), np.arange(n)] % 20,
                      "home_dr": 6.0, "home_dc": 0.0, "own_dr": 0.0, "own_dc": 5.0, "drank": 0.0, "ate": 1.0,
                      "resource": "foliage", "dr_4": 0.0, "dc_4": np.r_[np.full(n, 3.0), np.zeros(n)]})
    with pytest.raises(SystemExit, match="toward own"):
        pr.summarise(d, [4], np.random.default_rng(0), 50)
    table, _ = pr.summarise(d, [4], np.random.default_rng(0), 50, toward="own")
    row = table[(table.measure == "closer_4") & (table.arm == "food")].iloc[0]
    assert row.minus_noop == pytest.approx(3.0)


def test_patch_destination_counts_outward_moves_against_noop():
    import importlib.util
    import pathlib

    import numpy as np
    import pandas as pd
    import pytest

    spec = importlib.util.spec_from_file_location(
        "patch_destination", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "patch_destination.py")
    pdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pdm)
    n, k = 30, 4
    row = {"own_dr": 0.0, "own_dc": 4.0, "foliage_dr": 0.0, "foliage_dc": 4.0, "home_dr": 4.0, "home_dc": 0.0,
           "explored_dr": 0.0, "explored_dc": 1.0, "resource": "foliage", "ate": 0.0, "drank": 0.0}
    row.update({f"back_d{a}_{j}": float("nan") for j in range(1, 17) for a in "rc"})
    food = {f"d{a}_{j}": (0.0 if a == "r" else -float(j)) for j in range(1, k + 1) for a in "rc"}   # away from both
    noop = {f"d{a}_{j}": (0.0 if a == "r" else float(j)) for j in range(1, k + 1) for a in "rc"}   # toward foliage
    d = pd.DataFrame([dict(row, arm="food", episode=i, **food) for i in range(n)]
                     + [dict(row, arm="noop", episode=i, **noop) for i in range(n)])
    t = pdm.table(d, "food", [k], np.random.default_rng(0), 50).set_index("measure")
    assert t.loc["closer_own", "minus_noop"] == pytest.approx(-8.0)     # -4 against +4 tiles toward the foliage
    assert t.loc["outward", "minus_noop"] == pytest.approx(2.0)   # centre 1 tile ahead: +4 tiles away against +2
    assert t.loc["moves", "minus_noop"] == pytest.approx(0.0)


def test_prereturn_pools_a_stopped_shard_and_its_continuation(tmp_path):
    import importlib.util
    import pathlib

    import pandas as pd
    import pytest

    spec = importlib.util.spec_from_file_location(
        "prereturn", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "prereturn.py")
    pr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pr)
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    pd.DataFrame({"run": ["r", "r", "r"], "ckp": [5000] * 3, "episode": [0, 1, 1], "arm": ["noop", "treated", "food"],
                  "replay_prefix_ok": [1, 1, 0]}).to_csv(a, index=False)
    pd.DataFrame({"run": ["r"], "ckp": [5000], "episode": [2], "arm": ["noop"], "replay_prefix_ok": [1]}).to_csv(b, index=False)
    pd.DataFrame({"run": ["r"], "ckp": [2000], "episode": [2], "arm": ["noop"], "replay_prefix_ok": [1]}).to_csv(c, index=False)
    d = pr.pooled([str(a), str(b)])                        # the replay of the food event departed: left out (23 Nov)
    assert list(d.episode) == [0, 1, 2 + pr.POOL_STRIDE] and "food" not in set(d.arm)
    assert len(pr.pooled([str(a), str(b)], agreed_only=False)) == 4
    e, f = tmp_path / "e.csv", tmp_path / "f.csv"          # an empty design column (obs_patch: edit_target) is no clash
    pd.DataFrame({"run": ["r"] * 2, "ckp": [5000] * 2, "episode": [0, 1], "arm": ["noop"] * 2,
                  "edit_target": [float("nan")] * 2, "replay_prefix_ok": [1, 1]}).to_csv(e, index=False)
    pd.DataFrame({"run": ["r"], "ckp": [5000], "episode": [0], "arm": ["noop"],
                  "edit_target": [float("nan")], "replay_prefix_ok": [1]}).to_csv(f, index=False)
    assert len(pr.pooled([str(e), str(f)])) == 3
    with pytest.raises(SystemExit, match="differ in ckp"):
        pr.pooled([str(a), str(c)])


def test_patch_destination_pools_a_stopped_shard_and_its_continuation(tmp_path, capsys):
    import importlib.util
    import pathlib

    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "patch_destination", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "patch_destination.py")
    pdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pdm)
    k = 4
    row = {"run": "r", "ckp": 2000, "need": "fed", "own_dr": 0.0, "own_dc": 4.0, "foliage_dr": 0.0, "foliage_dc": 4.0,
           "home_dr": 4.0, "home_dc": 0.0, "explored_dr": 0.0, "explored_dc": 1.0, "resource": "foliage",
           "ate": 0.0, "drank": 0.0, "replay_prefix_ok": float("nan")}   # not a replayed run
    row.update({f"back_d{a}_{j}": float("nan") for j in range(1, 17) for a in "rc"})
    step = {f"d{a}_{j}": (0.0 if a == "r" else float(j)) for j in range(1, k + 1) for a in "rc"}
    part = lambda eps: pd.DataFrame([dict(row, arm=arm, episode=e, **step) for e in eps for arm in ("food", "noop")])
    a, b = tmp_path / "shard.csv", tmp_path / "shard_from3.csv"
    part(range(3)).to_csv(a, index=False)
    part(range(3, 5)).to_csv(b, index=False)
    pdm.main([str(a), str(b), "--pool", "--steps", "2,4", "--draws", "20"])
    out = capsys.readouterr().out
    assert out.count("== ") == 1 and "(5 events)" in out


def test_arrival_table_compares_first_arrival_with_noop():
    n = 60
    d = pd.DataFrame({"arm": ["treated"] * n + ["noop"] * n, "episode": np.r_[np.arange(n), np.arange(n)] % 20,
                      "home_dr": -3.0, "home_dc": 0.0})
    for j in range(1, 5):   # treated stands next to the main water from step 2, noop never
        d[f"dr_{j}"] = np.r_[np.full(n, -2.0 if j >= 2 else 0.0), np.zeros(n)]
        d[f"dc_{j}"] = 0.0
    t = pr.arrival_table(d, [1, 4], np.random.default_rng(0), 50).set_index("step")
    assert t.loc[1, "minus_noop"] == 0.0 and t.loc[4, "minus_noop"] == 1.0 and t.loc[4, "noop"] == 0.0


def test_arrival_table_counts_drinking_anywhere_and_refuses_unknown_measures():
    import pytest
    n = 40
    d = pd.DataFrame({"arm": ["treated"] * n + ["noop"] * n, "episode": np.r_[np.arange(n), np.arange(n)] % 10,
                      "home_dr": -3.0, "home_dc": 0.0})
    for j in range(1, 5):   # neither arm reaches the main water; treated drinks elsewhere at step 3, noop never
        d[f"dr_{j}"], d[f"dc_{j}"] = 0.0, 5.0
        d[f"water_gain_{j}"] = np.r_[np.full(n, 4.0 if j == 3 else 0.0), np.zeros(n)]
        d[f"food_gain_{j}"] = 0.0
    rng = np.random.default_rng(0)
    t = pr.arrival_table(d, [2, 4], rng, 50, measure="drank").set_index("step")
    assert t.loc[2, "treated"] == 0.0 and t.loc[4, "treated"] == 1.0 and t.loc[4, "noop"] == 0.0
    assert pr.arrival_table(d, [4], rng, 50).treated.tolist() == [0.0]
    with pytest.raises(SystemExit):
        pr.arrival_table(d, [4], rng, 50, measure="ate")
