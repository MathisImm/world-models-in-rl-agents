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
    pd.DataFrame({"run": ["r", "r"], "ckp": [5000, 5000], "episode": [0, 1], "arm": ["noop", "treated"]}).to_csv(a, index=False)
    pd.DataFrame({"run": ["r"], "ckp": [5000], "episode": [2], "arm": ["noop"]}).to_csv(b, index=False)
    pd.DataFrame({"run": ["r"], "ckp": [2000], "episode": [2], "arm": ["noop"]}).to_csv(c, index=False)
    d = pr.pooled([str(a), str(b)])
    assert list(d.episode) == [0, 1, 2 + pr.POOL_STRIDE]
    e, f = tmp_path / "e.csv", tmp_path / "f.csv"          # an empty design column (obs_patch: edit_target) is no clash
    pd.DataFrame({"run": ["r"] * 2, "ckp": [5000] * 2, "episode": [0, 1], "arm": ["noop"] * 2,
                  "edit_target": [float("nan")] * 2}).to_csv(e, index=False)
    pd.DataFrame({"run": ["r"], "ckp": [5000], "episode": [0], "arm": ["noop"],
                  "edit_target": [float("nan")]}).to_csv(f, index=False)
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
           "ate": 0.0, "drank": 0.0}
    row.update({f"back_d{a}_{j}": float("nan") for j in range(1, 17) for a in "rc"})
    step = {f"d{a}_{j}": (0.0 if a == "r" else float(j)) for j in range(1, k + 1) for a in "rc"}
    part = lambda eps: pd.DataFrame([dict(row, arm=arm, episode=e, **step) for e in eps for arm in ("food", "noop")])
    a, b = tmp_path / "shard.csv", tmp_path / "shard_from3.csv"
    part(range(3)).to_csv(a, index=False)
    part(range(3, 5)).to_csv(b, index=False)
    pdm.main([str(a), str(b), "--pool", "--steps", "2,4", "--draws", "20"])
    out = capsys.readouterr().out
    assert out.count("== ") == 1 and "(5 events)" in out
