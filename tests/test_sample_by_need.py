"""sample_by_need counts the plotted events per map, need and seed, and stops on a missing seed or checkpoint."""
import importlib.util
import pathlib

import pandas as pd
import pytest


def _load():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "sample_by_need.py"
    spec = importlib.util.spec_from_file_location("sample_by_need", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fade(seeds=(1, 2, 3, 4, 5), ckp=2000):
    rows = []
    for s in seeds:
        for need, n in (("thirsty", 100), ("fed", 20)):
            for arm, extra in (("fade_000", 0), ("fade_100", 7)):
                rows.append({"run": f"mt2_s64_structds_tiles0064_s{s}", "need": need, "arm": arm, "metric": "drank",
                             "events": n + s + extra, "seed": s, "ckp": ckp})
            rows.append({"run": f"mt2_s64_unstr_tiles0045_s{s}", "need": need, "arm": "fade_000", "metric": "drank",
                         "events": 5, "seed": s, "ckp": ckp})
    return pd.DataFrame(rows)


def test_counts_take_the_named_arm_and_map_per_seed():
    sn = _load()
    n = sn.counts(_fade(), {"arm": "fade_000", "metric": "drank", "map": ["s64"]}, "events", "x")
    fed = n[n.need == "fed"].sort_values("seed")
    assert set(n["map"]) == {"s64"} and fed.events.tolist() == [21, 22, 23, 24, 25]


def test_rotation_bins_are_summed():
    sn = _load()
    d = pd.DataFrame([{"run": f"mt2_s64_structds_tiles0045_s{s}", "need": "hungry", "bin": b, "events": 10, "seed": s}
                      for s in range(1, 6) for b in range(8)])
    assert (sn.counts(d, {}, "events", "x").events == 80).all()


def test_a_missing_seed_or_other_checkpoint_stops():
    sn = _load()
    with pytest.raises(SystemExit, match="seeds"):
        sn.counts(_fade(seeds=(1, 2, 3, 4)), {"arm": "fade_000"}, "events", "x")
    with pytest.raises(SystemExit, match="checkpoints"):
        sn.counts(_fade(ckp=1000), {"arm": "fade_000"}, "events", "x")
    with pytest.raises(SystemExit, match="no rows"):
        sn.counts(_fade(), {"arm": "fade_050"}, "events", "x")


def test_a_file_without_runs_takes_its_fixed_map_and_one_window():
    sn = _load()
    d = pd.DataFrame([{"seed": s, "need": "thirsty", "step": k, "arm": "fade_000", "metric": "drank_at_home", "events": 50 + s}
                      for s in range(1, 6) for k in (4, 8, 16)])
    n = sn.counts(d, {"arm": "fade_000", "step": 16, "_map": "s64"}, "events", "x")
    assert set(n["map"]) == {"s64"} and n.sort_values("seed").events.tolist() == [51, 52, 53, 54, 55]
    with pytest.raises(SystemExit, match="no run column"):
        sn.counts(d, {"arm": "fade_000"}, "events", "x")
