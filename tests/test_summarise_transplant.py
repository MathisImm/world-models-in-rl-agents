"""The transplant signature: approach the implanted target, arrive, then keep searching near it."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "summarise_transplant.py"
_spec = importlib.util.spec_from_file_location("summarise_transplant", _path)
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def _event(path, target, arm="treated", need="thirsty", naive=1, episode=0, drank=0):
    row = {"run": "r", "arm": arm, "need": need, "recipient_naive": naive, "episode": episode, "drank": drank,
           "injected_dr": target[0], "injected_dc": target[1]}
    for k in range(1, 17):
        dr, dc = path[k - 1] if k <= len(path) else (np.nan, np.nan)
        row[f"dr_{k}"], row[f"dc_{k}"] = dr, dc
    return row


def test_an_agent_that_walks_to_the_implanted_target_and_searches_there_scores_the_signature():
    target = (0, 4)
    walk = [(0, 1), (0, 2), (0, 3), (0, 4)] + [(1, 4), (0, 5), (-1, 4), (0, 3)] * 3    # arrive at step 3, stay close
    away = [(0, -k) for k in range(1, 17)]                                                # ignores the memory
    d = pd.DataFrame([_event(walk, target), _event(away, target, arm="placebo")])
    m = st.event_metrics(d)
    assert m.loc[0, "cos_injected_4"] > 0.99 and m.loc[1, "cos_injected_4"] < -0.99
    assert m.loc[0, "approach_4"] == 4 and m.loc[1, "approach_4"] < 0
    assert m.loc[0, "arrived"] == 1 and m.loc[1, "arrived"] == 0
    assert m.loc[0, "dwell_after"] == 1.0 and np.isnan(m.loc[1, "dwell_after"])


def test_steps_after_death_are_not_scored():
    d = pd.DataFrame([_event([(0, 1), (0, 2)], (0, 4))])       # dies after two steps
    m = st.event_metrics(d)
    assert not np.isnan(m.loc[0, "cos_injected_2"]) and np.isnan(m.loc[0, "cos_injected_4"])
    assert m.loc[0, "arrived"] == 0


def test_episode_bootstrap_equals_concatenating_the_drawn_episodes():
    """The vectorised bootstrap must give exactly what resampling whole episodes and pooling their events gives."""
    rng = np.random.default_rng(3)
    episodes = rng.integers(0, 12, 200)
    treated = rng.random(200) < 0.4
    values = rng.normal(size=200)
    unique = np.unique(episodes)
    index = np.searchsorted(unique, episodes)
    counts = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                       for _ in range(50)])
    fast = st._si.difference_draws(index, treated, values, counts)
    for row, got in zip(counts, fast):
        mask = np.concatenate([np.repeat(np.flatnonzero(index == e)[None], c, 0).ravel() for e, c in enumerate(row)])
        t, p = mask[treated[mask]], mask[~treated[mask]]
        want = values[t].mean() - values[p].mean() if len(t) and len(p) else np.nan
        assert np.isclose(got, want, equal_nan=True)
