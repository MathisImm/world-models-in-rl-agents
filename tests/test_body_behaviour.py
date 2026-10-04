"""The projection and the paired bootstrap, which are the two places this analysis can go quietly wrong."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "body_behaviour", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "body_behaviour.py")
bb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bb)


def test_a_direction_with_no_length_becomes_nan_rather_than_zero():
    """An agent whose remembered cell is at its own position has no direction; scoring that as 0 would dilute the
    mean toward no effect instead of dropping the event."""
    d = pd.DataFrame({"own_dr": [3.0, 0.0], "own_dc": [4.0, 0.0]})
    u = bb.unit(d, "own")
    assert np.allclose(u[0], [0.6, 0.8])
    assert np.isnan(u[1]).all()


def test_the_bootstrap_resamples_episodes_not_events():
    """Events in one episode share a map and each other's behaviour. Resampling events would give an interval
    several times too narrow, which is the failure this whole design is trying to avoid."""
    rng = np.random.default_rng(0)
    n_ep, per = 40, 25
    ep = np.repeat(np.arange(n_ep), per * 2)
    arm = np.tile(np.array(["treated"] * per + ["noop"] * per), n_ep)
    shift = np.repeat(rng.normal(0, 1.0, n_ep), per * 2)      # whole episodes move together
    values = shift + rng.normal(0, 0.1, len(ep)) + (arm == "treated") * 0.5
    point, lo, hi, n = bb.paired_bootstrap(values, arm, ep, "treated", "noop", rng, 400)
    assert n == n_ep * per
    assert abs(point - 0.5) < 0.05
    assert lo < point < hi
    # pairing must cancel the episode-level shift, so the interval is narrow despite the large between-episode sd
    assert (hi - lo) < 0.2


def test_path_length_accumulates_steps_and_is_at_least_the_net_displacement():
    d = pd.DataFrame({"dr_1": [1.0], "dc_1": [0.0], "dr_2": [1.0], "dc_2": [1.0], "dr_3": [0.0], "dc_3": [1.0]})
    walked = bb.path_length(d, 3)
    net = np.linalg.norm(bb.displacement(d, 3), axis=1)
    assert np.isclose(walked[0], 3.0)          # three unit steps
    assert walked[0] >= net[0]
