"""The simulated power must agree with the analytic noncentral-t power where that exists, and hold the type I error."""
import importlib.util
import pathlib

import numpy as np
from scipy import stats

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "sweep_power.py"
_spec = importlib.util.spec_from_file_location("sweep_power", _path)
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)


def test_slope_power_matches_the_noncentral_t_for_independent_runs():
    rng = np.random.default_rng(0)
    x = np.log(np.array([16, 20, 25, 30, 50, 80, 160]))
    beta, sd, seeds = -40.0, 60.0, 3
    means = beta * (x - x.mean())
    sim = sp.slope_power(means, x, seeds, sd, 0.0, 0.05, 20000, rng, paired=False)
    xc = x - x.mean()
    df = seeds * len(x) - 2
    ncp = beta * np.sqrt(seeds * (xc ** 2).sum()) / sd
    crit = stats.t.ppf(0.975, df)
    analytic = 1 - stats.nct.cdf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
    assert abs(sim - analytic) < 0.02


def test_type_one_error_holds_with_and_without_seed_effects():
    rng = np.random.default_rng(1)
    x = np.array([0.01, 0.05, 0.10, 0.15, 0.20])
    flat = np.zeros(5)
    for share in (0.0, 0.5):
        assert abs(sp.slope_power(flat, x, 5, 16.0, share, 0.05, 20000, rng) - 0.05) < 0.012
        assert abs(sp.adjacent_power(flat, 5, 16.0, share, 0.05, 20000, rng)[0] - 0.05) < 0.012


def test_pairing_by_seed_removes_the_seed_variance():
    rng = np.random.default_rng(2)
    x = np.array([0.01, 0.05, 0.10, 0.15, 0.20])
    means = -200 * (x - x.mean())
    paired = sp.slope_power(means, x, 5, 30.0, 0.9, 0.05, 8000, rng, paired=True)
    unpaired = sp.slope_power(means, x, 5, 30.0, 0.9, 0.05, 8000, rng, paired=False)
    assert paired > unpaired + 0.15
