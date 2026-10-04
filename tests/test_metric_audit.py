"""The case that motivates the audit: Euclidean and Manhattan can rank two cells differently."""
import importlib.util
import pathlib

import numpy as np

_s = importlib.util.spec_from_file_location(
    "ma", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "metric_audit.py")
ma = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ma)


def test_euclidean_and_manhattan_disagree_on_a_diagonal_versus_an_axis_cell():
    """A diagonal cell at (3,3) is 4.24 away by Euclidean and 6 steps by Manhattan; an axis cell at (0,5) is 5.0
    and 5. With 4-connected moves the agent reaches the axis cell first, so Euclidean picks the slower target."""
    d = np.array([[3, 3], [0, 5]])
    euc = int(np.argmin((d ** 2).sum(1)))
    man = int(np.argmin(np.abs(d).sum(1)))
    assert euc == 0 and man == 1, "this is the disagreement the audit counts"
    assert np.abs(d[euc]).sum() - np.abs(d[man]).sum() == 1   # one extra step of walking


def test_apex_chebyshev_understates_travel_except_on_an_axis():
    """Chebyshev equals Manhattan only when the offset is axis-aligned; off-axis it is smaller, up to 2x."""
    for off, cheb, man in (((5, 0), 5, 5), ((5, 5), 5, 10), ((4, 2), 4, 6)):
        o = np.array(off)
        assert np.abs(o).max() == cheb
        assert np.abs(o).sum() == man
        assert cheb <= man <= 2 * cheb
