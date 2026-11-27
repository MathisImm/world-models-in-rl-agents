import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis"))
import crosstalk_table as ct  # noqa: E402


def frame(runs=("r1", "r2"), drop=None):
    rows = []
    for k, run in enumerate(runs):
        for a, b in ct.CROSSTALK:
            for e in ("xx", "xy", "yx", "yy"):
                v = {"xx": 0.5 + k, "yy": 0.25, "xy": -0.1 * (k + 1), "yx": 0.0}[e]
                rows.append(dict(run=run, kind="crosstalk", edited=a, read=b, entry=e, value=v))
        for a, b in ct.COSINE:
            rows += [dict(run=run, kind="cosine", edited=a, read=b, entry=e, value=v) for e, v in (("1", 0.9), ("2", 0.4))]
    t = pd.DataFrame(rows)
    if drop is not None:
        t = t.drop(index=drop)
    return t


def test_ranges_over_runs_with_the_read_axis_first_in_the_entry():
    text = ct.tex(frame())
    row = next(line for line in text.splitlines() if line.startswith(r"main water $\to$ path &"))
    # x->x 0.5 and 1.5; y->y 0.25; x->y is entry yx (0); y->x is entry xy (-0.1, -0.2)
    assert row == r"main water $\to$ path & 0.50--1.50 & 0.25--0.25 & 0.00--0.00 & $-$0.20 to $-$0.10 \\"
    assert r"main water, path & 0.90--0.90 & 0.40--0.40 & & \\" in text


def test_a_run_missing_a_pair_stops_the_table():
    with pytest.raises(SystemExit, match="expected one per run"):
        ct.tex(frame(drop=[0]))
