"""figdata_prereturn_fade reads the trips of the intact events and stops when the run is not collected."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "figures"))
import figdata_prereturn_fade as fd  # noqa: E402


def _event(own, path, drink_step):
    """One intact thirsty event: the main water at `own`, the agent at path(j) after follow step j, one drink at
    `drink_step`."""
    row = {"arm": "fade_000", "need": "thirsty", "own_dr": own[0], "own_dc": own[1], "home_dr": own[0],
           "home_dc": own[1], "since_drink": 20}
    for j in range(1, fd.FOLLOW + 1):
        row[f"dr_{j}"], row[f"dc_{j}"] = path(j)
        row[f"water_gain_{j}"] = 5.0 if j == drink_step else 0.0
    return row


def test_trips_count_where_the_first_drink_came_and_who_reached_the_main_water():
    home = _event((3, 0), lambda j: (min(j, 2), 0), 3)       # walks next to the main water, drinks there
    elsewhere = _event((0, 10), lambda j: (0, 0), 1)          # stays far away and drinks where it stands
    rows = fd.trip_rows(pd.DataFrame([home, elsewhere]), seed=1)
    assert len(rows) == 1
    r = rows[0]
    assert r["events"] == 2 and r["distance_event"] == pytest.approx(6.5)
    assert r["first_drink_at_home_32"] == pytest.approx(0.5) and r["first_drink_elsewhere_32"] == pytest.approx(0.5)
    assert r["reached_32"] == pytest.approx(0.5) and r["reached_after_drinking_elsewhere_32"] == 0.0
    assert r["first_drink_step_median"] == pytest.approx(2.0)


def test_a_run_that_is_not_collected_stops(tmp_path):
    with pytest.raises(SystemExit, match="collect it first"):
        fd.main(["--results", str(tmp_path), "--out-dir", str(tmp_path / "out")])
