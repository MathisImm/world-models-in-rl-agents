import importlib.util
import pathlib

import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "check_trip_turn_events.py"
_spec = importlib.util.spec_from_file_location("check_trip_turn_events", _path)
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


def table(**change):
    row = {"tick": 20, "arm": "treated", "replay_prefix_ok": 1, "home_dr": -5.0, "home_dc": 1.0, "trip_start": 10,
           "trip_apex": 32, "trip_end": 50, "trip_apex_distance": 9, "trip_home_row": 3, "trip_home_col": 4,
           "event_row": 8, "event_col": 3}
    row.update(change)
    return pd.DataFrame([row, {**row, "arm": "noop"}])


def test_events_on_their_trip_pass_and_report_counts():
    out = ct.check(table(), 12, "t")
    assert out["events"] == 2 and out["events_noop"] == 1 and out["event_distance_median"] == 6


def test_an_event_off_its_trip_or_on_another_main_water_stops():
    with pytest.raises(SystemExit):
        ct.check(table(tick=21), 12, "t")                      # not 12 before the turn
    with pytest.raises(SystemExit):
        ct.check(table(trip_start=20), 12, "t")                # at the trip's start
    with pytest.raises(SystemExit):
        ct.check(table(home_dr=-4.0), 12, "t")                 # replayed, another main water
    ct.check(table(home_dr=-4.0, replay_prefix_ok=0), 12, "t")   # a replay that parted earlier may differ
