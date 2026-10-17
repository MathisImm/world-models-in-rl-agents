"""sample_tables pools a stopped shard with its continuation and refuses parts that disagree."""
import importlib.util
import pathlib

import pytest


def _load():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "sample_tables.py"
    spec = importlib.util.spec_from_file_location("sample_tables", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _row(name, requested, completed, treated, noop, skipped="not recorded"):
    return {"section": "main", "place": "act2", "item": "m2_x", "shard": f"interventions/r/{name}.csv",
            "requested_episodes": requested, "completed_episodes": completed, "skipped_at_cap": skipped,
            "events_treated": treated, "events_noop": noop}


def test_a_continuation_completes_its_shard_and_events_add_up():
    st = _load()
    runs = st.run_table([_row("run_s1_fade_shard1", 2500, 2500, 100, 110, 3),
                         _row("run_s1_fade_shard2", 2500, 1400, 60, 58),
                         _row("run_s1_fade_shard2_from1400", 2500, 2500, 50, 49, 2)])
    r = runs.iloc[0]
    assert len(runs) == 1 and r.run == "run_s1_fade"
    assert (r.shards, r.continued, r.short) == (2, 1, 0)
    assert (r.episodes_run, r.episodes_requested) == (5000, 5000)
    assert (r.events_min, r.events_max) == (210, 217)
    assert r.skipped == "not recorded"   # the stopped part never wrote its skip count


def test_a_stopped_shard_without_continuation_is_short_and_parts_must_agree():
    st = _load()
    runs = st.run_table([_row("run_s1_fade_shard1", 2500, 1800, 10, 10)])
    assert runs.iloc[0].short == 1 and runs.iloc[0].episodes_run == 1800
    with pytest.raises(SystemExit):
        st.run_table([_row("run_s1_fade_shard1", 2500, 1800, 1, 1), _row("run_s1_fade_shard1_from1800", 3000, 3000, 1, 1)])
