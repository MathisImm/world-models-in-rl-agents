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
    assert r.skipped == ">=5"   # the stopped part never wrote its skip count: the recorded parts are a lower bound


def test_a_stopped_shard_without_continuation_is_short_and_parts_must_agree():
    st = _load()
    runs = st.run_table([_row("run_s1_fade_shard1", 2500, 1800, 10, 10)])
    assert runs.iloc[0].short == 1 and runs.iloc[0].episodes_run == 1800
    with pytest.raises(SystemExit):
        st.run_table([_row("run_s1_fade_shard1", 2500, 1800, 1, 1), _row("run_s1_fade_shard1_from1800", 3000, 3000, 1, 1)])


def _fade(name, used, events=100, completed=2500, skipped=4):
    row = {"section": "main", "place": "act2", "item": "m2_x", "shard": f"interventions/r/{name}.csv",
           "requested_episodes": 2500, "completed_episodes": completed, "skipped_at_cap": skipped, "used": used}
    for a in ("fade_000", "fade_025", "fade_050", "fade_075", "fade_100", "blind", "scramble"):
        row[f"events_{a}"] = events
    return row


def test_the_table_lists_used_runs_with_exact_events_per_arm():
    st = _load()
    runs = st.run_table([_fade("mt2_s64_a_s1_fade_shard1", True, 1234), _fade("mt2_s64_b_s1_fade_shard1", False, 99)])
    t = st.tex(runs)
    assert r"a\_s1\_fade & 2,500 & 1,234 & 1,234" in t and "b\\_s1" not in t   # each arm, then the skipped events
    assert "& 1,234 & 4 \\\\" in t and "Events per arm" in t
    assert r"\textbf{Fades of a memory}" in t


def test_the_table_refuses_a_short_used_shard_and_an_arm_without_events():
    st = _load()
    with pytest.raises(SystemExit):
        st.tex(st.run_table([_fade("mt2_s64_a_s1_fade_shard1", True, completed=1800)]))
    row = _fade("mt2_s64_a_s1_fade_shard1", True)
    row["events_scramble"] = 0
    with pytest.raises(SystemExit):
        st.tex(st.run_table([row]))


def test_a_run_a_main_text_result_reads_is_marked_and_skips_without_any_record_are_not_recorded():
    st = _load()
    row = _fade("mt2_s64_a_s1_fade_shard1", True, skipped="not recorded")
    row["main"] = True
    t = st.tex(st.run_table([row]))
    assert r"a\_s1\_fade$^\dagger$" in t and "n.r." in t


def test_same_named_runs_in_two_folders_of_one_item_stay_apart():
    st = _load()
    old = _fade("mt2_s64_a_s1_fade_shard1", False, 99)
    new = _fade("mt2_s64_a_s1_fade_shard1", True, 1234)
    new["shard"] = "interventions/rerun/mt2_s64_a_s1_fade_shard1.csv"
    runs = st.run_table([old, new])
    assert len(runs) == 2 and sorted(runs.folder) == ["r", "rerun"]
    t = st.tex(runs)
    assert r"a\_s1\_fade & 2,500 & 1,234" in t and "& 99 &" not in t   # only the used folder's run is listed
    old["used"] = True
    with pytest.raises(SystemExit, match="two folders"):
        st.tex(st.run_table([old, new]))
