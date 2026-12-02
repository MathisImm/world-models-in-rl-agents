"""A variable the policy needs shows a dose-response as it is removed; damage from writing does not imitate one."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "fade_stats.py"
_spec = importlib.util.spec_from_file_location("fade_stats", _path)
nec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nec)

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _fade(rng, n, needed, resource="water"):
    """Events whose drinking falls with alpha when the variable is needed, and does not when it is not. The blind arm
    writes the full dose without removing anything."""
    arms = [f"fade_{int(100 * a):03d}" for a in ALPHAS] + ["blind"]
    arm = np.array(arms)[np.arange(n) % len(arms)]
    alpha = np.array([nec.alpha_of(a) for a in arm])
    removed = np.where(np.isnan(alpha), 0.0, alpha)          # the blind arm removes nothing
    angle = rng.uniform(0, 2 * np.pi, n)
    own = np.rint(6 * np.stack([np.cos(angle), np.sin(angle)], 1))
    reach = 1 - removed * needed                              # how close it still gets
    step = own * reach[:, None]
    # What the read-out showed before and after the write. The blind arm writes the full dose along axes the
    # read-out cannot see, so its decoded value is unchanged while its whitened length is the largest of all.
    before = own.copy()
    after = own * (1 - removed)[:, None]
    written = np.where(np.isnan(alpha), 1.0, np.nan_to_num(alpha))
    return pd.DataFrame({
        "experiment": "fade", "run": "pilot_x_s1", "episode": np.arange(n) // 6, "arm": arm,
        "need": "thirsty", "resource": resource, "own_dr": own[:, 0], "own_dc": own[:, 1],
        "dr_4": np.rint(step[:, 0]), "dc_4": np.rint(step[:, 1]),
        "decoded_before_dr": before[:, 0], "decoded_before_dc": before[:, 1],
        "decoded_after_dr": after[:, 0], "decoded_after_dc": after[:, 1],
        "edit_whitened": written,
        "drank": (rng.random(n) < 0.8 - 0.5 * removed * needed).astype(int),
        "ate": (rng.random(n) < 0.5).astype(int)})


def _row(rows, metric, arm):
    got = rows[(rows.metric == metric) & (rows.arm == arm)]
    return got.iloc[0]


def test_a_needed_variable_shows_a_dose_response_and_the_blind_arm_does_not_move():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(nec.summarise(_fade(rng, 6000, needed=1.0), [4], np.random.default_rng(1), "f.csv"))
    drank = _row(rows, "drank", "slope on alpha")
    assert drank.ci_high < -0.3                                   # drinking falls as the value is removed
    assert _row(rows, "arrived", "slope on alpha").ci_high < 0     # and so does arrival at the remembered cell
    full = _row(rows, "drank", "fade_100").value
    blind = _row(rows, "drank", "blind").value
    none = _row(rows, "drank", "fade_000").value
    assert full < none - 0.2                                      # removing it costs
    assert abs(blind - none) < 0.06                               # writing the same dose blind does not


def test_an_unneeded_variable_gives_a_flat_curve():
    rng = np.random.default_rng(2)
    rows = pd.DataFrame(nec.summarise(_fade(rng, 6000, needed=0.0), [4], np.random.default_rng(3), "f.csv"))
    drank = _row(rows, "drank", "slope on alpha")
    assert drank.ci_low < 0 < drank.ci_high


def test_the_arrival_reach_follows_the_resource():
    rng = np.random.default_rng(4)
    frame = _fade(rng, 60, needed=0.0, resource="foliage")
    own = frame[["own_dr", "own_dc"]].to_numpy(float)
    frame["dr_4"], frame["dc_4"] = own[:, 0] - 1, own[:, 1]
    assert nec.outcomes(frame, 4, "water")["arrived"].mean() == 1.0     # a drink works from next door
    assert nec.outcomes(frame, 4, "foliage")["arrived"].mean() == 0.0   # a meal does not
    with pytest.raises(SystemExit, match="fade rows only"):
        nec.summarise(frame.assign(experiment="edit"), [4], np.random.default_rng(5), "x.csv")


def test_the_scramble_arm_is_contrasted_not_put_on_the_ladder_and_an_unknown_arm_raises():
    alpha_of, contrast = nec.alpha_of, nec.contrast
    assert alpha_of("fade_075") == 0.75
    assert np.isnan(alpha_of("scramble")) and np.isnan(alpha_of("blind"))
    with pytest.raises(ValueError, match="unknown fade arm"):
        alpha_of("rotate90")
    rng = np.random.default_rng(0)
    arms = np.array(["fade_000", "scramble"] * 200)
    values = np.where(arms == "scramble", 0.2, 0.5)
    point, lo, hi, n = contrast(values, arms, np.repeat(np.arange(100), 4), "scramble", "fade_000", rng, draws=200)
    assert point == pytest.approx(-0.3) and lo <= point <= hi and n == 200


def test_shards_of_one_run_pool_with_their_episodes_kept_apart_and_mixed_holds_refuse(tmp_path):
    a = pd.DataFrame({"run": "r", "episode": [0, 1], "experiment": "fade", "edit_target": "water_offset",
                      "fade_hold": "relative", "need": "thirsty", "replay_prefix_ok": np.nan})   # not replayed
    b = a.copy()
    a.to_csv(tmp_path / "a.csv", index=False); b.to_csv(tmp_path / "b.csv", index=False)
    [(name, d)] = nec.pooled_runs([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")])
    assert name == "r" and d.episode.nunique() == 4
    b.assign(fade_hold="pinned").to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(SystemExit, match="differ in fade_hold"):
        nec.pooled_runs([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")])


def test_arrival_is_manhattan_reach():
    """Water is drunk from a 4-neighbour, so ending diagonal to it is not an arrival; foliage needs the cell itself."""
    d = pd.DataFrame({"own_dr": [3.0, 3.0, 3.0], "own_dc": [3.0, 3.0, 3.0], "dr_4": [2.0, 3.0, 3.0],
                      "dc_4": [2.0, 2.0, 3.0], "drank": [0, 0, 0], "ate": [0, 0, 0]})
    assert list(nec.outcomes(d, 4, "water")["arrived"]) == [0.0, 1.0, 1.0]
    assert list(nec.outcomes(d, 4, "foliage")["arrived"]) == [0.0, 0.0, 1.0]


def test_missing_resource_column_raises():
    d = _fade(np.random.default_rng(0), 120, 1.0).drop(columns="resource")
    with pytest.raises(SystemExit, match="no resource column"):
        nec.summarise(d, [4], np.random.default_rng(0), "x.csv")


def test_shards_of_different_checkpoints_do_not_pool(tmp_path):
    a = _fade(np.random.default_rng(0), 60, 1.0).assign(ckp=1000)
    b = _fade(np.random.default_rng(1), 60, 1.0).assign(ckp=2000)
    paths = []
    for name, d in (("a.csv", a), ("b.csv", b)):
        d.to_csv(tmp_path / name, index=False)
        paths.append(str(tmp_path / name))
    with pytest.raises(SystemExit, match="ckp"):
        nec.pooled_runs(paths)


def test_ended_holds_are_reported_per_arm_and_can_be_dropped():
    d = _fade(np.random.default_rng(0), 120, 1.0)
    d["hold_ended_at"] = np.where(d.arm == "fade_100", 5.0, np.nan)
    kept, share = nec.ended_holds(d, "keep", "x.csv")
    dropped, _ = nec.ended_holds(d, "drop", "x.csv")
    assert share["fade_100"] == 1.0 and share["fade_000"] == 0.0
    assert len(kept) == len(d) and not (dropped.arm == "fade_100").any()
    with pytest.raises(SystemExit, match="predates the dose rule"):
        nec.ended_holds(d.drop(columns="hold_ended_at"), "keep", "x.csv")


def test_path_alignment_is_the_absolute_cosine_of_resource_and_path_offsets_and_needs_the_columns():
    d = pd.DataFrame({"own_dr": [2, 0, 3, 0], "own_dc": [0, 2, 3, 0], "past8_dr": [-4, 5, 1, 1], "past8_dc": [0, 0, 0, 1]})
    got = nec.path_alignment(d)
    assert np.allclose(got[:3], [1.0, 0.0, np.sqrt(0.5)]) and np.isnan(got[3])
    with pytest.raises(SystemExit):
        nec.path_alignment(d.drop(columns="past8_dc"))


def test_share_accounted_is_the_alpha_one_effect_over_the_gap_to_the_floor():
    import numpy as np

    rng = np.random.default_rng(0)
    n = 300
    arms = np.repeat(["fade_000", "fade_100", "scramble"], n)
    episodes = np.tile(np.arange(n) % 60, 3)
    values = np.r_[np.full(n, 1.0), np.full(n, 0.4), np.full(n, 0.0)] + rng.normal(0, 0.05, 3 * n)
    point, lo, hi, events = nec.share_accounted(values, arms, episodes, rng)
    assert abs(point - 0.6) < 0.03 and lo < 0.6 < hi and events == n
    flat = np.r_[np.full(n, 1.0), np.full(n, 0.4), np.full(n, 1.0)] + rng.normal(0, 0.05, 3 * n)
    assert nec.share_accounted(flat, arms, episodes, rng) is None    # no gap to the floor: undefined


def test_shadow_drift_reports_requires_a_choice_and_refuses_a_broken_shadow():
    import numpy as np
    import pandas as pd
    import pytest

    n = 1000
    arms = np.where(np.arange(n) % 2, "fade_000", "fade_100")
    gap = np.where(arms == "fade_000", 1e-6, np.nan)
    d = pd.DataFrame({"arm": arms, "shadow_gap_max": gap})
    assert len(nec.shadow_drift(d, None, "clean")) == n                  # nothing flagged: no choice needed
    rare = d.copy()
    rare.loc[1, "shadow_gap_max"] = 2e-3                                   # one unedited event drifts
    with pytest.raises(SystemExit, match="--shadow-drift"):
        nec.shadow_drift(rare, None, "rare")
    assert len(nec.shadow_drift(rare, "keep", "rare")) == n and len(nec.shadow_drift(rare, "drop", "rare")) == n - 1
    broken = d.copy()
    broken.loc[broken.arm == "fade_000", "shadow_gap_max"] = 0.5          # every unedited event drifts
    with pytest.raises(SystemExit, match="wrong arithmetic|does not run"):
        nec.shadow_drift(broken, "keep", "broken")
    old = d.drop(columns="shadow_gap_max")
    assert len(nec.shadow_drift(old, None, "old")) == n                    # files from before the change pass as they are


def test_trip_phase_is_relative_to_the_main_water():
    import importlib.util
    import pathlib

    import numpy as np
    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "path_fade", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "path_fade.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    d = pd.DataFrame({"home_dr": [0.0, 0.0, np.nan], "home_dc": [10.0, 2.0, np.nan],
                      "past8_dr": [0.0, 0.0, 0.0], "past8_dc": [6.0, -6.0, 3.0]})
    # 1: home 10 east, 8 steps ago it stood 6 east: then 4 from home, now 10 - walking away (outbound)
    # 2: home 2 east, 8 steps ago 6 west: then 8 from home, now 2 - walking toward it (inbound)
    assert list(pf.trip_phase(d)) == ["outbound", "inbound", "no main water"]


def test_reached_is_first_passage_within_k_steps():
    # main water 3 tiles north; A walks there by step 2 and on, B never comes within reach, C dies after arriving
    # (step 2), D dies at step 1 before arriving
    d = pd.DataFrame({"own_dr": [-3.0] * 4, "own_dc": [0.0] * 4})
    path = {"A": [-1, -2, -2, 0], "B": [1, 2, 3, 4], "C": [-1, -2, np.nan, np.nan], "D": [np.nan] * 4}
    for j in range(1, 5):
        d[f"dr_{j}"] = [path[a][j - 1] for a in "ABCD"]
        d[f"dc_{j}"] = [0.0 if np.isfinite(path[a][j - 1]) else np.nan for a in "ABCD"]
    assert nec.reached(d, 1, "water").tolist() == [0, 0, 0, 0]
    assert nec.reached(d, 4, "water").tolist() == [1, 0, 1, 0]   # A has walked off by step 4 and still counts
    with pytest.raises(SystemExit):
        nec.reached(d, 5, "water")
