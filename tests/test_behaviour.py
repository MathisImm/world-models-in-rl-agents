import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_approach_states_follow_remembered_and_unseen_cells():
    import numpy as np

    from rlmt_repro.probing.behaviour import DISTANCE_BINS, approach_states, life_bootstrap, summarise

    tiles = np.full((20, 20), 2)
    tiles[2, 2] = 1    # water seen at spawn (agent starts next to it)
    tiles[2, 17] = 1   # water never seen
    # walk right along row 3 for 6 steps (away from the seen water), then back left for 6 steps
    traj = np.array([(3, 3 + t) for t in range(7)] + [(3, 9 - t) for t in range(1, 7)])
    water = np.array([100 - 10 * t for t in range(len(traj))])
    vitals = np.stack([np.full(len(traj), 100), np.full(len(traj), 100), water], 1)
    rows = approach_states(traj, vitals, tiles, material=1, column=2, horizon=2)
    # at t = 0 the seen water is in view (skipped); from t = 1 on it is remembered and out of view
    assert rows[0, 0] == 1
    for t, level, d_r, d_r_later, d_u, d_u_later, intake, recency in rows:
        t = int(t)
        assert level == water[t] and intake == 0 and recency == t  # the water was last in view at spawn
        assert d_r == abs(3 - 2) + abs(traj[t][1] - 2) and d_r_later == abs(3 - 2) + abs(traj[t + 2][1] - 2)
        assert d_u == abs(3 - 2) + abs(traj[t][1] - 17)
    # moving back left (t >= 6) approaches the remembered water
    back = rows[rows[:, 0] >= 6]
    assert (back[:, 3] < back[:, 2]).all()
    # water <= 40 from t = 6 on, when the agent walks back; >= 80 at t <= 2, when it walks away
    summary = summarise({(0, 1): rows}, low_level=40, high_level=80, rng=np.random.default_rng(0))
    got = {(need, group, dist, target, metric): value for need, group, dist, target, metric, value, *_ in summary}
    assert got[("low", "all", "all", "remembered", "got_closer")] == 1.0
    assert got[("sated", "all", "all", "remembered", "got_closer")] == 0.0
    assert got[("low", "seen_9+_steps_ago", "all", "remembered", "got_closer")] == 1.0  # t = 9, 10
    # the distance bins partition the states of each target
    states = {(need, group, dist, target, metric): n for need, group, dist, target, metric, _, _, _, n, _ in summary}
    for need in ("low", "sated"):
        for target in ("remembered", "never_seen"):
            binned = sum(states.get((need, "all", d, target, "got_closer"), 0) for d, _, _ in DISTANCE_BINS[1:])
            assert binned == states[(need, "all", "all", target, "got_closer")] > 0
    # sated states at t = 1, 2 have the remembered water at distance 3 and 4
    assert got[("sated", "all", "2-3", "remembered", "got_closer")] == 0.0
    mean, lo, hi = life_bootstrap([1.0, 2.0, 3.0], np.random.default_rng(0))
    assert mean == 2.0 and lo <= mean <= hi


def _brute_force_crossed(traj, vitals, tiles, events, horizon, held_food):
    """Reference for crossed_states, recomputed from scratch at every age."""
    import numpy as np

    def depleted(cell, tick):
        state = 0
        for t, r, c, flag in sorted(events.tolist()):
            if (r, c) == tuple(cell) and t <= tick:
                state = flag
        return state == 1

    def in_view(pos, cell):
        return abs(pos[0] - cell[0]) <= 1 and abs(pos[1] - cell[1]) <= 1

    resources = [tuple(c) for c in np.argwhere(np.isin(tiles, (1, 4)))]

    def place(t, target):
        """Visited open ground at the target's distance (+-1), last occupied no later than the target was seen."""
        d, seen_at = target[0], t - target[2]
        chosen = None
        for cell in sorted({tuple(int(v) for v in p) for p in traj[:t + 1]}):
            last_visit = max(s for s in range(t + 1) if tuple(traj[s]) == cell)
            if last_visit > seen_at or in_view(traj[t], cell) or any(in_view(cell, r) for r in resources):
                continue
            d_place = abs(traj[t][0] - cell[0]) + abs(traj[t][1] - cell[1])
            if abs(d_place - d) > 1:
                continue
            key = (abs(d_place - d), seen_at - last_visit, cell)
            if chosen is None or key < chosen[0]:
                later = abs(traj[t + horizon][0] - cell[0]) + abs(traj[t + horizon][1] - cell[1])
                chosen = (key, d_place, later)
        return [chosen[1], chosen[2]] if chosen else [np.nan, np.nan]

    rows = []
    for t in range(len(traj) - horizon):
        row, extra, places = [t, vitals[t, 1], vitals[t, 2]], [], []
        skip = False
        for material in (1, 4):
            cells = [tuple(c) for c in np.argwhere(tiles == material)]
            if any(in_view(traj[t], c) and not (material == 4 and depleted(c, t)) for c in cells):
                skip = True
                break
            best = None
            for c in cells:
                seen = [s for s in range(t + 1) if in_view(traj[s], c)]
                if not seen or (material == 4 and held_food and depleted(c, seen[-1])):
                    continue
                d = abs(traj[t][0] - c[0]) + abs(traj[t][1] - c[1])
                if best is None or d < best[0]:
                    best = (d, abs(traj[t + horizon][0] - c[0]) + abs(traj[t + horizon][1] - c[1]), t - seen[-1])
            if best is None:
                skip = True
                break
            row += list(best)
            places += place(t, best)
            unseen = None
            for c in cells:
                if any(in_view(traj[s], c) for s in range(t + 1)):
                    continue
                d = abs(traj[t][0] - c[0]) + abs(traj[t][1] - c[1])
                if unseen is None or d < unseen[0]:
                    unseen = (d, abs(traj[t + horizon][0] - c[0]) + abs(traj[t + horizon][1] - c[1]))
            extra += list(unseen) if unseen else [np.nan, np.nan]
        if skip:
            continue
        window = vitals[t:t + horizon + 1]
        rows.append(row + [bool((np.diff(window[:, 2]) > 0).any()), bool((np.diff(window[:, 1]) > 0).any())] + extra
                    + places)
    return np.array(rows, dtype=np.float64).reshape(-1, 19)


def test_crossed_states_match_brute_force():
    import numpy as np

    from rlmt_repro.probing.behaviour import crossed_states

    tiles = np.full((20, 20), 2)
    tiles[2, 2] = 1    # water, seen at spawn only
    tiles[2, 17] = 4   # foliage, seen at the turning point
    tiles[4, 10] = 4   # foliage passed twice: eaten while in view, regrown out of view, available when seen again
    tiles[15, 5] = 1   # water never seen
    tiles[15, 15] = 4  # foliage never seen
    # walk right along row 3 to column 16, then back left to column 4
    traj = np.array([(3, 3 + t) for t in range(14)] + [(3, 16 - k) for k in range(1, 13)])
    events = np.array([(7, 4, 10, 1), (16, 4, 10, 0)], dtype=np.int32)
    vitals = np.stack([np.full(len(traj), 100), 50 + np.arange(len(traj)), 100 - 3 * np.arange(len(traj))], 1)
    vitals[22:, 2] += 20  # drinks at age 22
    got = crossed_states(traj, vitals, tiles, events, horizon=2, foliage_rule="held_food_when_seen")
    want = _brute_force_crossed(traj, vitals, tiles, events, horizon=2, held_food=True)
    assert got.shape == want.shape and len(got) > 0
    np.testing.assert_array_equal(got, want)
    ages = got[:, 0].astype(int).tolist()
    assert ages == [14, 15, 16, 17, 21, 22, 23]  # food visible at 18-20; no usable foliage before 14
    assert (got[got[:, 0] <= 17, 6] == 1 + abs(3 - 3) + np.abs(17 - traj[14:18, 1])).all()  # the eaten cell is skipped
    assert (got[got[:, 0] >= 21, 8] == got[got[:, 0] >= 21, 0] - 20).all()  # the regrown cell, last seen at 20
    assert (got[:, 11] == 12 + np.abs(traj[got[:, 0].astype(int), 1] - 5)).all()  # never-seen water at (15, 5)
    # any foliage: the eaten cell counts from age 7 on (not visible while depleted)
    got_any = crossed_states(traj, vitals, tiles, events, horizon=2, foliage_rule="any")
    np.testing.assert_array_equal(got_any, _brute_force_crossed(traj, vitals, tiles, events, horizon=2, held_food=False))
    assert got_any[:, 0].astype(int).tolist() == [7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 21, 22, 23]


def test_crossed_places_match_brute_force_on_a_wandering_walk():
    """The retracing walk above never finds a place (the water was seen at spawn, and cells passed again are too recent),
    so the place control is checked on random walks that come back to old ground."""
    import numpy as np

    from rlmt_repro.probing.behaviour import crossed_states

    rng = np.random.default_rng(4)
    found = 0
    for _ in range(6):
        tiles = np.full((20, 20), 2)
        tiles[rng.integers(1, 19, 6), rng.integers(1, 19, 6)] = 1
        tiles[rng.integers(1, 19, 6), rng.integers(1, 19, 6)] = 4
        steps = np.array([(0, 1), (0, -1), (1, 0), (-1, 0)])[rng.integers(0, 4, 70)]
        traj = np.clip(np.cumsum(np.vstack([[10, 10], steps]), 0), 1, 18)
        vitals = np.stack([np.full(len(traj), 100), rng.integers(0, 101, len(traj)), rng.integers(0, 101, len(traj))], 1)
        events = np.zeros((0, 4), dtype=np.int32)
        got = crossed_states(traj, vitals, tiles, events, horizon=3, foliage_rule="any")
        want = _brute_force_crossed(traj, vitals, tiles, events, horizon=3, held_food=False)
        np.testing.assert_array_equal(got, want)
        found += int(np.isfinite(got[:, 15]).sum() + np.isfinite(got[:, 17]).sum()) if len(got) else 0
    assert found > 0


def test_summarise_crossed_interaction():
    import numpy as np

    from rlmt_repro.probing.behaviour import summarise_crossed

    # columns: age, food, water, d_W, d_W later, recency W, d_F, d_F later, recency F, drank, ate, never-seen W and F
    # distances now and later, places matched to W and F now and later. Thirsty agents approach remembered water and
    # leave remembered food, hungry agents the reverse; both leave the never-seen cells and stay as far from the matched
    # places; which target was seen more recently varies independently of the need
    unseen = [6, 7, 6, 7] + [5, 5, 5, 5]
    thirsty_w = np.array([[t, 90, 20, 5, 3, 10, 5, 7, 12, 1, 0] + unseen for t in range(4)], dtype=np.float64)
    thirsty_f = np.array([[t, 90, 20, 5, 3, 12, 5, 7, 10, 1, 0] + unseen for t in range(4)], dtype=np.float64)
    hungry_f = np.array([[t, 20, 90, 5, 7, 12, 5, 3, 10, 0, 1] + unseen for t in range(4)], dtype=np.float64)
    hungry_w = np.array([[t, 20, 90, 5, 7, 10, 5, 3, 12, 0, 1] + unseen for t in range(4)], dtype=np.float64)
    states = {(0, 1): thirsty_w, (0, 2): hungry_f, (1, 1): thirsty_f, (1, 2): hungry_w}
    out = summarise_crossed(states, low_level=40, high_level=70, rng=np.random.default_rng(0), n_boot=200)
    got = {key[:6]: key[6] for key in out}
    assert got[("water", "all", "4-6", "any", "thirsty", "got_closer")] == 1.0
    assert got[("water", "all", "4-6", "any", "hungry", "got_closer")] == 0.0
    assert got[("food", "all", "all", "any", "thirsty-hungry", "got_closer")] == -1.0
    for recent in ("any", "water", "food"):
        for dist in ("all", "4-6", "matched"):
            assert got[("water-food", "seen_9+_steps_ago", dist, recent, "thirsty-hungry", "got_closer")] == 2.0
            assert got[("water-food", "all", dist, recent, "thirsty-hungry", "distance_change")] == -8.0
    assert got[("water", "all", "all", "water", "thirsty", "got_closer")] == 1.0  # thirsty_w only
    assert np.isnan(got[("water-food", "all", "2-3", "any", "thirsty-hungry", "got_closer")])
    assert np.isnan(got[("water-food", "seen_1-8_steps_ago", "matched", "any", "thirsty-hungry", "got_closer")])
    assert got[("any", "all", "all", "any", "thirsty", "drank_within_horizon")] == 1.0
    for dist in ("all", "4-6", "matched"):
        assert got[("unseen_water-food", "seen_9+_steps_ago", dist, "food", "thirsty-hungry", "got_closer")] == 0.0
        assert got[("remembered-unseen", "seen_9+_steps_ago", dist, "food", "thirsty-hungry", "got_closer")] == 2.0
    assert np.isnan(got[("remembered-unseen", "all", "2-3", "any", "thirsty-hungry", "got_closer")])
    for dist in ("4-6", "matched"):
        assert got[("water-place", "all", dist, "any", "thirsty-hungry", "got_closer")] == 1.0
        assert got[("food-place", "all", dist, "any", "thirsty-hungry", "got_closer")] == -1.0
        assert got[("place_water-food", "all", dist, "any", "thirsty-hungry", "got_closer")] == 0.0
        assert got[("remembered-place", "seen_9+_steps_ago", dist, "any", "thirsty-hungry", "got_closer")] == 2.0
    n = {key[:6]: key[9] for key in out}
    assert n[("water", "all", "all", "water", "thirsty", "got_closer")] == 4


def test_route_events_score_direct_and_retraced_returns():
    import numpy as np

    from rlmt_repro.probing.behaviour import route_events

    tiles = np.full((20, 20), 2)
    tiles[3, 2] = 1     # water on the agent's row, seen at the start
    tiles[15, 15] = 1   # water never seen
    # out along row 3 to column 10, then back along row 5 (a novel route) to the water
    out = [(3, 2 + t) for t in range(9)]                       # ages 0-8, water in view at age 0 (col 2, 3)
    back = [(4, 10), (5, 10)] + [(5, 10 - t) for t in range(1, 8)] + [(4, 3), (3, 3)]
    traj = np.array(out + back)
    vitals = np.stack([np.full(len(traj), 100), np.full(len(traj), 100), np.full(len(traj), 20)], 1)
    rows = route_events(traj, vitals, tiles, np.zeros((0, 4), dtype=np.int32), material=1, column=2, horizon=8,
                        foliage_rule="any", min_distance=4, max_steps=32)
    remembered = rows[rows[:, 2] == 1]
    assert len(remembered) == 1
    age, level, _, d0, steps, efficiency, novelty, overlap, recency = remembered[0]
    start = int(age)
    in_view = lambda p: abs(p[0] - 3) <= 1 and abs(p[1] - 2) <= 1
    arrival = next(t for t in range(start + 1, len(traj)) if in_view(traj[t]))  # the event ends at the first sighting
    assert d0 == abs(traj[start][0] - 3) + abs(traj[start][1] - 2)
    assert steps == arrival - start and efficiency == d0 / steps
    last_seen = max(t for t in range(start + 1) if in_view(traj[t]))
    assert recency == start - last_seen
    walked = [tuple(p) for p in traj[start + 1:arrival + 1]]
    outbound = {tuple(p) for p in traj[last_seen:start + 1]}
    assert overlap == pytest.approx(np.mean([c in outbound for c in walked]))
    assert novelty == pytest.approx(np.mean([c not in {tuple(q) for q in traj[:start]} for c in walked]))
    assert overlap == 0.0 and novelty == 1.0  # the way back is a new route (row 5), none of it on the outbound path

    # the same walk retraced along row 3 instead: every step is on the outbound path and none of it is new ground
    retrace = np.array([(3, 2 + t) for t in range(9)] + [(3, 10 - t) for t in range(1, 8)])
    vitals_r = np.stack([np.full(len(retrace), 100), np.full(len(retrace), 100), np.full(len(retrace), 20)], 1)
    rows_r = route_events(retrace, vitals_r, tiles, np.zeros((0, 4), dtype=np.int32), material=1, column=2, horizon=8,
                          foliage_rule="any", min_distance=4, max_steps=32)
    remembered_r = rows_r[rows_r[:, 2] == 1]
    assert len(remembered_r) == 1
    # the event starts before the turn, so part of the way back is still outbound; relative to the novel route the
    # retraced one covers more of the path it came by and less new ground
    assert remembered_r[0, 7] > overlap and remembered_r[0, 6] < novelty


def test_summarise_routes_groups_by_need_and_target():
    import numpy as np

    from rlmt_repro.probing.behaviour import summarise_routes

    # columns: age, level, remembered, d0, steps, efficiency, novelty, outbound overlap, recency
    direct = np.array([[5, 20, 1, 8, 8, 1.0, 0.9, 0.1, 12]], dtype=np.float64)
    detour = np.array([[5, 20, 1, 8, 16, 0.5, 0.2, 0.8, 12]], dtype=np.float64)
    search = np.array([[5, 20, 0, 8, 24, 8 / 24, 0.95, np.nan, -1]], dtype=np.float64)
    out = summarise_routes({(0, 1): np.vstack([direct, search]), (0, 2): np.vstack([detour, search])},
                           low_level=40, high_level=80, rng=np.random.default_rng(0))
    got = {(need, target, group, metric): value for need, target, group, metric, value, *_ in out}
    assert got[("low", "remembered", "all", "efficiency")] == pytest.approx(0.75)          # mean of 1.0 and 0.5
    assert got[("low", "remembered", "seen_9+_steps_ago", "outbound_overlap")] == pytest.approx(0.45)
    assert got[("low", "never_seen", "all", "efficiency")] == pytest.approx(8 / 24)
    assert np.isnan(got[("sated", "remembered", "all", "efficiency")])                     # no sated events


def test_eaten_foliage_states_pick_the_recent_and_the_old_meal_and_follow_the_agent():
    import numpy as np
    import pytest

    from rlmt_repro.probing.behaviour import eaten_foliage_states, summarise_eaten

    tiles = np.full((20, 30), 2)
    tiles[5, 2] = tiles[5, 12] = 4
    # eat at (5, 2) (rise at age 1), walk east, eat at (5, 12) (rise at age 11), walk east to col 17, then back west
    traj = np.array([(5, 2)] + [(5, 2 + k) for k in range(1, 11)] + [(5, 12)] + [(5, 12 + k) for k in range(1, 6)]
                    + [(5, 17 - k) for k in range(1, 5)])
    food = np.full(len(traj), 30)
    food[1:] += 10
    food[12:] += 10
    vitals = np.stack([np.full(len(traj), 100), food, np.full(len(traj), 100)], 1)
    events = np.array([(0, 5, 2, 1), (11, 5, 12, 1)], dtype=np.int32)
    rows = eaten_foliage_states(traj, vitals, tiles, events, horizon=2, recent_max=6, old_min=12)
    assert len(rows) > 0
    for age, fd, d_r, d_r2, since_r, seen_r, d_o, d_o2, since_o, seen_o, o_food in rows:
        t = int(age)
        assert since_r == t - 12 and since_o == t - 1 and o_food == 0     # O still depleted (no regrowth event)
        assert d_r == abs(traj[t][1] - 12) and d_o == abs(traj[t][1] - 2) and d_o2 == abs(traj[t + 2][1] - 2)
        assert 13 <= t <= 18                                              # O old enough from 13, R recent until 18
    with pytest.raises(ValueError, match="off foliage"):
        bad = tiles.copy()
        bad[5, 12] = 2
        eaten_foliage_states(traj, vitals, bad, events, horizon=2, recent_max=6, old_min=12)
    with pytest.raises(ValueError, match="recent_max < old_min"):
        eaten_foliage_states(traj, vitals, tiles, events, horizon=2, recent_max=12, old_min=6)

    # summary: hungry lives approach O and leave R in the 4-6 bin, fed lives do the reverse
    hungry = np.array([[20, 20, 5, 7, 3, 18, 5, 3, 40, 10, 1]] * 4, dtype=float)
    fed = np.array([[20, 90, 5, 3, 3, 18, 5, 7, 40, 10, 1]] * 4, dtype=float)
    out = summarise_eaten({(0, 1): hungry, (0, 2): fed}, 40, 70, np.random.default_rng(0))
    got = {(need, dist, split, metric): value for need, dist, split, metric, value, *_ in out}
    assert got[("hungry", "matched", "all", "old_minus_recent")] == 1.0
    assert got[("fed", "4-6", "all", "old_minus_recent")] == -1.0
    assert got[("hungry-fed", "matched", "all", "old_minus_recent")] == 2.0
    assert got[("hungry", "matched", "recent_seen_more_recently", "closer_old")] == 1.0


def test_excursions_describe_trips_and_score_choices_prospectively():
    import numpy as np
    import pytest

    from rlmt_repro.probing.behaviour import excursions, summarise_excursions

    tiles = np.full((20, 40), 2)
    tiles[4, 5] = 1     # home water: drunk from (5, 5)
    tiles[4, 11] = 1    # another water beside the outbound leg, never drunk from
    # drink at home (rise at age 1 from (5, 5)), walk east along row 5 to col 17 (apex), come back along row 6 (new)
    out = [(5, 5), (5, 5)] + [(5, 5 + k) for k in range(1, 13)]                   # ages 0-13, apex (5, 17) at 13
    back = [(6, 17)] + [(6, 17 - k) for k in range(1, 12)] + [(5, 6), (5, 5)]      # ages 14-27, beside home at 27
    traj = np.array(out + back)
    water = np.full(len(traj), 30)
    water[1:] = 90
    vitals = np.stack([np.full(len(traj), 100), np.full(len(traj), 100), water], 1)
    diagonal, _ = excursions(traj[:-1], vitals[:-1], tiles, min_distance=4, margin=2, choice_every=1)
    assert [t["outcome"] for t in diagonal] == ["ended"]       # (5, 6) has the home in view, diagonally: not a return
    trips, choices = excursions(traj, vitals, tiles, min_distance=4, margin=2, choice_every=1)
    assert len(trips) == 1 and trips[0]["end"] == 27
    tr = trips[0]
    assert tr["outcome"] == "returned" and (tr["home_row"], tr["home_col"]) == (4, 5)
    # the turn: (6, 17) at age 14, one tile farther than (5, 17) in walking distance (Manhattan 14 against 13; both 12
    # in Chebyshev, where the first of them was the turn before 22 Nov); home last in view at (5, 6), age 2
    assert tr["apex"] == 14 and tr["apex_distance"] == 12 and tr["start"] == 2
    assert tr["return_steps"] == tr["end"] - 14 and tr["retrace_share"] < 0.2 and tr["novel_share"] > 0.8
    # choice states: (4, 11) out of view and at least 2 closer than home; the agent then goes home first
    assert choices and all(ch["first"] == "home" and ch["n_seen_this_trip"] for ch in choices)
    for ch in choices:
        pos = traj[ch["age"]]
        assert ch["home_distance"] == abs(pos[0] - 4) + abs(pos[1] - 5)
        assert ch["nearer_distance"] == abs(pos[0] - 4) + abs(pos[1] - 11) <= ch["home_distance"] - 2
        assert max(abs(pos[0] - 4), abs(pos[1] - 11)) > 1

    # thirsty on the way back and drinking at the nearer water instead
    drink = traj.copy()
    drink[20] = (5, 11)                                                             # beside (4, 11)
    water2 = water.copy()
    water2[10:] = 20
    water2[21:] = 90
    trips2, choices2 = excursions(drink, np.stack([vitals[:, 0], vitals[:, 1], water2], 1), tiles, 4, 2, 1)
    assert trips2[0]["outcome"] == "drank_elsewhere" and trips2[0]["end"] == 21
    assert choices2 and all(ch["first"] == "drank_at_nearer" for ch in choices2)

    rows = summarise_excursions({(0, 1): trips, (0, 2): trips2}, {(0, 1): choices, (0, 2): choices2}, 40,
                                np.random.default_rng(0))
    got = {(u, b, s_, th, m): v for u, b, s_, th, m, v, *_ in rows}
    assert got[("trips", "8-15", "all", "all", "share_returned")] == 0.5
    assert got[("choices", "all", "n_seen_this_trip", "thirsty", "share_drank_at_nearer")] == 1.0
    assert got[("choices", "all", "n_seen_this_trip", "not_thirsty", "share_home")] == 0.5  # life 2 still drinks there
    with pytest.raises(ValueError, match="min_distance"):
        excursions(traj, vitals, tiles, 1, 2, 1)


def test_a_trip_takes_the_main_water_of_its_start():
    """A drink that changes the main water before the agent is 4 tiles out restarts the search with the new main water
    (23 Nov 2026): the trip's main water is the main water at every age of it."""
    import numpy as np

    from rlmt_repro.probing.behaviour import WATER, _home_track, excursions

    tiles = np.full((20, 20), 2)
    tiles[4, 5] = WATER   # A: drunk from (5, 5) at age 1
    tiles[4, 8] = WATER   # B: drunk from (5, 8) at age 5; one bout each, B the later, so B is the main water from 5
    traj = np.array([(5, 5), (5, 5), (5, 6), (5, 7), (5, 8), (5, 8), (5, 7), (5, 6)]
                    + [(5 + k, 6) for k in range(1, 8)])            # back past A (in view at age 7), then south
    water = np.array([30] + [60] * 4 + [90] * (len(traj) - 5))
    vitals = np.stack([np.full(len(traj), 100), np.full(len(traj), 100), water], 1)
    trips, _ = excursions(traj, vitals, tiles, 4, 1, 10 ** 9)
    assert len(trips) == 1
    tr = trips[0]
    # before, home A from age 0 and start 7 (A last in view), though B was the main water from age 5
    assert (tr["home_row"], tr["home_col"]) == (4, 8) and tr["start"] == 6 and tr["outcome"] == "ended"
    homes = _home_track(traj, vitals, {(4, 5), (4, 8)}, np.flatnonzero(np.diff(water) > 0) + 1)
    assert all(tuple(int(v) for v in homes[u][0]) == (4, 8) for u in range(tr["start"], tr["end"] + 1))

    # the agent never gets 4 tiles from A, only from B: the search goes on to B's trip (before, it stopped at A), and
    # the life so far agrees with hindsight from t_away on
    from rlmt_repro.collection.intervene import open_trip_start

    near = np.array([(5, 5), (5, 5), (5, 6), (5, 7), (5, 8), (5, 8), (5, 7), (5, 6), (5, 5), (5, 4), (5, 3), (6, 3)])
    water = np.array([30] + [60] * 4 + [90] * (len(near) - 5))
    vitals = np.stack([np.full(len(near), 100), np.full(len(near), 100), water], 1)
    trips, _ = excursions(near, vitals, tiles, 4, 1, 10 ** 9)
    assert [(t["start"], t["home_row"], t["home_col"], t["outcome"]) for t in trips] == [(6, 4, 8, "ended")]
    for u in range(9, len(near)):           # (5, 4) at age 9 is the first 4 tiles from B
        assert open_trip_start([tuple(p) for p in near[:u + 1]], [tuple(v) for v in vitals[:u + 1]], tiles) == \
            (6, (4, 8))
