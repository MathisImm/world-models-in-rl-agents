"""path_integration_source: steps are read from a life correctly, the observation layout is read and checked, and the
analysis recovers which move a synthetic state integrates, how much of it, and whether the error is carried."""
import importlib.util
import pathlib

import numpy as np
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "path_integration_source.py"
_spec = importlib.util.spec_from_file_location("pis", _path)
pis = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pis)
MOVES = pis.MOVES
HORIZONS = (1, 2, 4, 8)


def _life(n=14):
    """A walk east on uniform grass (index 2 = east), then a step where the policy favours north but east is taken."""
    traj = np.array([(5, 2 + t) for t in range(n + 1)])
    actions = np.zeros((n, 3), dtype=int)
    actions[:, pis.MOVE_HEAD] = 2
    probs = np.zeros((n + 1, 5)); probs[:, 2] = 1.0
    probs[10] = [0.6, 0, 0.4, 0, 0]                      # favoured north, sampled east
    frame_tiles = np.full((n + 1, 9), 2.0)
    return traj, actions, probs, np.full((12, 30), 2), frame_tiles, np.zeros(n + 1, bool)


def _row(steps, t):
    i = int(np.flatnonzero(steps["t"] == t)[0])
    return {k: v[i] for k, v in steps.items()}


def test_steps_flag_the_mismatch_and_the_unchanged_view():
    traj, actions, probs, tiles, ft, others = _life()
    steps = pis.life_steps(traj, actions, probs, tiles, ft, others, HORIZONS)
    assert list(steps["t"]) == list(range(pis.LAG, 14))
    r10 = _row(steps, 10)
    assert r10["mismatch"] and not r10["blocked"] and not r10["view_changed"] and not r10["obs_view_changed"]
    assert np.array_equal(r10["real"], MOVES[2]) and np.array_equal(r10["favoured"], MOVES[0])
    assert np.array_equal(r10["back"], MOVES[2])
    assert np.allclose(r10["expected"], 0.6 * MOVES[0] + 0.4 * MOVES[2]) and r10["p_fav"] == pytest.approx(0.6)
    assert np.array_equal(r10["R_2"], 2 * MOVES[2]) and np.array_equal(r10["B_4"], 4 * MOVES[2])
    assert r10["valid_4"] and not r10["valid_8"]          # the replay ends at age 14
    assert pis.move_agreement(steps) == 1.0


def test_the_observation_flags_a_changed_tile_and_another_entity():
    traj, actions, probs, tiles, ft, others = _life()
    ft[11, 4] = 3.0                                       # foliage depleted in view between t = 10 and 11
    others[12] = True
    steps = pis.life_steps(traj, actions, probs, tiles, ft, others, HORIZONS)
    assert _row(steps, 10)["obs_view_changed"] and not _row(steps, 10)["view_changed"]
    assert _row(steps, 11)["obs_other"] and _row(steps, 12)["obs_other"] and not _row(steps, 9)["obs_other"]


def test_a_blocked_move_is_flagged():
    traj, actions, probs, tiles, ft, others = _life()
    traj[11:] = traj[10:-1]                                # the move at t = 10 did not happen
    assert _row(pis.life_steps(traj, actions, probs, tiles, ft, others, HORIZONS), 10)["blocked"]


def test_frames_read_the_tile_block_and_other_entities():
    n = 10
    layout = pis.Frames(20 + 16 * n)
    frame = np.zeros(20 + 16 * n)
    frame[layout.own] = 7
    frame[layout.row0] = 7                                 # the agent's own row
    frame[layout.tile0:] = np.arange(9)
    assert np.array_equal(layout.tiles(frame), np.arange(9)) and not layout.others(frame)
    frame[layout.row0 + pis.ENTITY_STRIDE * 3] = 12        # another agent in view
    assert layout.others(frame)
    with pytest.raises(ValueError):
        pis.Frames(20 + 16 * n + 1)


def test_tile_agreement_allows_depleted_foliage_only():
    tiles = np.full((10, 10), 2); tiles[4, 5] = 4
    traj = np.array([(4, 4), (4, 4)])
    good = tiles[3:6, 3:6].ravel().astype(float)
    depleted = good.copy(); depleted[5] = 3.0
    wrong = good.copy(); wrong[0] = 1.0
    assert pis.tile_agreement(np.stack([good, depleted]), traj, tiles) == (2, 2)
    assert pis.tile_agreement(np.stack([good, wrong]), traj, tiles) == (1, 2)


def test_the_fit_separates_the_real_from_the_favoured_move():
    rng = np.random.default_rng(0)
    real = MOVES[rng.integers(0, 4, 400)]
    favoured = MOVES[rng.integers(0, 5, 400)]
    d = 0.7 * real + 0.2 * favoured + rng.normal(0, 0.01, real.shape)
    assert pis.fit(d + 0.3, [real, favoured]) == pytest.approx([0.7, 0.2, 0.3, 0.3], abs=0.01)   # with the intercepts


def _synthetic(n_lives=400, age=24, seed=0, view_rate=0.6, mismatch_rate=0.3, carried=True):
    """Lives whose decoded spawn offset moves by -0.6 x the real move where the observed tiles change and by -0.5 x
    the favoured move where they do not, carried forward (a state that integrates its favoured move when blind).
    carried=False: the offset integrates every real move, and the read-out also shows -0.5 x the last favoured move
    for one step only (an echo of where the agent was heading, not an integrated move)."""
    rng = np.random.default_rng(seed)
    parts = []
    for life in range(n_lives):
        fav = rng.integers(0, 5, age + 1)
        probs = np.full((age + 1, 5), 0.1); probs[np.arange(age + 1), fav] = 0.6
        taken = np.where(rng.random(age) < mismatch_rate, rng.integers(0, 5, age), fav[:age])
        traj = np.zeros((age + 1, 2))
        traj[1:] = np.cumsum(MOVES[taken], axis=0)
        traj += 20
        changed = rng.random(age) < view_rate
        ft = np.zeros((age + 1, 9)); ft[1:, 0] = np.cumsum(changed)
        dec = np.zeros((age + 1, 2))
        for t in range(age):
            if carried:
                step = -0.6 * MOVES[taken[t]] if changed[t] else -0.5 * MOVES[fav[t]]
            else:
                step = -0.6 * MOVES[taken[t]] - 0.5 * MOVES[fav[t]] + (0.5 * MOVES[fav[t - 1]] if t else 0.0)
            dec[t + 1] = dec[t] + step + rng.normal(0, 0.02, 2)
        actions = np.zeros((age, 3), int); actions[:, pis.MOVE_HEAD] = taken
        part = pis.life_steps(traj, actions, probs, np.full((60, 60), 2), ft, np.zeros(age + 1, bool), HORIZONS)
        ts = part["t"]
        for h in HORIZONS:
            part[f"d_{h}"] = dec[np.minimum(ts + h, age)] - dec[ts]
        part["episode"] = np.full(len(ts), life // 4)
        part["agent"] = np.full(len(ts), str(life % 4))
        parts.append(part)
    steps = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    decoded = {"spawn_offset": {h: steps[f"d_{h}"] for h in HORIZONS}}
    return steps, decoded


def test_analyse_recovers_the_source_the_share_and_the_carried_error():
    steps, decoded = _synthetic()
    out = pis.analyse(steps, decoded, ["spawn_offset"], HORIZONS, np.random.default_rng(0), boot=50, perms=20)

    def get(analysis, subset, reg, k=1):
        sel = out[(out.analysis == analysis) & (out.subset == subset) & (out.regressor == reg) & (out.horizon == k)]
        return sel.iloc[0]

    assert get("step", "agree_obsview", "real").value == pytest.approx(-0.6, abs=0.02)
    blind_fav = get("step", "mismatch_obsblind", "favoured")
    assert blind_fav.value == pytest.approx(-0.5, abs=0.03)
    assert get("step", "mismatch_obsblind", "real").value == pytest.approx(0.0, abs=0.03)
    assert blind_fav.share == pytest.approx(0.5 / 0.6, abs=0.05)
    assert blind_fav.ci_low < blind_fav.value < blind_fav.ci_high
    assert blind_fav.null_low < 0 < blind_fav.null_high and blind_fav.value < blind_fav.null_low
    assert get("step", "mismatch_obsview", "favoured").value == pytest.approx(0.0, abs=0.03)
    for k in (2, 4, 8):                                    # the integrated favoured move is carried
        assert get("persistence", "mismatch_obsblind", "favoured", k).value == pytest.approx(-0.5, abs=0.06)
    assert get("persistence", "mismatch_obsview", "favoured", 4).value == pytest.approx(0.0, abs=0.06)
    assert set(out.subset) >= set(pis.STEP_SUBSETS)


def test_a_one_step_echo_of_the_favoured_move_is_not_carried():
    steps, decoded = _synthetic(carried=False)
    out = pis.analyse(steps, decoded, ["spawn_offset"], HORIZONS, np.random.default_rng(0), boot=20, perms=0)
    fav = out[(out.subset == "mismatch_obsblind") & (out.regressor == "favoured")]
    assert fav[fav.analysis == "step"].value.iloc[0] == pytest.approx(-0.5, abs=0.03)
    for k in (2, 4, 8):
        assert fav[(fav.analysis == "persistence") & (fav.horizon == k)].value.iloc[0] == pytest.approx(0.0, abs=0.06)
