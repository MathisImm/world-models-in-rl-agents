"""The move-logit effect of an intervention, computed exactly from recorded states."""
import torch



def test_mass_toward_follows_the_direction_asked_for():
    import numpy as np

    from rlmt_repro.probing.steer_logits import MOVES, mass_toward

    north, east = np.array([[-1.0, 0.0]]), np.array([[0.0, 1.0]])
    certain_north = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]])          # all mass on the North move
    assert mass_toward(certain_north, north)[0] == 1.0
    assert mass_toward(certain_north, east)[0] == 0.0              # a perpendicular move counts for nothing
    uniform = np.full((1, 5), 0.2)
    assert 0 < mass_toward(uniform, north)[0] < 1
    assert MOVES.shape == (5, 2)


def test_effects_are_zero_without_a_change_and_positive_when_the_policy_moves_toward_the_installed_direction():
    import numpy as np

    from rlmt_repro.probing.steer_logits import effects

    before = np.array([[0.5, 0.1, 0.2, 0.2, 0.0]])
    own, installed = np.array([[-1.0, 0.0]]), np.array([[1.0, 0.0]])   # own is North, we install South
    same = effects(before, before, installed, own)
    assert same["kl"] == 0.0 and same["toward"] == 0.0 and same["argmax"] == 0.0

    after = np.array([[0.1, 0.5, 0.2, 0.2, 0.0]])                      # the mass moves from North to South
    moved = effects(before, after, installed, own)
    assert moved["kl"] > 0 and moved["toward"] > 0 and moved["argmax"] == 1.0


def test_distribution_matches_a_softmax_of_the_move_head():
    import numpy as np
    import torch

    from rlmt_repro.probing.steer_logits import distribution

    rng = np.random.default_rng(0)
    h, w, b = rng.normal(size=(7, 12)), rng.normal(size=(5, 12)), rng.normal(size=5)
    expected = torch.softmax(torch.as_tensor(h @ w.T + b), dim=1).numpy()
    assert np.allclose(distribution(h, w, b), expected)


def test_the_installed_direction_is_the_counterfactual_value_not_the_change_in_it():
    """A 90 degree rotation sends the decoded value to R y, but the *change* R y - y points 135 degrees off both,
    so scoring 'toward' against the change would report movement away from the direction actually installed."""
    import numpy as np

    from rlmt_repro.probing.linear_readout import ROTATE_90

    y = np.array([[0.0, 4.0]])                       # water to the east
    value = y @ ROTATE_90.T                          # installed: to the north
    change = value - y
    cos = lambda a, b: float((a @ b.T) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert abs(cos(value, y)) < 1e-9                 # the installed value is perpendicular to the true one
    assert cos(change, value) < 0.71 + 1e-6 and cos(change, y) < -0.7   # the change is 135 degrees from the truth


def test_scaling_the_decoded_offset_moves_the_policy_along_it_when_the_policy_reads_it():
    """The test that separates 'the policy does not use this direction' from 'the read-out's sign convention is not
    the policy's': on a head built to follow the decoded offset, amplifying must push the move distribution further
    along it and shrinking must pull it back."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import MOVES, distribution, effects

    d = 6
    readout = np.zeros((d, 2))
    readout[0, 0] = readout[1, 1] = 1.0                       # the offset is held on dimensions 0 and 1
    weight = MOVES @ readout.T * 3.0                          # a head that scores each move by that offset
    h = np.zeros((1, d))
    h[0, :2] = [-2.0, 0.0]                                    # the offset points North
    before = distribution(h, weight, np.zeros(5))

    for scale, expected in ((2.0, 1), (0.5, -1), (-1.0, -1)):
        edited = h.copy()
        edited[0, :2] = np.array([-2.0, 0.0]) * scale
        after = distribution(edited, weight, np.zeros(5))
        along = effects(before, after, np.array([[-2.0, 0.0]]), np.array([[-2.0, 0.0]]))["along"]
        assert np.sign(along) == expected, (scale, along)


def test_action_subspace_decoding_beats_a_random_projection_only_for_what_the_head_reads():
    """Going the other way round: of what the move head actually sees, how much is the target."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import action_subspace_decoding

    rng = np.random.default_rng(0)
    n, d = 3000, 20
    x = rng.normal(size=(n, d))
    weight = np.zeros((5, d))
    weight[:, :4] = rng.normal(size=(5, 4))                   # the head reads only the first four dimensions
    weight[4, 4] = 1e-9                                        # keep it rank 5 so the basis is well defined
    seen = x[:, :2] + 0.05 * rng.normal(size=(n, 2))          # a target that lives where the head looks
    unseen = x[:, 10:12] + 0.05 * rng.normal(size=(n, 2))     # one that lives where it does not
    sub = {"train": np.arange(0, 2000), "validation": np.arange(2000, 2400), "test": np.arange(2400, n)}

    full, action, null, _, z, _ = action_subspace_decoding(x, seen, sub, weight, rng, draws=30)
    assert full > 0.9 and action > 0.9 and action > null + 0.5 and z > 3
    # A head that reads only part of the state lands *below* a random projection of the same rank, which spreads
    # over every dimension: "below the null" means the read path specifically excludes the quantity, and is as
    # informative as being above it.
    full, action, null, _, z, _ = action_subspace_decoding(x, unseen, sub, weight, rng, draws=30)
    assert full > 0.9 and action < 0.2 and action < null and z < -2


def test_positive_controls_recover_the_move_taken_and_water_in_view(tmp_path):
    """Without a quantity the policy provably uses, a negative result elsewhere cannot be believed."""
    import numpy as np
    from test_memory_probes import write_collection

    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.memory_probes import MOVE_HEAD, WATER
    from rlmt_repro.probing.steer_logits import positive_controls

    d, _ = write_collection(tmp_path, n_episodes=6, steps=10)
    records = load_records(str(d), "sampled", 0)
    controls = positive_controls(records)

    moves, ok, kind = controls["ctrl_move_taken"]
    assert kind == "control" and moves.shape[1] == 5
    assert np.all(moves[ok].sum(1) == 1)                       # exactly one move per usable record
    i = int(np.flatnonzero(ok)[0])
    life = (int(records.meta["episode"][i]), int(records.meta["agent"][i]))
    taken = int(records.actions[life][int(records.meta["age"][i]), MOVE_HEAD])
    assert moves[i].argmax() == taken

    seen, mask, _ = controls["ctrl_water_in_view"]
    assert mask.all() and set(np.unique(seen)) <= {0.0, 1.0}
    j = int(np.flatnonzero(seen[:, 0] == 1)[0]) if (seen == 1).any() else None
    if j is not None:                                          # the flag must match the map around the agent
        e = int(records.meta["episode"][j])
        r, c = int(records.meta["row"][j]), int(records.meta["col"][j])
        assert (records.tiles[e][max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] == WATER).any()


def test_far_stratum_excludes_arrival_states():
    """Water is impassable, so an adjacent agent drinks by standing still and cannot step onto it: 'head toward the
    water' is not the right policy there. Pooling those states with distant ones mixes two opposite prescriptions."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import strata_of

    own = np.array([[0.0, 1.0], [1.0, -1.0], [0.0, 4.0], [-3.0, 2.0]])   # two adjacent, two distant
    strata = dict(strata_of(own))
    assert strata["all"].all()
    assert strata["far"].tolist() == [False, False, True, True]

    assert [n for n, _ in strata_of(np.array([[0.0, 1.0]]))] == ["all"]   # no split when nothing is far


def test_steps_remaining_control_counts_down_to_the_end_of_the_life(tmp_path):
    """The control the critic must pass: the reward is dominated by the death penalty, so a state's value tracks how
    soon the agent dies - and unlike everything else in the battery this target has exact ground truth."""
    import numpy as np
    from test_memory_probes import write_collection

    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.steer_logits import positive_controls

    d, _ = write_collection(tmp_path, n_episodes=5, steps=12)
    records = load_records(str(d), "sampled", 0)
    remaining, mask, _ = positive_controls(records)["ctrl_steps_remaining"]
    assert mask.all() and (remaining >= 0).all()
    i = 0
    life = (int(records.meta["episode"][i]), int(records.meta["agent"][i]))
    assert remaining[i, 0] == len(records.trajectories[life]) - 1 - int(records.meta["age"][i])


def test_manifold_checks_catch_an_edit_that_leaves_the_box_and_the_data():
    """The LSTM output is o * tanh(c) with o in (0, 1), so a real state can never have |h| >= 1: any edited
    coordinate that does is off-manifold with certainty, before any density model is involved."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import manifold_stats, real_difference_edit

    rng = np.random.default_rng(0)
    real = np.tanh(rng.normal(size=(800, 8)) * 0.5)           # inside the box, as h always is
    cov = np.cov(real, rowvar=False) + 1e-6 * np.eye(8)

    honest = manifold_stats(real, real, cov, rng)
    assert honest["outside_box"] == 0.0 and honest["max_abs"] < 1.0
    assert 0.5 < honest["neighbour_ratio"] < 2.0               # the data sits among itself

    wild = real + rng.normal(size=real.shape) * 3.0
    broken = manifold_stats(wild, real, cov, rng)
    assert broken["outside_box"] > 0.5 and broken["neighbour_ratio"] > honest["neighbour_ratio"] * 3

    # a placebo built from real differences is a displacement the data actually contains
    delta = rng.normal(size=(50, 8)) * 0.1
    edit = real_difference_edit(delta, real, cov, rng)
    assert edit.shape == delta.shape
    length = lambda a: np.sqrt((a * np.linalg.solve(cov, a.T).T).sum(1))
    assert np.allclose(length(edit), length(delta), atol=1e-6)  # matched where it counts


class _TinyHeads(torch.nn.Module):
    """A stand-in policy carrying only the two layers steer_logits reads; module level so it can be pickled."""

    def __init__(self, dim):
        super().__init__()
        self.move = torch.nn.Linear(dim, 5)
        self.value_head = torch.nn.Linear(dim, 1)


def test_the_cli_runs_end_to_end_on_a_synthetic_collection(tmp_path):
    """A smoke test over the whole module, which would have caught the undefined name that reached the cluster."""
    import csv

    from test_memory_probes import write_collection

    from rlmt_repro.probing.episode_data import load_records
    from rlmt_repro.probing.steer_logits import main

    d, config = write_collection(tmp_path, n_episodes=40, steps=12)
    dim = load_records(str(d), "sampled", 0).inputs["h"].shape[1]
    ckpt = tmp_path / "model.pt"
    torch.save(_TinyHeads(dim), ckpt)

    out = tmp_path / "logits.csv"
    main(["--episodes-dir", str(d), "--config-path", str(config), "--checkpoint", str(ckpt), "--run-id", "s",
          "--ckp", "1", "--input", "h", "--out-csv", str(out), "--max-states", "200", "--min-records", "20"])
    rows = list(csv.DictReader(open(out)))
    assert rows and {"decode", "manifold"} <= {r["route"] for r in rows}
    assert {"treated", "placebo", "placebo_real", "treated_minus_placebo", "treated_over_placebo"} <= {r["arm"] for r in rows}
    with_ci = [r for r in rows if r["ci_low"] not in ("", None)]
    assert with_ci and all(float(r["ci_low"]) <= float(r["ci_high"]) for r in with_ci)


def test_need_strata_separate_agents_that_should_approach_from_agents_that_should_leave():
    """A thirsty agent should head for remembered water and a sated one has no reason to; the swap measured them
    moving in opposite directions. Sated states dominate these collections, so pooling them inverts the aggregate."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import strata_of

    own = np.tile([0.0, 5.0], (300, 1))
    water = np.concatenate([np.full(120, 10.0), np.full(180, 90.0)])
    food = np.full(300, 90.0)
    strata = dict(strata_of(own, water, food))
    assert strata["thirsty"].sum() == 120 and strata["sated"].sum() == 180
    assert not (strata["thirsty"] & strata["sated"]).any()

    # every target here is already far, so no distance split is offered; with no agent in either need class no
    # need split is offered either
    assert [n for n, _ in strata_of(own, np.full(300, 55.0), food)] == ["all"]


def test_interchange_installs_a_real_donor_value_and_keeps_the_state_in_the_box():
    """The synthetic edits push 3-7 percent of coordinates outside |h| < 1, which the architecture guarantees for
    real states. Swapping in a real donor's component installs a value the distribution actually produces and
    overshoots the box far less, though it does not eliminate the overshoot."""
    import numpy as np

    from rlmt_repro.collection.intervene import erase_projector
    from rlmt_repro.probing.steer_logits import interchange

    rng = np.random.default_rng(0)
    n, d = 600, 8
    x = np.tanh(rng.normal(size=(n, d)))                       # real states live inside the box
    w = np.zeros((d, 2))
    w[0, 0] = w[1, 1] = 1.0
    y = x[:, :2] * 10.0                                        # the target is read off the first two dimensions
    cov = np.cov(x, rowvar=False) + 1e-6 * np.eye(d)
    index = np.arange(n)

    edited, ok, donor = interchange(x, y, index, erase_projector(w, cov), rng, opposite=True)
    assert ok.sum() > n / 2
    # mixing two in-box states through an oblique projector can still overshoot, but far less than a synthesised
    # edit, which reaches |h| of 2.1 to 2.8 on the real collections
    assert np.abs(edited).max() < 1.5
    assert np.allclose(edited[ok] @ w, x[donor[ok]] @ w)        # the donor's decoded value is what got installed
    # the projector is oblique - minimal in the data's metric, not in Euclidean terms - so the change lies in the
    # span of Sigma W rather than of W, and other read-outs do move; that is the cross-talk the battery reports
    axes = np.linalg.qr(erase_projector(w, cov).T)[0]
    change = edited[ok] - x[ok]
    assert np.allclose(change, change @ axes @ axes.T, atol=1e-8)

    same = interchange(x, y, index, erase_projector(w, cov), rng, opposite=False)[0]
    cos = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    assert cos(edited[ok][:, :2], x[ok][:, :2]).mean() < cos(same[ok][:, :2], x[ok][:, :2]).mean()


def test_fresh_heads_are_calibrated_against_the_null_on_an_isotropic_state():
    """With no privileged basis in the state, every init scheme must sit on the null: mean z near 0, spread near 1.
    A departure on real states therefore points at the state's geometry, not at the calibration code."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import fresh_head, head_calibration

    rng = np.random.default_rng(3)
    n, d = 2400, 16
    x = rng.normal(size=(n, d))
    y = x[:, :2] @ rng.normal(size=(2, 2)) + 0.3 * rng.normal(size=(n, 2))
    sub = {"train": np.arange(0, 1600), "validation": np.arange(1600, 2000), "test": np.arange(2000, n)}
    out = head_calibration(x, y, sub, (5, d), rng, n_heads=40, draws=120)
    for init, zs in out.items():
        assert abs(zs.mean()) < 0.6 and 0.5 < zs.std() < 1.6, (init, zs.mean(), zs.std())

    w = fresh_head((5, 64), "torch_uniform", rng)
    assert np.abs(w).max() <= 1 / 8 and abs(w.std() - 0.0722) < 0.01          # PyTorch's nn.Linear default
    q = fresh_head((5, 64), "orthogonal", rng)
    assert np.allclose(q @ q.T, np.eye(5), atol=1e-10)


def test_episode_bootstrap_intervals_widen_with_clustering_and_ratios_are_consistent():
    """States of one episode move together; intervals that ignored that would be too narrow."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import EpisodeBootstrap

    rng = np.random.default_rng(0)
    episodes = np.repeat(np.arange(300), 8)
    keep = np.ones(len(episodes), bool)
    independent = rng.normal(size=len(episodes))
    clustered = rng.normal(size=300)[episodes] + 0.2 * rng.normal(size=len(episodes))
    boot = EpisodeBootstrap(episodes, np.random.default_rng(1), draws=600)
    lo_i, hi_i = boot.interval(independent, keep)
    lo_c, hi_c = boot.interval(clustered, keep)
    assert lo_i < independent.mean() < hi_i and lo_c < clustered.mean() < hi_c
    assert (hi_c - lo_c) > 2 * (hi_i - lo_i)            # the same variance, clustered, gives a much wider interval

    num, den = 2 + clustered, 1 + np.abs(independent)
    point, lo, hi = boot.ratio(num, den, keep)
    assert abs(point - num.mean() / den.mean()) < 1e-9 and lo < point < hi


def test_strata_split_approaching_from_departing_and_drop_the_unknown():
    """The pooled dose-response is dominated by agents walking away from the cell. This stratum measures the two
    phases instead of matching them on distance, so it has to exclude records whose phase is unknown rather than
    lumping them with one side."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import strata_of

    own = np.tile(np.array([[0.0, 5.0]]), (400, 1))
    approaching = np.zeros(400, bool); approaching[:150] = True
    known = np.ones(400, bool); known[380:] = False        # 20 records too young to have a phase
    names = dict(strata_of(own, approaching=approaching, known=known))
    assert "approaching" in names and "departing" in names
    assert names["approaching"].sum() == 150
    assert names["departing"].sum() == 230                  # 400 - 150 - 20 unknown
    assert not (names["approaching"] & names["departing"]).any()


def test_the_phase_is_read_off_the_trajectory_not_the_offset():
    """Closing on a cell means being nearer than `back` steps ago, which needs the past position - an agent can
    be far from the cell and approaching, or near and leaving."""
    import numpy as np

    from rlmt_repro.probing.steer_logits import approach_phase

    traj = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], [0, 8]], dtype=np.int16)
    records = type("R", (), {
        "meta": {"episode": np.array([0]), "agent": np.array([1]), "age": np.array([8]),
                 "row": np.array([0]), "col": np.array([8])},
        "trajectories": {(0, 1): traj}})()
    # the cell lies ahead at (0, 12): the agent has been walking toward it for 8 steps
    ahead, known = approach_phase(records, [0], np.array([[0.0, 4.0]]), back=8)
    assert known[0] and ahead[0]
    # the cell lies behind at (0, 0): it has been walking away
    behind, known2 = approach_phase(records, [0], np.array([[0.0, -8.0]]), back=8)
    assert known2[0] and not behind[0]


def test_a_past_offset_is_phased_over_a_lookback_shorter_than_its_own_window():
    """With an 8-step lookback every agent is 'departing' from where it stood 8 steps ago - it stood on that cell at the
    start of the window. The path offset is therefore phased over the last 2 steps: is it heading back there now."""
    import pytest

    from rlmt_repro.probing.steer_logits import phase_lookback
    assert phase_lookback("nearest_water") == 8
    assert phase_lookback("past_offset_8") == 2 and phase_lookback("past_offset_16") == 2
    with pytest.raises(ValueError, match="not shorter"):
        phase_lookback("past_offset_2")
