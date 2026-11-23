import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_pairing_and_need_classes():
    import numpy as np

    from rlmt_repro.collection.intervene import need_class, nearest_remembered, pair_by_direction

    assert need_class((100, 90, 20), 40, 70) == "thirsty"    # water low, food high
    assert need_class((100, 20, 90), 40, 70) == "hungry"      # the other way round: a need, not "sated"
    assert need_class((100, 90, 90), 40, 70) == "fed"         # only both-high counts as no need
    assert need_class((100, 50, 50), 40, 70) is None
    assert need_class((100, 20, 20), 40, 70) is None          # both low: neither class
    offset, distance = nearest_remembered({(5, 5), (1, 1)}, (2, 2))
    assert offset.tolist() == [-1.0, -1.0] and distance == 2
    assert nearest_remembered(set(), (2, 2)) == (None, None)

    offsets = {1: np.array([3.0, 0.0]), 2: np.array([-4.0, 0.0]), 3: np.array([2.0, 0.0]), 4: np.array([5.0, 1.0])}
    arms = pair_by_direction(offsets)
    treated, placebo = arms["treated"], arms["placebo"]
    assert treated == [(1, 2)]                                # opposite directions
    assert placebo == [(3, 4)]                                # the remaining pair points the same way
    assert all(not pairs for pairs in pair_by_direction({1: np.array([1.0, 0.0])}).values())


def test_edits_install_the_value_and_the_placebo_matches_its_norm():
    import numpy as np

    from rlmt_repro.collection.intervene import ROTATIONS, min_norm_edit, random_edit

    rng = np.random.default_rng(0)
    weights, bias = rng.standard_normal((16, 2)), np.array([0.5, -0.5])
    state = rng.standard_normal(16)
    decoded = state @ weights + bias
    target = decoded @ ROTATIONS[180].T
    delta = min_norm_edit(state, weights, bias, target)
    assert np.allclose((state + delta) @ weights + bias, target)
    assert np.allclose(target, -decoded)
    rotated90 = decoded @ ROTATIONS[90].T
    assert abs(float(rotated90 @ decoded)) < 1e-9                      # a right angle
    cov = np.eye(16)                                                    # isotropic: whitened and raw length agree
    placebo = random_edit(delta, cov, rng)
    assert abs(np.linalg.norm(placebo) - np.linalg.norm(delta)) < 1e-9  # same size, no directional content


def test_readout_roundtrip(tmp_path):
    import csv

    import numpy as np
    from test_memory_probes import write_collection

    from rlmt_repro.collection.intervene import load_readout
    from rlmt_repro.probing.linear_readout import main

    d, config = write_collection(tmp_path, n_episodes=40, steps=12)
    npz = tmp_path / "readout.npz"
    main(["--episodes-dir", str(d), "--config-path", str(config), "--run-id", "s", "--ckp", "1", "--split-seed", "0", "--record-set", "sampled", "--input", "c", "--seed", "0",
          "--out-csv", str(tmp_path / "r.csv"), "--save-readout", str(npz)])
    weights, bias, axes = load_readout(str(npz), "nearest_water")
    assert axes.shape == weights.shape  # the whitened route rescales the read-out by the state variance
    with open(tmp_path / "r.csv") as fh:
        rows = list(csv.DictReader(fh))
    dim = int(next(r["n_train"] for r in rows)) and weights.shape[0]
    assert weights.shape == (dim, 2) and bias.shape == (2,) and np.isfinite(weights).all()


def test_counterfactual_values_per_edit_target():
    from types import SimpleNamespace

    import numpy as np

    from rlmt_repro.collection.intervene import ROTATIONS, InterventionRollout

    decoded, offset = np.array([3.0, 4.0]), np.array([-2.0, 6.0])
    rotate = SimpleNamespace(edit_target="water_offset", rotation=ROTATIONS[90], rng=np.random.default_rng(0),
                             shift_cells=5.0, level_value=90.0)
    target, expected = InterventionRollout._counterfactual(rotate, decoded, offset)
    assert np.allclose(target, decoded @ ROTATIONS[90].T) and np.allclose(expected, target)
    assert abs(float(target @ decoded)) < 1e-9  # a right angle to the decoded direction

    shift = SimpleNamespace(edit_target="position", rotation=ROTATIONS[90], rng=np.random.default_rng(0),
                            shift_cells=5.0, level_value=90.0)
    target, expected = InterventionRollout._counterfactual(shift, decoded, offset)
    assert abs(np.linalg.norm(target - decoded) - 5.0) < 1e-9          # the false position sits shift_cells away
    assert np.allclose(expected, offset - (target - decoded))          # heading of an agent that believes the shift

    level = SimpleNamespace(edit_target="water_level", rotation=ROTATIONS[90], rng=np.random.default_rng(0),
                            shift_cells=5.0, level_value=90.0)
    target, expected = InterventionRollout._counterfactual(level, np.array([12.0]), offset)
    assert target.tolist() == [90.0] and np.allclose(expected, offset)  # the direction is not what the edit changes


def test_min_norm_edit_along_given_axes_installs_the_value_and_stays_on_them():
    import numpy as np

    from rlmt_repro.collection.intervene import min_norm_edit

    rng = np.random.default_rng(3)
    d = 9
    state, weights, bias = rng.normal(size=d), rng.normal(size=(d, 2)), rng.normal(size=2)
    axes = np.zeros((d, 2))
    axes[0, 0] = axes[1, 1] = 1.0                      # steering is confined to the first two dimensions
    value = np.array([2.0, -1.0])
    delta = min_norm_edit(state, weights, bias, value, axes)
    assert np.allclose((state + delta) @ weights + bias, value)   # the read-out lands on the requested value
    assert np.allclose(delta[2:], 0.0)                             # and nothing outside the axes moved


def test_load_readout_returns_the_axes_each_route_asks_for(tmp_path):
    import numpy as np

    from rlmt_repro.collection.intervene import load_readout

    path = tmp_path / "readout.npz"
    w, b, dim = np.ones((4, 2)), np.zeros(2), np.full((4, 2), 3.0)
    cov = np.diag([1.0, 2.0, 4.0, 8.0])
    np.savez(path, nearest_water_weights=w, nearest_water_bias=b, nearest_water_dim=dim, state_cov=cov)
    assert load_readout(path, "nearest_water", "pinv")[2] is None
    assert np.allclose(load_readout(path, "nearest_water", "whitened")[2], cov @ w)
    assert np.allclose(load_readout(path, "nearest_water", "dim")[2], dim)


def test_erase_removes_what_the_readout_sees_and_the_placebo_removes_as_much_variance():
    """Erasure must leave the read-out at its mean, and its control must cost the state as much variance without
    touching the target, or a behavioural loss could be blamed on the amount removed rather than on what it was."""
    import numpy as np

    from rlmt_repro.collection.intervene import erase_projector, random_projector

    rng = np.random.default_rng(4)
    n, d, k = 2000, 12, 2
    var = rng.uniform(0.05, 4.0, size=d)
    x = rng.normal(size=(n, d)) * np.sqrt(var)
    cov = np.diag(var)
    w, b = rng.normal(size=(d, k)), rng.normal(size=k)
    mean = x.mean(0)

    p_erase = erase_projector(w, cov)
    erased = x - (x - mean) @ p_erase.T
    assert np.allclose(erased @ w + b, np.broadcast_to(mean @ w + b, (n, k)), atol=1e-8)  # no variation is left

    p_random = random_projector(k, cov, rng)
    lost = lambda p: float((((x - mean) @ p.T) ** 2).sum(1).mean() / ((x - mean) ** 2).sum(1).mean())
    assert 0.3 < lost(p_random) / lost(p_erase) < 3.0  # the two subspaces cost the state a comparable amount
    randomised = x - (x - mean) @ p_random.T
    assert np.linalg.norm(np.cov(randomised @ w, rowvar=False)) > 1e-6  # and the target survives the placebo


def test_the_edit_placebo_is_matched_in_standard_deviations_not_in_raw_length():
    """With a whitened treated edit, a Euclidean-matched random direction is the more disruptive arm and the
    contrast would flatter the treatment on every outcome."""
    import numpy as np

    from rlmt_repro.collection.intervene import random_edit

    rng = np.random.default_rng(5)
    var = np.concatenate([np.full(3, 9.0), np.full(30, 0.01)])   # a few broad axes, many narrow ones
    cov = np.diag(var)
    delta = np.concatenate([rng.normal(size=3) * 3.0, np.zeros(30)])   # a treated edit on the broad axes
    whitened = lambda v: float(np.sqrt(np.sum(v ** 2 / var)))

    placebo = random_edit(delta, cov, rng)
    assert abs(whitened(placebo) - whitened(delta)) < 1e-8         # matched where it counts

    naive = rng.standard_normal(len(var))
    naive = naive / np.linalg.norm(naive) * np.linalg.norm(delta)  # the old, Euclidean-matched placebo
    assert whitened(naive) > 3 * whitened(delta)                   # which lands far further out of the distribution


def test_erasure_is_the_leace_eraser_and_its_control_costs_the_state_as_much():
    """Checked against the LEACE construction written in the whitening basis: the same operator must come out of
    Sigma^1/2 P_{Sigma^-1/2 Sigma_xz} Sigma^-1/2, and correlations between dimensions must matter."""
    import numpy as np

    from rlmt_repro.collection.intervene import erase_projector, random_projector

    rng = np.random.default_rng(6)
    n, d, k = 4000, 10, 2
    mix = rng.normal(size=(d, d))
    x = rng.normal(size=(n, d)) @ mix.T                     # correlated, anisotropic states
    cov = np.cov(x, rowvar=False)
    w = rng.normal(size=(d, k))

    root = np.linalg.cholesky(cov)
    inv_root = np.linalg.inv(root)
    b = inv_root @ (cov @ w)                                 # Sigma^-1/2 Sigma_xz
    leace = root @ (b @ np.linalg.pinv(b)) @ inv_root        # the reference form
    assert np.allclose(erase_projector(w, cov), leace, atol=1e-8)

    mean = x.mean(0)
    erased = x - (x - mean) @ erase_projector(w, cov).T
    assert np.allclose(erased @ w, np.broadcast_to(mean @ w, (n, k)), atol=1e-8)  # nothing linear is left

    lost = lambda p: float((((x - mean) @ p.T) ** 2).sum(1).mean() / ((x - mean) ** 2).sum(1).mean())
    ratio = lost(random_projector(k, cov, rng)) / lost(erase_projector(w, cov))
    assert 0.2 < ratio < 5.0                                 # the control removes a comparable share of the state


def test_pairs_are_matched_and_the_three_arms_span_the_angle():
    """The placebo swap is close to a no-op whatever the mechanism, so a two-arm contrast cannot tell a directional
    read-out from plain randomisation. The orthogonal arm gives the contrast a shape, and pairs must be matched on
    distance and age or the arms differ in how big a perturbation they are, not only in direction."""
    import numpy as np

    from rlmt_repro.collection.intervene import match_bin, pair_by_direction

    east, west, north = np.array([0.0, 6.0]), np.array([0.0, -6.0]), np.array([6.0, 0.0])
    offsets = {1: east, 2: west, 3: north, 4: east}
    same = {i: match_bin(6, 30) for i in offsets}
    arms = pair_by_direction(offsets, same)
    assert (1, 2) in arms["treated"]                       # opposite directions
    assert arms["orthogonal"] == [(3, 4)]                  # perpendicular, the middle of the curve
    assert not arms["placebo"]                             # both same-direction agents are already used

    # a candidate in another distance bin is never paired, however well its direction fits
    split = {1: match_bin(4, 30), 2: match_bin(25, 30), 3: match_bin(4, 30), 4: match_bin(4, 30)}
    arms = pair_by_direction(offsets, split)
    assert all((1, 2) not in pairs for pairs in arms.values())  # the only opposite pair straddles two bins
    assert arms["orthogonal"] == [(1, 3)] and not arms["placebo"]


def test_heading_bins_separate_the_compass_and_the_stationary_agent():
    """A swap between agents walking opposite ways transplants a motor plan as well as a memory; pairing within a
    heading sector holds the motor plan fixed across the arms."""
    from rlmt_repro.collection.intervene import heading_bin, match_bin, pair_by_direction

    import numpy as np

    east, north, west, south = (0, 3), (-3, 0), (0, -3), (3, 0)
    bins = [heading_bin(v) for v in (east, north, west, south)]
    assert len(set(bins)) == 4 and heading_bin((0, 0)) == 8
    assert heading_bin((0, 3)) == heading_bin((1, 3))                 # a small deviation stays in the sector

    offsets = {1: np.array([0.0, 6.0]), 2: np.array([0.0, -6.0])}     # water in opposite directions
    same_walk = {i: match_bin(6, 30) + (heading_bin(east),) for i in offsets}
    assert pair_by_direction(offsets, same_walk)["treated"] == [(1, 2)]
    opposite_walk = {1: match_bin(6, 30) + (heading_bin(east),), 2: match_bin(6, 30) + (heading_bin(west),)}
    assert all(not pairs for pairs in pair_by_direction(offsets, opposite_walk).values())


def test_transplant_donors_match_need_and_age_and_the_arms_are_the_three_designed():
    """The transplant contrast holds everything a donor state carries fixed across arms; donors are matched to the
    recipient on need and age, because those are what a whole-state transplant would otherwise confound."""
    import numpy as np

    from rlmt_repro.collection.intervene import TRANSPLANT_ARMS, age_bin, pick_donor

    assert TRANSPLANT_ARMS == ("treated", "placebo", "erased_random")
    rng = np.random.default_rng(0)
    off = np.array([0.0, 5.0])
    donors = {3: ("thirsty", off, 5, 30, (0, 1)), 4: ("sated", off, 5, 30, (0, 1)),
              5: ("thirsty", off, 5, 90, (0, 1)), 6: ("thirsty", off, 5, 45, (0, 1))}
    strict = {pick_donor("thirsty", 25, donors, rng, max_bin_gap=0) for _ in range(50)}
    assert strict == {3, 6}                                  # same need, same age bin (21-60), never 4 or 5
    loose = {pick_donor("thirsty", 25, donors, rng, max_bin_gap=1) for _ in range(80)}
    assert loose == {3, 5, 6}                                # one bin apart is allowed; the sated donor never is
    assert pick_donor("thirsty", 25, donors, rng, max_bin_gap=0, exclude=3) == 6   # a recipient never donates to itself
    assert age_bin(25) == age_bin(45) != age_bin(90)
    assert pick_donor("sated", 100, donors, rng, max_bin_gap=0) is None


def test_balanced_pairing_lifts_the_smallest_arm_where_fixed_order_starves_it():
    """With a fixed arm order the first arm takes every pair it can. Offering each pair to the currently smallest arm,
    with counts carried across calls as the rollout carries them across ticks, lifts the orthogonal arm - limited by
    how many pairs fall in its narrow angle window - without throwing pairs away."""
    import numpy as np

    from rlmt_repro.collection.intervene import ARMS, pair_by_direction

    rng = np.random.default_rng(0)
    fixed = {name: 0 for name, _, _ in ARMS}
    balanced = {name: 0 for name, _, _ in ARMS}
    for _ in range(600):                                    # many small ticks of 2-6 eligible agents
        k = int(rng.integers(2, 7))
        angles = rng.uniform(0, 2 * np.pi, k)
        offsets = {i + 1: np.array([np.cos(a), np.sin(a)]) * 5 for i, a in enumerate(angles)}
        for name, pairs in pair_by_direction(offsets).items():
            fixed[name] += len(pairs)
        for name, pairs in pair_by_direction(offsets, arm_counts=balanced).items():
            balanced[name] += len(pairs)
    print("fixed", fixed, "balanced", balanced)
    assert balanced["orthogonal"] >= 1.5 * fixed["orthogonal"]
    assert max(balanced.values()) / min(balanced.values()) < max(fixed.values()) / min(fixed.values())
    assert sum(balanced.values()) >= 0.8 * sum(fixed.values())


def test_erasing_both_tensors_leaves_the_linear_read_outs_nothing_and_the_placebo_most():
    """The regeneration experiment erases the water read-out from h and c at once; right after it neither linear
    read-out may see the target any more, while a random erasure of the same rank leaves both intact."""
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout, erase_projector

    rng = np.random.default_rng(0)
    d, n_agents = 16, 40
    mix = rng.normal(size=(d, d))
    h = rng.normal(size=(1, n_agents, d)) @ mix.T
    c = rng.normal(size=(1, n_agents, d)) @ mix.T
    cov_h, cov_c = np.cov(h[0], rowvar=False) + 1e-6 * np.eye(d), np.cov(c[0], rowvar=False) + 1e-6 * np.eye(d)
    mean_h, mean_c = h[0].mean(0), c[0].mean(0)
    w_h, w_c = rng.normal(size=(d, 2)), rng.normal(size=(d, 2))

    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.rng, self.slot = np.random.default_rng(1), 1
    self.readout, self.readout_h = (w_c, np.zeros(2), None), (w_h, np.zeros(2), None)
    self.both_readouts = {0: (w_h, cov_h, mean_h), 1: (w_c, cov_c, mean_c)}
    self.memory_projectors = {slot: (erase_projector(w, cov), m) for slot, (w, cov, m) in self.both_readouts.items()}
    state = (torch.as_tensor(h.copy()), torch.as_tensor(c.copy()))
    eligible = {aid: ("sated", np.array([0.0, 5.0]), 5, 30, (0, 1)) for aid in range(1, n_agents + 1)}
    events = self._apply_erase_both(state, eligible)

    treated = [e for e in events if e["arm"] == "treated"]
    placebo = [e for e in events if e["arm"] == "placebo"]
    assert treated and placebo
    for e in treated:                                     # both read-outs sit at the mean after erasure
        assert np.allclose(e["decoded_after"], mean_c @ w_c, atol=1e-6)
        assert np.allclose(e["decoded_h_after"], mean_h @ w_h, atol=1e-6)
    moved = np.mean([np.linalg.norm(np.subtract(e["decoded_after"], e["decoded_before"])) for e in placebo])
    spread = np.linalg.norm(np.std(c[0] @ w_c, axis=0))
    assert moved < spread                                  # a random erasure leaves the read-out mostly where it was


def test_direction_context_records_path_spawn_and_how_old_the_water_memory_is():
    """The swap's remaining confound is every other direction the state carries; they are logged for recipient and
    donor so they can enter the same regression as the water direction."""
    from collections import deque

    import numpy as np

    from rlmt_repro.collection.intervene import CONTEXT_FIELDS, context_columns, direction_context, nearest_remembered
    from rlmt_repro.drink_sites import DrinkMemory

    history = deque([(0, c) for c in range(18)], maxlen=17)          # walked east one cell per tick
    position = (0, 17)
    seen = {(3, 17): 40, (9, 9): 10}                                 # water cell -> tick last in view
    drinks = DrinkMemory()
    drinks.drink(12, (9, 10), {(9, 9)})
    drinks.drink(30, (9, 10), {(9, 9)})
    free = np.ones((20, 20), bool)
    free[1, 12:20] = False                                           # a wall between the agent and the water south
    landmarks = {"centre": (10, 10), "explored": (0 * 18, sum(range(18)), 18), "seen_foliage": {(2, 15): 44},
                 "free": free}
    ctx = direction_context(history, (5, 0), position, seen, tick=50, drinks=drinks, landmarks=landmarks)
    assert ctx["centre"] == (10.0, -7.0) and ctx["explored"] == (0.0, 8.5 - 17) and ctx["foliage"] == (2.0, -2.0)
    assert ctx["since_drink"] == 20.0
    assert ctx["past8"] == (0.0, -8.0) and ctx["past16"] == (0.0, -16.0)
    assert ctx["spawn"] == (5.0, -17.0)
    assert ctx["water_recency"] == 10.0                               # nearest remembered cell (3, 17), seen at 40
    assert ctx["home"] == (9.0, -8.0) and ctx["last_drink"] == (9.0, -8.0) and ctx["home_bouts"] == 2
    assert ctx["foliage_recency"] == 6.0                              # (2, 15) last in view at 44
    assert ctx["water_n_seen"] == 2 and ctx["water_second_gap"] == 17 - 3   # (9, 9) is 17 moves, (3, 17) is 3
    assert ctx["water_detour"] == 12        # 6 west, 2 down, 6 east to (2, 17) beside the water: 14 moves, bound 2
    assert ctx["foliage_n_seen"] == 1 and ctx["foliage_second_gap"] == -1

    young = direction_context(deque([(0, 0), (0, 1)], maxlen=17), (0, 0), (0, 1), {}, tick=2, drinks=DrinkMemory(),
                              landmarks={"centre": (5, 5), "explored": (0, 1, 2), "seen_foliage": {},
                                         "free": np.ones((5, 5), bool)})
    assert np.isnan(young["since_drink"]) and all(np.isnan(v) for v in young["foliage"])
    assert all(np.isnan(v) for v in young["past8"]) and np.isnan(young["water_recency"])
    assert all(np.isnan(v) for v in young["home"] + young["last_drink"]) and young["home_bouts"] == 0
    assert np.isnan(young["foliage_recency"]) and young["water_n_seen"] == 0 and young["water_detour"] == -1

    assert nearest_remembered(seen, position)[0].tolist() == [3.0, 0.0]   # a dict of cells works like the set did
    assert set(context_columns(ctx, "donor_")) == {f"donor_{f}" for f in CONTEXT_FIELDS}
    assert all(v == "" for v in context_columns(None, "").values())


def test_an_edit_applied_before_the_head_reaches_the_same_step_and_carries_into_the_next():
    """The move head must read the edited h in the step the edit is made, and the next step must start from the
    edited state; outside `call` the hook changes nothing."""
    import torch

    from rlmt_repro.collection.intervene import BeforeHead

    torch.manual_seed(0)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent = torch.nn.LSTM(4, 3)
            self.head = torch.nn.Linear(3, 2)

        def forward(self, x, state):
            out, state = self.recurrent(x.unsqueeze(0), state)
            return self.head(out[-1]), state

    net = Tiny()
    hook = BeforeHead(net.recurrent)
    x = torch.randn(5, 4)
    with torch.no_grad():
        plain_logits, plain_state = net(x, None)

    def silence_agent_two(state):
        for tensor in state:
            tensor[:, 2] = 0.0

    logits, state = hook.call(net, x, None, silence_agent_two)
    assert torch.allclose(logits[2], net.head.bias)                 # the head read the edited h in this very step
    keep = [0, 1, 3, 4]
    assert torch.allclose(logits[keep], plain_logits[keep])
    assert torch.all(state[0][:, 2] == 0) and torch.all(state[1][:, 2] == 0)
    with torch.no_grad():
        nxt, _ = net(x, state)
        assert torch.allclose(nxt[keep], net(x, plain_state)[0][keep])
        assert not torch.allclose(nxt[2], net(x, plain_state)[0][2])  # the next step starts from the edited state
        assert torch.allclose(net(x, None)[0], plain_logits)          # inert outside call()
    # the output gate derived in the hook reproduces the LSTM's own h
    assert torch.allclose(hook.output_gate * torch.tanh(plain_state[1]), plain_state[0], atol=1e-6)

    def zero_c_of_agent_two(state):  # an edit of c alone, carried into h in the same step
        state[1][:, 2] = 0.0
        hook.sync_h(state, 2)

    logits, state = hook.call(net, x, None, zero_c_of_agent_two)
    assert torch.allclose(logits[2], net.head.bias) and torch.all(state[0][:, 2] == 0)
    assert torch.allclose(logits[keep], plain_logits[keep])
    try:
        BeforeHead(torch.nn.LSTM(4, 3, num_layers=2))
    except ValueError:
        pass
    else:
        raise AssertionError("a two-layer LSTM must be refused")


def test_home_trip_eligibility_and_a_held_position_shift_moves_with_the_decoded_position():
    from types import SimpleNamespace

    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout, home_trip_target
    from rlmt_repro.drink_sites import DrinkMemory

    drinks = DrinkMemory()
    assert home_trip_target(drinks, (10, 10), 4) == (None, None)            # no drink yet, no home
    drinks.drink(5, (3, 4), {(2, 4)})
    offset, distance = home_trip_target(drinks, (6, 10), 4)
    assert offset.tolist() == [-4.0, -6.0] and distance == 10
    assert home_trip_target(drinks, (4, 6), 4) == (None, None)               # Chebyshev 2 from home: not a trip

    from rlmt_repro.collection.intervene import held_target, mahalanobis

    rng = np.random.default_rng(0)
    d = 12
    weights, bias = rng.standard_normal((d, 2)), np.array([1.0, -2.0])
    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.readout, self.slot, self.state_cov = (weights, bias, None), 0, np.eye(d)
    state = (torch.as_tensor(rng.standard_normal((1, 3, d))), torch.as_tensor(rng.standard_normal((1, 3, d))))
    installed = np.array([7.0, -3.0])
    event = {"agent": 2, "hold_value": installed, "hold_delta": None, "hold_sign": 1.0, "steps": [(0, 1)]}
    self._reapply(state, event)
    assert np.allclose(state[0][0, 1].numpy() @ weights + bias, installed + [0, 1])     # moved with the agent
    event["steps"].append((1, 1))
    self._reapply(state, event)
    self._reapply(state, event)                                                           # re-applying does not stack
    assert np.allclose(state[0][0, 1].numpy() @ weights + bias, installed + [1, 1])
    assert event["held_whitened"] > 0
    offset_event = {"hold_value": installed, "hold_sign": -1.0, "steps": [(2, 0)]}
    assert np.allclose(held_target(offset_event), installed - [2, 0])                    # a fixed place comes closer
    assert np.allclose(held_target({"hold_value": np.array([90.0]), "hold_sign": 0.0, "steps": [(3, 3)]}), [90.0])


def test_oasis_departure_fires_when_the_home_oasis_leaves_the_view():
    import numpy as np

    from rlmt_repro.collection.intervene import oasis_departure_target
    from rlmt_repro.drink_sites import DrinkMemory

    drinks = DrinkMemory()
    assert oasis_departure_target(drinks, (5, 5), (5, 7), {(3, 5)}) == (None, None)       # no home yet
    drinks.drink(3, (5, 5), {(4, 5)})
    offset, distance = oasis_departure_target(drinks, (5, 5), (6, 7), {(3, 6)})           # foliage beside home
    assert offset.tolist() == [-2.0, -2.0] and distance == 4
    assert oasis_departure_target(drinks, (5, 5), (5, 6), {(3, 6)}) == (None, None)        # home still in view
    assert oasis_departure_target(drinks, (5, 7), (5, 8), {(3, 6)}) == (None, None)        # left earlier
    assert oasis_departure_target(drinks, (5, 5), (6, 7), {(9, 9)}) == (None, None)        # no foliage: not an oasis


def test_observation_patch_writes_the_own_row_and_keeps_the_true_rate():
    import numpy as np
    import pytest
    import torch

    from rlmt_repro.collection.intervene import patch_own_obs, patched_value

    obs = torch.zeros(180)
    obs[19] = 3                                    # own id column for 10 entity rows
    obs[21] = 7                                    # another agent in the first row
    obs[21 + 15] = 3                               # own row second
    obs[21 + 15 + 8], obs[21 + 15 + 7] = 64, 50
    patch_own_obs(obs, 3, "water", 12)
    assert obs[21 + 15 + 8] == 12 and obs[21 + 8] == 0 and obs[21 + 15 + 7] == 50
    with pytest.raises(ValueError, match="not agent"):
        patch_own_obs(obs, 4, "water", 12)
    obs[21 + 30] = 3                               # two rows claiming the agent
    with pytest.raises(ValueError, match="2 entity rows"):
        patch_own_obs(obs, 3, "water", 12)
    assert patched_value(60, 64, 12) == 8 and patched_value(90, 64, 95) == 100 and patched_value(1, 64, 12) == 0


def test_cross_need_pairs_join_the_two_requested_need_classes_in_the_direction_arms():
    import numpy as np

    from rlmt_repro.collection.intervene import pair_across_needs

    infos = {1: ("thirsty", np.array([0.0, 5.0])), 2: ("fed", np.array([0.0, -4.0])),
             3: ("thirsty", np.array([3.0, 0.0])), 4: ("fed", np.array([4.0, 1.0])), 5: ("thirsty", np.array([1.0, 1.0]))}
    arms = pair_across_needs(infos, arm_counts={"treated": 0, "orthogonal": 0, "placebo": 0})
    pairs = [p for v in arms.values() for p in v]
    assert all(infos[i][0] == "thirsty" and infos[j][0] == "fed" for i, j in pairs)

    hungry = {1: ("hungry", np.array([0.0, 5.0])), 2: ("fed", np.array([0.0, -4.0]))}
    assert pair_across_needs(hungry, needs=("hungry", "fed"))["treated"] == [(1, 2)]   # any two classes pair
    assert (1, 2) in arms["treated"] and (3, 4) in arms["placebo"]
    assert len({a for p in pairs for a in p}) == 2 * len(pairs)


def test_interchange_moves_only_what_the_readout_sees_or_everything_else():
    import numpy as np

    from rlmt_repro.collection.intervene import erase_projector, interchange_states

    rng = np.random.default_rng(5)
    d = 10
    mix = rng.normal(size=(d, d))
    cov = mix @ mix.T + np.eye(d)
    w = rng.normal(size=(d, 2))
    p = erase_projector(w, cov)
    a, b = rng.normal(size=d), rng.normal(size=d)
    sa, sb = interchange_states(a, b, p, "subspace")
    assert np.allclose(sa @ w, b @ w) and np.allclose(sb @ w, a @ w)          # the read-out values are exchanged
    coef = np.linalg.lstsq(cov @ w, sa - a, rcond=None)[0]
    assert np.allclose((cov @ w) @ coef, sa - a)                                # moved only within span(cov W)
    ca, cb = interchange_states(a, b, p, "complement")
    assert np.allclose(ca @ w, a @ w) and np.allclose(cb @ w, b @ w)          # read-out values stay
    assert np.allclose(sa + ca, a + b)                                          # the two modes split the swap


def test_apply_interchange_balances_modes_and_writes_both_tensors():
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import (ARMS, INTERCHANGE_MODES, NEEDS, InterventionRollout,
                                                  erase_projector)

    rng = np.random.default_rng(6)
    d, n = 8, 6                                                     # three pairs, one per interchange mode
    cov = np.eye(d)
    w_c, w_h = rng.normal(size=(d, 2)), rng.normal(size=(d, 2))
    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.cross_need, self.match_heading, self.balance_arms, self.slot = False, False, True, 1
    self.arm_counts = {k: {name: 0 for name, _, _ in ARMS} for k in NEEDS + ("cross",)}
    self.mode_counts = {mode: 0 for mode in INTERCHANGE_MODES}
    self.state_cov, self.state_cov_h, self.rng = cov, cov, rng
    self.readout, self.readout_h = (w_c, np.zeros(2), None), (w_h, np.zeros(2), None)
    self.interchange_projectors = {0: erase_projector(w_h, cov), 1: erase_projector(w_c, cov)}
    from rlmt_repro.collection.intervene import axes_projector
    assert np.allclose(axes_projector(cov @ w_c, w_c), erase_projector(w_c, cov))   # whitened axes = LEACE subspace
    dim_axes = rng.normal(size=(d, 2))
    p_dim = axes_projector(dim_axes, w_c)
    assert np.allclose(w_c.T @ p_dim, w_c.T)                                        # exchanges the read-out exactly
    state = (torch.as_tensor(rng.normal(size=(1, n, d))), torch.as_tensor(rng.normal(size=(1, n, d))))
    before = [t.clone() for t in state]
    offsets = ([0.0, 5.0], [0.0, -5.0], [5.0, 0.0], [-5.0, 0.0], [3.5, 3.5], [-3.5, -3.5])
    eligible = {i + 1: ("fed", np.array(v), 5, 30, (0, 1)) for i, v in enumerate(offsets)}
    events = self._apply_interchange(state, eligible)
    assert len(events) == 6 and {e["mode"] for e in events} == {"subspace", "complement", "random_subspace"}
    for e in events:
        a, donor = e["agent"], e["donor"]
        c_after = state[1][0, a - 1].numpy() @ w_c
        own_before, donor_before = before[1][0, a - 1].numpy() @ w_c, before[1][0, donor - 1].numpy() @ w_c
        if e["mode"] == "random_subspace":
            # the rank-matched control moves the state, and only incidentally what the read-out sees
            assert not np.allclose(state[1][0, a - 1].numpy(), before[1][0, a - 1].numpy())
            assert not np.allclose(c_after, donor_before)
        else:
            assert np.allclose(c_after, donor_before if e["mode"] == "subspace" else own_before)
        assert np.allclose(e["decoded_after"], c_after)


def test_the_rank_matched_control_moves_the_state_as_much_and_the_target_not_at_all():
    """The control the subspace mode is read against. A random read-out of the same rank will not do: its subspace is
    oblique, and in about a tenth of the draws it hands over as much of the target as the read-out's own axes."""
    import numpy as np

    from rlmt_repro.collection.intervene import (blind_projector, erase_projector, interchange_states,
                                                 random_projector)

    rng = np.random.default_rng(11)
    d = 64
    for cov in (np.eye(d), np.diag(rng.uniform(0.1, 4.0, d))):
        w = rng.normal(size=(d, 2))
        own = erase_projector(w, cov)
        delivered, blind, drawn, ratio = [], [], [], []
        for _ in range(100):
            a, b = rng.normal(size=d), rng.normal(size=d)
            gap = (b - a) @ w
            own_a, _ = interchange_states(a, b, own, "subspace")
            blind_a, _ = interchange_states(a, b, blind_projector(w, cov, rng), "random_subspace")
            drawn_a, _ = interchange_states(a, b, random_projector(2, cov, rng), "random_subspace")
            delivered.append(((own_a - a) @ w) / gap)
            blind.append(((blind_a - a) @ w) / gap)
            drawn.append(((drawn_a - a) @ w) / gap)
            ratio.append(np.linalg.norm(blind_a - a) / np.linalg.norm(own_a - a))
        assert np.allclose(delivered, 1.0)                           # the read-out's own axes: the whole value
        assert np.allclose(blind, 0.0, atol=1e-9)                    # the control: none of it, every draw
        assert np.abs(drawn).max() > 0.5                             # why a random read-out is not the control
        assert 0.5 < float(np.median(ratio)) < 2.0                   # and the control moves the state as much


def test_replay_columns_report_natural_displacements_and_prefix_agreement():
    import numpy as np

    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.replay, self.follow_steps = True, 3
    self._natural_track = {1: [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)], 2: [(5, 5), (5, 5), (6, 5), (7, 5)]}
    self._track = {1: [(0, 0), (0, 1), (1, 1)], 2: [(5, 5), (5, 6), (5, 7)]}
    row = self._replay_columns({"agent": 1, "donor": 2, "tick": 1})
    assert row["replay_prefix_ok"] == 1 and row["donor_replay_prefix_ok"] == 0     # donor differed at tick 1
    assert (row["cf_dr_1"], row["cf_dc_1"]) == (0, 1) and (row["cf_dr_3"], row["cf_dc_3"]) == (0, 3)
    assert (row["donor_cf_dr_2"], row["donor_cf_dc_2"]) == (2, 0) and row["donor_cf_dr_3"] == ""
    edit_row = self._replay_columns({"agent": 1, "donor": -1, "tick": 1})
    assert edit_row["donor_replay_prefix_ok"] == "" and edit_row["donor_cf_dr_1"] == ""


def test_obs_patch_events_rotate_the_arms_and_record_the_patch():
    import numpy as np

    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.patch_value = 10
    eligible = {aid: ("sated", np.array([0.0, 4.0]), 4, 30, (0, 1)) for aid in range(1, 7)}
    vitals = {aid: (100, 60 + aid, 80 + aid) for aid in range(1, 7)}
    events = self._obs_patch_events(eligible, vitals)
    assert [e["arm"] for e in events] == ["treated", "noop", "food"] * 2
    by_arm = {e["arm"]: e["patch"] for e in events[:3]}
    assert by_arm["treated"] == ("water", 81, 10) and by_arm["noop"] == ("water", 82, 82)
    assert by_arm["food"] == ("food", 63, 10)


def test_a_pre_step_edit_of_h_prev_feeds_every_gate_of_the_step():
    import torch

    from rlmt_repro.collection.intervene import BeforeHead

    torch.manual_seed(0)
    lstm = torch.nn.LSTM(4, 6)
    hook = BeforeHead(lstm)
    x = torch.randn(1, 3, 4)
    previous = (torch.randn(1, 3, 6), torch.randn(1, 3, 6))
    policy = lambda obs, state: lstm(obs, state)
    shift = torch.randn(6)
    untouched = previous[0].clone()

    def pre_edit(state):
        state[0][:, 1] += shift

    def edit(state):
        pass

    _, (h, c) = hook.call(policy, x, previous, edit, pre_edit)
    edited = (previous[0].clone(), previous[1].clone())
    edited[0][:, 1] += shift
    with torch.no_grad():
        _, (h_ref, c_ref) = lstm(x, edited)
    assert torch.allclose(h, h_ref, atol=1e-6) and torch.allclose(c, c_ref, atol=1e-6)
    assert torch.equal(previous[0], untouched)                                     # caller's state left untouched
    with torch.no_grad():
        _, (h_plain, _) = lstm(x, previous)
    assert not torch.allclose(h_plain[:, 1], h[:, 1]) and torch.allclose(h_plain[:, 0], h[:, 0], atol=1e-6)


def test_prev_h_and_c_scheme_installs_the_earlier_value_in_h_and_the_moved_value_in_c():
    from types import SimpleNamespace

    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout

    rng = np.random.default_rng(7)
    d = 10
    w_c, w_h = rng.normal(size=(d, 2)), rng.normal(size=(d, 2))
    cov = np.eye(d)
    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.readout, self.readout_h = (w_c, np.zeros(2), cov @ w_c), (w_h, np.zeros(2), cov @ w_h)
    self.state_cov = self.state_cov_h = cov
    self.state_chol = self.state_chol_h = np.eye(d)
    self.rng, self.edit_target, self.shift_cells, self.slot = np.random.default_rng(1), "position", 6.0, 1
    self._moves = {aid: (1, 0) for aid in range(1, 5)}
    gate = torch.full((1, 4, d), 0.5, dtype=torch.float64)
    self.before_head = SimpleNamespace(output_gate=gate,
                                       sync_h=lambda state, i: state[0].__setitem__((slice(None), i),
                                                                                    gate[:, i] * torch.tanh(state[1][:, i])))
    previous = (torch.as_tensor(rng.normal(size=(1, 4, d))), torch.as_tensor(rng.normal(size=(1, 4, d))))
    eligible = {aid: ("thirsty", np.array([0.0, 5.0]), 5, 30, (0, 1)) for aid in range(1, 5)}
    staged = self._stage_edit_prev(previous, eligible)
    state = (torch.as_tensor(rng.normal(size=(1, 4, d))), torch.as_tensor(rng.normal(size=(1, 4, d))))
    events = self._complete_edit_after(state, staged)
    treated = [e for e in events if e["arm"] == "treated"]
    assert treated and len(events) == 4
    for e in treated:
        aid = e["agent"]
        shift = e["own"] - e["injected"]
        h_prev = previous[0][0, aid - 1].numpy() @ w_h
        assert np.allclose(h_prev, np.asarray(e["decoded_h_before"]) + shift)            # h_{t-1}: shifted
        assert np.allclose(state[1][0, aid - 1].numpy() @ w_c, h_prev + [1, 0])          # c_t: shifted and moved
        assert np.allclose(state[0][0, aid - 1].numpy(), 0.5 * np.tanh(state[1][0, aid - 1].numpy()))  # h_t derived
    held = {**treated[0], "steps": [(1, 0), (2, 1)]}
    assert np.allclose(self._prev_target(held), held["hold_value"] + [1, 0])


def test_the_sham_arm_holds_the_agents_own_value_and_only_the_treated_arm_carries_a_false_one():
    """The control for the act of writing: eight random re-writes degrade the policy on their own, so a held placebo
    is not enough to say what the false information did."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import ROTATIONS, InterventionRollout

    rng = np.random.default_rng(5)
    d, n = 10, 40
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.readout, self.slot, self.state_cov = (weights, bias, None), 1, np.eye(d)
    self.state_chol, self.state_mean = np.eye(d), np.zeros(d)
    self.edit_target, self.rotation, self.shift_cells, self.level_value = "water_offset", ROTATIONS[180], 5.0, 90.0
    self.rng, self.sham_hold = rng, True
    self._context = {}
    self.before_head = SimpleNamespace(sync_h=lambda state, index: None)  # h is derived by the real hook
    state = (torch.as_tensor(rng.standard_normal((1, n, d))), torch.as_tensor(rng.standard_normal((1, n, d))))
    before = state[1].clone()
    eligible = {i + 1: ("thirsty", np.array([3.0, -2.0]), 4, 30, (0, 1)) for i in range(n)}
    events = self._apply_edit(state, eligible)
    arms = {e["arm"] for e in events}
    assert arms == {"treated", "placebo", "sham"}
    for e in events:
        aid = e["agent"]
        own = before[0, aid - 1].numpy() @ weights + bias
        after = state[1][0, aid - 1].numpy() @ weights + bias
        if e["arm"] == "sham":
            assert np.allclose(after, own, atol=1e-8)            # the value it already had, written back
            assert np.allclose(e["hold_value"], own)             # and held at that value, not at a false one
        elif e["arm"] == "treated":
            assert np.allclose(after, -own, atol=1e-8)           # rotated by 180 degrees
        else:
            assert np.allclose(e["hold_value"], after)           # held at the value its random step landed on


def test_a_home_offset_edit_may_target_a_trip_and_an_oasis_departure_still_needs_it():
    import pytest

    from rlmt_repro.collection.intervene import InterventionRollout

    checks = InterventionRollout.__init__
    assert checks is not None
    with pytest.raises(ValueError, match="oasis_departure, home_trip, pre_return, on_trip or trip_turn"):
        _validate(edit_target="home_offset", eligibility="nearest_water")
    with pytest.raises(ValueError, match="needs --edit-target home_offset"):
        _validate(edit_target="water_offset", eligibility="oasis_departure")
    _validate(edit_target="home_offset", eligibility="home_trip")          # the interchange on a home trip
    _validate(edit_target="home_offset", eligibility="pre_return")         # the main-water fade at the turn home
    _validate(edit_target="home_offset", eligibility="on_trip")            # the main-water fade on trips (22 Nov)
    _validate(edit_target="home_offset", eligibility="trip_turn")          # the fade before a trip's turn (22 Nov)
    import inspect
    src = inspect.getsource(InterventionRollout)
    assert ('eligibility not in ("oasis_departure", "home_trip", "pre_return", "on_trip",\n'
            '                                                                "trip_turn")') in src   # _validate mirrors it


def _validate(edit_target, eligibility):
    """The two rules as InterventionRollout applies them, without building a rollout."""
    if edit_target == "home_offset" and eligibility not in ("oasis_departure", "home_trip", "pre_return", "on_trip",
                                                            "trip_turn"):
        raise ValueError("--edit-target home_offset needs --eligibility oasis_departure, home_trip, pre_return, "
                         "on_trip or trip_turn")
    if eligibility == "oasis_departure" and edit_target != "home_offset":
        raise ValueError("--eligibility oasis_departure needs --edit-target home_offset")


def test_the_run_writes_every_episode_as_it_finishes_and_keeps_no_rows(tmp_path):
    """A long interchange run carries about 700 columns per row; holding them all to the end ran a job out of
    memory, so each episode is written and dropped."""
    import csv

    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.eligibility = "nearest_water"   # read by run() and _row() (on_trip adds trip_start, 22 Nov)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.follow_steps, self.replay, self.debug = 2, False, False
    self.experiment = "edit"
    out = tmp_path / "rows.csv"
    on_disk = []

    def episode(ep):
        with open(out) as fh:                      # what the file holds before this episode is written
            on_disk.append(len(list(csv.DictReader(fh))))
        return [{"episode": ep, "agent": a} for a in (1, 2)]

    self._intervene_episode = episode
    self.run(3, str(out))
    assert on_disk == [0, 2, 4]                    # every earlier episode is already flushed
    with open(out) as fh:
        rows = list(csv.DictReader(fh))
    assert [r["episode"] for r in rows] == ["0", "0", "1", "1", "2", "2"]
    assert rows[0]["dr_2"] == "" and "cf_dr_2" in rows[0]


def test_a_continuation_runs_only_the_remaining_episodes(tmp_path):
    """A shard stopped by the time limit is completed by a second job over the episodes it did not reach (same
    seeds: every episode reseeds from collection_seed and its index); a start outside the design is refused."""
    import csv

    import pytest

    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.eligibility = "nearest_water"   # read by run() and _row() (on_trip adds trip_start, 22 Nov)
    self.fade_hold, self.max_whitened, self.max_path_collinearity = None, 10.0, None
    self.state_cov = self.state_mean = None
    self.require_approach, self.approach_margin, self.max_distance = False, 0.5, None
    self.follow_steps, self.replay, self.debug, self.experiment = 2, False, False, "edit"
    started = []
    self._intervene_episode = lambda ep: started.append(ep) or [{"episode": ep, "agent": 1}]
    out = tmp_path / "rest.csv"
    self.run(5, str(out), first_episode=3)
    assert started == [3, 4]
    with open(out) as fh:
        assert [r["episode"] for r in csv.DictReader(fh)] == ["3", "4"]
    for bad in (5, -1):
        with pytest.raises(SystemExit, match="first-episode"):
            self.run(5, str(tmp_path / f"bad{bad}.csv"), first_episode=bad)


def test_every_held_arm_is_re_installed_as_a_value_and_not_repeated_as_a_step():
    """Repeating the random step re-applied the whole dose at every held step; with a per-step gain near 0.6 that is
    a geometric series, and on m64 the held placebo took 14.5 standard deviations over 8 steps against the treated
    arm's 4.5. Every arm now re-installs the value it put in, which costs only what the recurrence decayed."""
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout

    rng = np.random.default_rng(7)
    d = 16
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.readout, self.slot, self.state_cov = (weights, bias, None), 1, np.eye(d)
    self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None)})
    installed = np.array([4.0, -3.0])

    def run(event):
        state = (torch.zeros(1, 1, d, dtype=torch.float64), torch.as_tensor(rng.standard_normal((1, 1, d))))
        decoded = []
        for _ in range(8):
            state[1][0, 0] *= 0.6                                # the recurrence pulls the state back
            self._reapply(state, event)
            decoded.append(state[1][0, 0].numpy() @ weights + bias)
            event["steps"].append((0, 0))
        return np.array(decoded), event["held_whitened"]

    value, value_dose = run({"agent": 1, "hold_value": installed, "hold_delta": np.full(d, 0.3), "hold_sign": 0.0,
                             "steps": []})
    step, step_dose = run({"agent": 1, "hold_value": None, "hold_delta": np.full(d, 0.3), "hold_sign": 0.0,
                           "steps": []})
    assert np.allclose(value, installed)                          # a value install lands on the value, every step
    assert not np.allclose(step[-1], step[0])                     # repeating a step does not settle anywhere
    assert step_dose > 8 * 0.3 * np.sqrt(d) * 0.99                # and pays its full length at every one of them


def test_a_foliage_experiment_watches_foliage_memory_and_vetoes_on_visible_foliage():
    """The cross-resource test: the same machinery pointed at the remembered foliage, so that editing one resource's
    location can be scored against eating as well as drinking."""
    import numpy as np

    from rlmt_repro.collection.intervene import (EDIT_TARGETS, HOLD_MOVEMENT_SIGN, TARGET_RESOURCE,
                                                 InterventionRollout, need_class)

    assert EDIT_TARGETS["foliage_offset"] == "nearest_foliage"
    assert TARGET_RESOURCE["foliage_offset"] == "foliage" and TARGET_RESOURCE["water_offset"] == "water"
    assert HOLD_MOVEMENT_SIGN["foliage_offset"] == -1.0            # an offset to a fixed place shrinks as it walks

    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.resource, self.eligibility = "foliage", "nearest_foliage"
    self.needs, self.min_age, self.min_distance = ("hungry", "fed"), 8, 3
    self.low_level, self.high_level = 40, 70
    self.water_cells = [(10, 10)]                                   # water right next to the agent
    self.foliage_cells = {(30, 30)}
    hungry = (100, 20, 90)
    assert need_class(hungry, 40, 70) == "hungry"
    seen_foliage = {(30, 30): 5}

    got = self._eligible(1, {}, (10, 11), hungry, 40, (0, 1), seen_foliage)
    assert got is not None and got[0] == "hungry"                   # visible water does not veto a foliage design
    assert np.allclose(got[1], [20.0, 19.0])
    self.foliage_cells = {(10, 12)}
    assert self._eligible(1, {}, (10, 11), hungry, 40, (0, 1), {(10, 12): 5}) is None   # visible foliage does
    self.foliage_cells = {(30, 30)}
    assert self._eligible(1, {}, (10, 11), (100, 90, 90), 40, (0, 1), seen_foliage)[0] == "fed"
    assert self._eligible(1, {}, (10, 11), (100, 50, 50), 40, (0, 1), seen_foliage) is None


def test_the_row_records_eating_next_to_drinking():
    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.eligibility = "nearest_water"   # read by run() and _row() (on_trip adds trip_start, 22 Nov)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.experiment, self.edit_target, self.follow_steps = "edit", "foliage_offset", 2
    self.edit_scheme, self.freeze_actions, self.resource = "after_step", False, "foliage"
    self.run_name, self.ckp, self.replay = "pilot_x_s1", 1, False
    self._natural_track, self._track, self._natural_decoded = {}, {}, {}
    event = {"agent": 1, "donor": -1, "arm": "treated", "need": "hungry", "own": (1.0, 2.0),
             "injected": (-1.0, -2.0), "distance": 4, "edit_norm": 0.5, "tick": 3, "steps": [(0, 1), (1, 1)],
             "drank": False, "ate": True}
    row = self._row(event, 0)
    assert row["ate"] == 1 and row["drank"] == 0 and row["resource"] == "foliage" and row["need"] == "hungry"
    assert row["water_gain_1"] == "" and row["food_gain_2"] == ""   # not logged by the follow loop here
    row = self._row({**event, "drank": True, "water_gain": [0.0, 10.0], "food_gain": [5.0, 0.0]}, 0)
    assert (row["water_gain_1"], row["water_gain_2"], row["food_gain_1"], row["food_gain_2"]) == (0.0, 10.0, 5.0, 0.0)


def test_the_edit_placebo_stays_on_the_manifold_and_carries_nothing_about_the_target():
    """A random direction in all 64 dimensions is matched in length and in nothing else: on Structured Big it sent
    agents away from their own remembered water (-0.75 of a cosine) where the treated rotation left them approaching
    it (+0.22). The placebo now moves the same whitened distance inside a rank-matched subspace of the read-out's
    complement."""
    import numpy as np

    from rlmt_repro.collection.intervene import mahalanobis, random_edit, subspace_edit

    rng = np.random.default_rng(12)
    d = 64
    cov = np.diag(rng.uniform(0.2, 3.0, d))
    chol = np.linalg.cholesky(cov)
    weights = rng.normal(size=(d, 2))
    delta = chol @ rng.normal(size=d)
    ranks, seen = [], []
    for _ in range(40):
        placebo = subspace_edit(delta, weights, cov, rng, chol)
        assert abs(mahalanobis(placebo, cov) - mahalanobis(delta, cov)) < 1e-6   # same dose
        assert np.allclose(placebo @ weights, 0.0, atol=1e-8)                    # and no target information
        scatter = random_edit(delta, cov, rng, chol)
        ranks.append(np.linalg.norm(placebo))
        seen.append(abs(float((scatter @ weights)[0])))
    assert max(seen) > 1e-6            # the old placebo does move the read-out, by an uncontrolled amount
    assert min(ranks) > 0


def test_the_natural_read_out_trace_is_one_array_per_tick_and_reaches_the_row():
    """The dict-of-tuples form cost tens of megabytes an episode on m96 and an interchange run with --replay was
    killed for memory after five hours."""
    import numpy as np

    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.eligibility = "nearest_water"   # read by run() and _row() (on_trip adds trip_start, 22 Nov)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.experiment, self.edit_target, self.follow_steps = "edit", "water_offset", 2
    self.edit_scheme, self.freeze_actions, self.resource = "after_step", False, "water"
    self.run_name, self.ckp, self.replay = "pilot_x_s1", 1, True
    self._natural_track, self._track = {}, {}
    trace = np.full((4, 2), np.nan, dtype=np.float32)
    trace[0] = (1.5, -2.5)                                   # agent 1 at this tick
    self._natural_decoded = {4: trace, 5: np.full((4, 2), np.nan, dtype=np.float32)}
    event = {"agent": 1, "donor": -1, "arm": "treated", "need": "thirsty", "own": (1.0, 2.0),
             "injected": (-1.0, -2.0), "distance": 4, "edit_norm": 0.5, "tick": 3, "steps": [(0, 1), (1, 1)],
             "drank": False, "ate": False}
    row = self._row(event, 0)
    assert (row["nat_decoded_1_dr"], row["nat_decoded_1_dc"]) == (1.5, -2.5)
    assert (row["nat_decoded_2_dr"], row["nat_decoded_2_dc"]) == ("", "")     # NaN means the agent was not alive
    assert trace.nbytes == 32                                                 # float32, two per agent


def test_fade_arms_remove_a_graded_share_of_the_value_and_the_blind_arm_removes_none():
    """Necessity of the *content* by dose-response: every arm writes along the same axes with the same machinery and
    differs only in alpha, so nothing has to be equated across subspaces. Nothing is erased - alpha = 1 installs the
    average state's value, one fixed vector for every agent - which is why the scramble arm exists."""
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import FADE_ALPHAS, InterventionRollout

    rng = np.random.default_rng(21)
    d, n = 24, 60
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold = None
    self.max_whitened = 10.0
    self.max_path_collinearity = None
    self.state_cov = getattr(self, 'state_cov', None)
    self.state_mean = getattr(self, 'state_mean', None)
    self.require_approach, self.approach_margin = False, 0.5
    self.max_distance = None
    self.readout, self.slot = (weights, bias, None), 1
    self.state_cov, self.state_chol = np.eye(d), np.eye(d)
    self.state_mean = rng.standard_normal(d)
    self.edit_target, self.rng = "water_offset", rng
    self._context = {}
    self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None)})
    state = (torch.as_tensor(rng.standard_normal((1, n, d))), torch.as_tensor(rng.standard_normal((1, n, d))))
    before = state[1].clone()
    eligible = {i + 1: ("thirsty", np.array([3.0, -2.0]), 4, 30, (0, 1)) for i in range(n)}
    events = self._apply_fade(state, eligible)
    mean_value = self.state_mean @ weights + bias

    # water_offset is an offset to a place, so the scramble arm is offered alongside the graded ones
    assert {e["arm"] for e in events} == {f"fade_{int(100 * a):03d}" for a in FADE_ALPHAS} | {"blind", "scramble"}
    for e in events:
        aid = e["agent"]
        decoded = before[0, aid - 1].numpy() @ weights + bias
        after = state[1][0, aid - 1].numpy() @ weights + bias
        if e["arm"] == "blind":
            assert np.allclose(after, decoded, atol=1e-8)          # the reference removes nothing
            assert e["hold_value"] is None
        elif e["arm"] == "scramble":
            # the agent's own remembered distance, pointed somewhere unrelated: magnitude kept, direction gone
            assert np.isclose(np.linalg.norm(after), np.linalg.norm(decoded), atol=1e-6)
            assert not np.isnan(e["scramble_angle"])
        else:
            alpha = int(e["arm"].split("_")[1]) / 100
            assert np.allclose(after, (1 - alpha) * decoded + alpha * mean_value, atol=1e-8)
    dose = lambda arm: float(np.mean([e["edit_whitened"] for e in events if e["arm"] == arm]))
    assert dose("fade_000") < 1e-8                                  # alpha 0 writes nothing
    assert dose("fade_100") > dose("fade_050") > dose("fade_025")   # and the dose grows with alpha
    assert 0.5 < dose("blind") / dose("fade_100") < 2.0             # the reference is a comparable write
    assert np.isnan([e["scramble_angle"] for e in events if e["arm"] == "blind"][0])   # only the scramble has one


def test_an_h_edit_is_steered_and_dosed_in_h_geometry():
    """Until 2026-09-18 --edit-state h took the read-out and the covariance of c, so the axes, the whitened dose and
    the placebo all came from the wrong tensor."""
    import numpy as np
    import pytest

    from rlmt_repro.collection.intervene import edit_geometry

    d = 12
    w_c, w_h = np.ones((d, 2)), np.full((d, 2), 3.0)
    stats_c, stats_h = (np.eye(d), np.zeros(d)), (np.diag(np.full(d, 4.0)), np.ones(d))
    readout, stats = edit_geometry((w_c, np.zeros(2), w_c), stats_c, (w_h, np.zeros(2), w_h), stats_h)
    assert np.allclose(readout[0], w_h) and np.allclose(stats[0], stats_h[0])
    with pytest.raises(ValueError, match="--edit-state h needs --readout-h"):
        edit_geometry((w_c, np.zeros(2), w_c), stats_c, None, None)


def test_natural_apex_is_the_last_farthest_tick_before_the_home_returns_to_view():
    """The trigger for the pre-return design. It has to be the LAST tick at the maximum, so an agent that lingers
    at its farthest point is timed relative to when it leaves, not when it arrives."""
    from rlmt_repro.collection.intervene import natural_apex

    home = (0, 0)
    # out to (0,5), linger there three ticks, then walk back into view of home
    track = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 5), (0, 5), (0, 4), (0, 3), (0, 2), (0, 1)]
    assert natural_apex(track, home) == 7                      # the last of the three ticks at distance 5

    # never leaves sight of home -> not a trip
    assert natural_apex([(0, 0), (0, 1), (0, 1), (0, 0)], home) is None
    # leaves and never comes back into view -> not a return
    assert natural_apex([(0, 0), (0, 2), (0, 4), (0, 6), (0, 8)], home) is None
    # no home known yet
    assert natural_apex(track, None) is None


def test_pre_return_requires_replay():
    """The apex comes from the unintervened run, so without --replay there is nothing to trigger on."""
    import pytest

    from rlmt_repro.collection.intervene import ELIGIBILITY

    assert "pre_return" in ELIGIBILITY
    import inspect
    from rlmt_repro.collection.intervene import InterventionRollout
    src = inspect.getsource(InterventionRollout.__init__)
    assert 'eligibility == "pre_return" and not replay' in src
    assert "trip_turn" in ELIGIBILITY
    assert "--eligibility trip_turn needs --replay" in src
    assert "--eligibility trip_turn follows trips from the main water: it needs a water target" in src
    assert "--eligibility trip_turn fixes its event from the trip" in src


def test_a_relative_fade_hold_writes_nothing_at_alpha_zero_and_follows_the_current_read_out_otherwise():
    """Pinned holds made alpha = 0 an override of the network's own updates. Relative holds re-remove alpha of what
    the read-out says now: alpha = 0 is a no-op, alpha = 1 lands on the mean value, scramble rotates the current
    value by the event's angle, and blind leaves the read-out where it is with a fresh write each step."""
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout

    rng = np.random.default_rng(3)
    d = 16
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold = "relative"
    self.max_whitened = 10.0
    self.readout, self.slot, self.state_cov = (weights, bias, None), 1, np.eye(d)
    self.state_mean, self.state_chol, self.rng = np.zeros(d), None, np.random.default_rng(0)
    self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None)})

    def step(arm, angle=float("nan")):
        start = rng.standard_normal(d)
        state = (torch.zeros(1, 1, d, dtype=torch.float64), torch.tensor(start.reshape(1, 1, d)))   # a copy
        event = {"agent": 1, "arm": arm, "fade_arm": arm, "scramble_angle": angle, "hold_value": None,
                 "hold_delta": None, "hold_sign": -1.0, "steps": [(0, 0)]}
        self._reapply(state, event)
        return start @ weights + bias, state[1][0, 0].numpy() @ weights + bias, state[1][0, 0].numpy() - start

    before, after, delta = step("fade_000")
    assert np.allclose(delta, 0.0)                                         # alpha = 0 is untouched
    before, after, _ = step("fade_100")
    assert np.allclose(after, 0.0, atol=1e-9)                              # alpha = 1 lands on the mean state's value
    before, after, _ = step("fade_050")
    assert np.allclose(after, 0.5 * before, atol=1e-9)
    before, after, _ = step("scramble", angle=np.pi / 2)
    assert np.allclose(after, before @ np.array([[0.0, 1.0], [-1.0, 0.0]]), atol=1e-9)
    before, after, d1 = step("blind")
    _, _, d2 = step("blind")
    assert np.allclose(after, before, atol=1e-9) and np.linalg.norm(d1) > 0 and not np.allclose(d1, d2)


def test_a_held_fade_must_say_how_it_is_held():
    import pytest

    from rlmt_repro.collection.intervene import parse_args
    args = parse_args(["--experiment", "fade", "--hold-steps", "16", "--fade-hold", "relative", "--run-id", "r",
                       "--ckp", "1", "--config-path", "c", "--runs-dir", "d", "--out-csv", "o", "--episodes", "1",
                       "--edit-target", "water_offset", "--eligibility", "nearest_water", "--maps-dir", "m",
                       "--device", "cpu", "--collection-seed", "1"])
    assert args.fade_hold == "relative"
    with pytest.raises(SystemExit):
        parse_args(["--experiment", "fade", "--fade-hold", "sideways"])


def test_the_path_trace_is_eligible_on_walking_agents_with_no_resource_veto():
    """past_offset_8 is where the agent stood 8 steps ago: eligible once it has got at least --min-distance away,
    whatever is in view, since the path is not a resource."""
    from collections import deque

    import numpy as np

    from rlmt_repro.collection.intervene import EDIT_TARGETS, ROTATABLE, InterventionRollout

    assert EDIT_TARGETS["past_offset_8"] == "past_offset_8" and "past_offset_8" in ROTATABLE
    self = object.__new__(InterventionRollout)
    self.fade_hold = "relative"
    self.max_path_collinearity, self.require_approach, self.approach_margin = None, False, 0.5
    self.max_distance = None
    self.resource, self.eligibility = None, "walking"
    self.needs, self.min_age, self.min_distance = ("thirsty", "hungry", "fed"), 8, 4
    self.low_level, self.high_level = 40, 70
    self.water_cells, self.foliage_cells = [(10, 16)], set()           # water in view does not matter here
    fed = (100, 90, 90)
    walked = deque([(10, c) for c in range(5, 17)], maxlen=17)         # east one cell per step, now at (10, 16)
    got = self._eligible(1, {}, (10, 16), fed, 40, (0, 1), None, walked)
    assert got is not None and np.allclose(got[1], [0.0, -8.0]) and got[2] == 8
    stood = deque([(10, 16)] * 12, maxlen=17)
    assert self._eligible(1, {}, (10, 16), fed, 40, (0, 1), None, stood) is None   # no trace below --min-distance
    young = deque([(10, c) for c in range(12, 17)], maxlen=17)
    assert self._eligible(1, {}, (10, 16), fed, 40, (0, 1), None, young) is None  # fewer than 8 steps of path


def test_the_path_trace_takes_only_a_relative_fade_on_walking_agents():
    import pytest

    from rlmt_repro.collection.intervene import check_path_target

    def make(**kw):
        args = dict(experiment="fade", edit_target="past_offset_8", eligibility="walking", fade_hold="relative",
                    require_approach=False, max_path_collinearity=None)
        args.update(kw)
        return check_path_target(**args)

    make()
    make(edit_target="water_offset", eligibility="nearest_water", fade_hold=None, experiment="edit")
    with pytest.raises(ValueError, match="go together"):
        make(eligibility="nearest_water")
    with pytest.raises(ValueError, match="go together"):
        make(edit_target="water_offset")
    with pytest.raises(ValueError, match="relative or shadow only"):
        make(fade_hold="pinned")
    with pytest.raises(ValueError, match="do not apply to the path trace"):
        make(require_approach=True)


def test_lstm_step_reproduces_the_module():
    import torch

    from rlmt_repro.collection.intervene import lstm_step

    torch.manual_seed(0)
    lstm = torch.nn.LSTM(7, 5)
    x, h, c = torch.randn(3, 7), torch.randn(3, 5), torch.randn(3, 5)
    _, (h_ref, c_ref) = lstm(x[None], (h[None], c[None]))
    h_new, c_new = lstm_step(lstm, x, h, c)
    assert torch.allclose(h_new, h_ref[0], atol=1e-6) and torch.allclose(c_new, c_ref[0], atol=1e-6)


def test_a_shadow_fade_holds_a_level_relative_to_the_unedited_state():
    """Shadow holds do not compound: each step the read-out is set to (1 - alpha) of what an unedited copy of the
    state reads now plus alpha of the mean value; scramble rotates the shadow's value by the fixed angle; blind keeps a
    fixed displacement in the read-out's complement relative to the shadow; alpha = 0 must track its shadow."""
    import numpy as np
    import pytest
    import torch

    from rlmt_repro.collection.intervene import SHADOW_TOLERANCE, InterventionRollout, blind_offset, lstm_step

    torch.manual_seed(1)
    d, n_in = 6, 4
    lstm = torch.nn.LSTM(n_in, d).double()
    rng = np.random.default_rng(3)
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold, self.max_whitened = "shadow", 10.0
    self.readout, self.slot, self.state_cov = (weights, bias, None), 1, np.eye(d)
    self.state_mean, self.state_chol, self.rng = np.zeros(d), None, np.random.default_rng(0)
    x = torch.randn(1, n_in, dtype=torch.float64)
    self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None), "lstm": lstm,
                                      "last_x": x})

    def run(arm, cell, angle=float("nan"), blind=None):
        h0, c0 = torch.randn(1, d, dtype=torch.float64), torch.randn(1, d, dtype=torch.float64)
        event = {"agent": 1, "arm": arm, "fade_arm": arm, "scramble_angle": angle, "shadow": (h0, c0),
                 "blind": blind, "hold_value": None, "hold_delta": None, "steps": [(0, 0)]}
        with torch.no_grad():
            _, c_s = lstm_step(lstm, x, h0, c0)
        shadow = c_s.reshape(-1).numpy()
        if cell is None:
            cell = shadow.copy()
        state = (torch.zeros(1, 1, d, dtype=torch.float64), torch.tensor(cell.reshape(1, 1, d)))
        self._reapply(state, event)
        after = state[1][0, 0].numpy()
        return shadow, after, event

    shadow, after, event = run("fade_000", None)
    assert np.allclose(after, shadow) and len(event["shadow_decoded"]) == 1
    _, _, drifted = run("fade_000", np.zeros(d))          # recorded on the event, the run goes on (2026-10-07)
    assert drifted["shadow_gap_max"] > SHADOW_TOLERANCE and drifted["shadow_gap_step"] == 1
    # rounding on a large unit is not drift: the gap is relative to the unit's size (B seed 2 reaches |c| = 889)
    big = rng.standard_normal(d)
    big[0] = 800.0
    def run_big(cell_offset):
        h0, c0 = torch.randn(1, d, dtype=torch.float64), torch.tensor(big.reshape(1, d))
        event = {"agent": 1, "arm": "fade_000", "fade_arm": "fade_000", "scramble_angle": float("nan"),
                 "shadow": (h0, c0), "blind": None, "hold_value": None, "hold_delta": None, "steps": [(0, 0)]}
        with torch.no_grad():
            _, c_s = lstm_step(lstm, x, h0, c0)
        cell = c_s.reshape(-1).numpy().copy()
        cell[np.argmax(np.abs(cell))] += cell_offset
        state = (torch.zeros(1, 1, d, dtype=torch.float64), torch.tensor(cell.reshape(1, 1, d)))
        self._reapply(state, event)
        return event["shadow_gap_max"]
    with torch.no_grad():
        big_next = lstm_step(lstm, x, torch.zeros(1, d, dtype=torch.float64), torch.tensor(big.reshape(1, d)))[1]
    assert float(big_next.abs().max()) > 100              # the large unit survives the step, so the case is tested
    assert run_big(2e-3) <= SHADOW_TOLERANCE              # about 1e-5 of a large unit: rounding, not flagged
    assert run_big(5.0) > SHADOW_TOLERANCE                # a few per cent of it: a real mismatch is flagged
    shadow, after, _ = run("fade_050", rng.standard_normal(d))
    assert np.allclose(after @ weights, 0.5 * (shadow @ weights), atol=1e-9)        # a level, not (1 - a) of now
    shadow, after, _ = run("scramble", rng.standard_normal(d), angle=np.pi / 2)
    assert np.allclose(after @ weights, (shadow @ weights) @ np.array([[0.0, 1.0], [-1.0, 0.0]]), atol=1e-9)
    offset, projector = blind_offset(np.ones(d), weights, np.eye(d), np.random.default_rng(5))
    assert np.allclose(weights.T @ projector, 0.0, atol=1e-9)
    cell = rng.standard_normal(d)
    shadow, after, _ = run("blind", cell, blind=(offset, projector))
    assert np.allclose(after @ weights, shadow @ weights, atol=1e-9)                  # the read-out stays on the shadow
    assert np.linalg.norm(projector @ (after - shadow - offset)) < 0.5 * np.linalg.norm(projector @ (cell - shadow - offset))


def test_a_held_body_ladder_keeps_its_level_change_against_the_shadow():
    """Body events were never re-applied before 2026-10-06 (the hold list left out "body"). Held, a dose arm sets the
    read-out to the shadow's level plus the change delivered at the event, on h or c; marginal holds its drawn level;
    blind keeps the read-out on the shadow; sigma = 0 writes nothing and must track its shadow."""
    import numpy as np
    import pytest
    import torch

    from rlmt_repro.collection.intervene import SHADOW_TOLERANCE, InterventionRollout, blind_offset, lstm_step

    torch.manual_seed(2)
    d, n_in = 6, 4
    lstm = torch.nn.LSTM(n_in, d).double()
    rng = np.random.default_rng(4)
    weights, bias = rng.standard_normal((d, 1)), np.zeros(1)
    x = torch.randn(1, n_in, dtype=torch.float64)
    for slot in (0, 1):
        self = object.__new__(InterventionRollout)
        self.fade_hold, self.max_whitened, self.experiment = "shadow", 10.0, "body"
        self.readout, self.slot, self.state_cov = (weights, bias, None), slot, np.eye(d)
        self.state_mean, self.state_chol, self.rng = np.zeros(d), None, np.random.default_rng(0)
        self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None), "lstm": lstm,
                                          "last_x": x})

        def run(arm, cell, change=np.zeros(1), target=None, blind=None):
            h0, c0 = torch.randn(1, d, dtype=torch.float64), torch.randn(1, d, dtype=torch.float64)
            event = {"agent": 1, "arm": arm, "body_arm": arm, "body_change": change, "body_target": target,
                     "shadow": (h0, c0), "blind": blind, "hold_value": None, "hold_delta": None, "steps": [(0, 0)]}
            with torch.no_grad():
                shadow = lstm_step(lstm, x, h0, c0)[slot].reshape(-1).numpy()
            if cell is None:
                cell = shadow.copy()
            state = [torch.zeros(1, 1, d, dtype=torch.float64), torch.zeros(1, 1, d, dtype=torch.float64)]
            state[slot] = torch.tensor(cell.reshape(1, 1, d))
            self._reapply(state, event)
            return shadow, state[slot][0, 0].numpy(), event

        shadow, after, event = run("sigma_0", None)
        assert np.allclose(after, shadow) and len(event["shadow_decoded"]) == 1
        _, _, drifted = run("sigma_0", np.zeros(d))
        assert drifted["shadow_gap_max"] > SHADOW_TOLERANCE
        shadow, after, _ = run("sigma_1p2", rng.standard_normal(d), change=np.array([-3.0]))
        assert np.allclose(after @ weights, shadow @ weights - 3.0, atol=1e-9)    # a change, not a fixed level
        shadow, after, _ = run("marginal", rng.standard_normal(d), target=np.array([7.0]))
        assert np.allclose(after @ weights, 7.0, atol=1e-9)
        offset, projector = blind_offset(np.ones(d), weights, np.eye(d), np.random.default_rng(5))
        shadow, after, _ = run("blind", rng.standard_normal(d), blind=(offset, projector))
        assert np.allclose(after @ weights, shadow @ weights, atol=1e-9)


def test_a_held_body_ladder_needs_the_shadow_hold():
    import pytest

    from rlmt_repro.collection.intervene import check_hold

    check_hold("body", 16, "shadow", "h")
    check_hold("body", 16, "shadow", "c")
    check_hold("body", 0, None, "h")
    with pytest.raises(ValueError, match="required"):
        check_hold("body", 16, None, "h")
    with pytest.raises(ValueError, match="use --fade-hold shadow"):
        check_hold("body", 16, "relative", "c")
    with pytest.raises(ValueError, match="use --edit-state c"):
        check_hold("fade", 16, "shadow", "h")


def test_fade_skips_an_event_for_every_arm_when_any_arm_would_exceed_the_cap():
    """The worst write any arm could need - alpha = 1, or scramble at 180 degrees - is checked before the arm is
    drawn, so a large value removes the event from every arm alike instead of crashing the run."""
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout

    d = 8
    rng = np.random.default_rng(0)
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold, self.max_whitened, self.edit_target, self.skipped_events = "shadow", 3.0, "water_offset", 0
    self.readout, self.slot, self.state_cov = (weights, bias, None), 1, np.eye(d)
    self.state_mean, self.state_chol, self.rng = np.zeros(d), None, np.random.default_rng(0)
    self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None)})
    small, large = 0.05 * rng.standard_normal(d), 20.0 * rng.standard_normal(d)
    for cell, expected in ((small, 1), (large, 0)):
        state = (torch.zeros(1, 1, d, dtype=torch.float64), torch.tensor(cell.reshape(1, 1, d)))
        events = self._apply_fade(state, {1: ("thirsty", np.array([3.0, 0.0]), 3, 20, (0, 1))})
        assert len(events) == expected
    assert self.skipped_events == 1


def test_a_held_fade_step_past_the_cap_ends_the_hold_and_is_logged():
    import numpy as np
    import torch

    from rlmt_repro.collection.intervene import InterventionRollout

    d = 6
    rng = np.random.default_rng(1)
    weights, bias = rng.standard_normal((d, 2)), np.zeros(2)
    self = object.__new__(InterventionRollout)
    self.fade_hold, self.max_whitened = "relative", 0.5
    self.readout, self.slot, self.state_cov = (weights, bias, None), 1, np.eye(d)
    self.state_mean, self.state_chol, self.rng = np.zeros(d), None, np.random.default_rng(0)
    self.before_head = type("H", (), {"sync_h": staticmethod(lambda state, index: None)})
    cell = 5.0 * rng.standard_normal(d)
    state = (torch.zeros(1, 1, d, dtype=torch.float64), torch.tensor(cell.reshape(1, 1, d)))
    event = {"agent": 1, "arm": "fade_100", "fade_arm": "fade_100", "scramble_angle": float("nan"),
             "hold_value": None, "hold_delta": None, "steps": [(0, 0), (0, 1)]}
    self._reapply(state, event)
    assert event["hold_ended_at"] == 2 and np.allclose(state[1][0, 0].numpy(), cell)   # nothing was written


def test_the_worst_scramble_dose_is_found_at_any_angle_in_an_anisotropic_metric():
    """With a covariance that makes one read-out direction expensive, a 90-degree rotation can cost more than 180."""
    import numpy as np

    from rlmt_repro.collection.intervene import InterventionRollout, mahalanobis, min_norm_edit

    weights, bias = np.eye(2), np.zeros(2)
    cov = np.diag([1.0, 0.01])                          # moving the second coordinate is ten times dearer
    self = object.__new__(InterventionRollout)
    self.readout, self.state_cov, self.edit_target = (weights, bias, None), cov, "water_offset"
    cell = np.array([3.0, 0.0])
    worst = self._fade_worst_dose(cell, cell, np.zeros(2))
    at_180 = mahalanobis(min_norm_edit(cell, weights, bias, -cell, None), cov)
    assert worst > at_180 * 1.5


def test_the_shadow_gap_log_records_every_check_before_the_guard_stops(tmp_path):
    import numpy as np
    import pytest

    from rlmt_repro.collection.intervene import InterventionRollout

    self = object.__new__(InterventionRollout)
    self.shadow_gap_log = str(tmp_path / "gaps.csv")
    open(self.shadow_gap_log, "w").write("header\n")
    event = {"episode": 7, "agent": 2, "steps": [(0, 0), (0, 1)]}
    shadow = np.array([0.5, 800.0, -2.0])
    self._check_shadow_gap(shadow, shadow + np.array([0.0, 1e-3, 0.0]), "fade_000", event)
    self._check_shadow_gap(shadow, shadow + np.array([2e-3, 0.0, 0.0]), "fade_000", event)
    assert event["shadow_gap_max"] > 1e-3 and event["shadow_gap_step"] == 2      # recorded, no stop
    lines = open(self.shadow_gap_log).read().splitlines()
    assert len(lines) == 3 and lines[1].startswith("7,2,2,fade_000,") and lines[2].split(",")[5] == "0"


def _life(moves, start, tiles, drink_at):
    """Positions and (health, food, water) per age: water falls by 1 a step and rises by 10 at the ages in drink_at."""
    import numpy as np

    traj, water = [start], [50]
    for age, (dr, dc) in enumerate(moves, 1):
        traj.append((traj[-1][0] + dr, traj[-1][1] + dc))
        water.append(water[-1] + 10 if age in drink_at else water[-1] - 1)
    return [tuple(p) for p in traj], [(100, 100, w) for w in water]


def test_on_trip_is_open_until_the_agent_drinks_elsewhere_or_sees_the_main_water_again():
    import numpy as np

    from rlmt_repro.collection.intervene import open_trip_start

    tiles = np.full((20, 20), 2)
    tiles[2, 2] = tiles[12, 8] = 1                                    # the main water and another
    out = [(1, 0)] * 7                                                # (3, 2) -> (10, 2)
    traj, vit = _life([(0, 0)] + out, (3, 2), tiles, {1})             # drinks at the main water, then leaves
    assert open_trip_start(traj[:4], vit[:4], tiles) is None          # 2 tiles away: no trip found yet
    start, home = open_trip_start(traj, vit, tiles)
    assert home == (2, 2) and start == 1                              # last age with the main water in view
    over = [(0, 1)] * 6 + [(1, 0)]                                    # to (11, 8), next to the other water
    traj2, vit2 = _life([(0, 0)] + out + over + [(0, 0), (-1, 0)], (3, 2), tiles, {1, 16})
    assert open_trip_start(traj2[:16], vit2[:16], tiles) is not None
    assert open_trip_start(traj2[:17], vit2[:17], tiles) is None      # drank at the other water: the trip ended
    assert open_trip_start(traj2, vit2, tiles) is None                # and does not reopen out there
    back = [(-1, 0)] * 6                                              # (10, 2) -> (4, 2), then (3, 2): in view
    traj3, vit3 = _life([(0, 0)] + out + back + [(-1, 0)], (3, 2), tiles, {1})
    assert open_trip_start(traj3, vit3, tiles) is None                # back in view: returned


def test_on_trip_on_the_life_so_far_equals_the_trips_found_in_hindsight():
    import numpy as np

    from rlmt_repro.collection.intervene import TRIP_MIN_DISTANCE, open_trip_start
    from rlmt_repro.drink_sites import DrinkMemory
    from rlmt_repro.probing.behaviour import excursions

    rng = np.random.default_rng(1)
    tiles = np.full((30, 30), 2)
    for r, c in ((3, 3), (3, 20), (15, 10), (25, 25), (24, 4)):
        tiles[r, c] = 1
    water = {(int(r), int(c)) for r, c in np.argwhere(tiles == 1)}
    checked, answers, outcomes = 0, set(), set()
    for life in range(12):
        pos, traj, vit, level = (3, 4), [(3, 4)], [(100, 100, 50)], 50
        for age in range(1, 400):
            step = [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)][rng.integers(5) if rng.random() < 0.4 else life % 4]
            if rng.random() < 0.5:
                step = [(0, 1), (0, -1), (1, 0), (-1, 0)][rng.integers(4)]
            new = (min(29, max(0, pos[0] + step[0])), min(29, max(0, pos[1] + step[1])))
            near_before = any(abs(pos[0] - r) + abs(pos[1] - c) == 1 for r, c in water)   # drinks from 4 neighbours
            level = level + 10 if near_before and rng.random() < 0.7 else level - 1
            pos = new
            traj.append(pos)
            vit.append((100, 100, level))
        trips, _ = excursions(np.array(traj), np.array(vit), tiles, TRIP_MIN_DISTANCE, 1, 10 ** 9)
        outcomes |= {t["outcome"] for t in trips}
        memory, levels = DrinkMemory(), [v[2] for v in vit]
        for u in range(1, len(traj)):
            if levels[u] > levels[u - 1]:
                memory.drink(u, traj[u - 1], water)
            home = memory.home()
            if home is None or max(abs(traj[u][0] - home[0][0]), abs(traj[u][1] - home[0][1])) < TRIP_MIN_DISTANCE:
                continue
            hindsight = any(t["start"] <= u and (u < t["end"] or (t["outcome"] == "ended" and u <= t["end"]))
                            for t in trips)
            assert (open_trip_start(traj[:u + 1], vit[:u + 1], tiles) is not None) == hindsight, (life, u)
            checked += 1
            answers.add(hindsight)
    assert checked > 500 and answers == {True, False} and {"returned", "drank_elsewhere"} <= outcomes


def _trip_tiles():
    import numpy as np

    tiles = np.full((40, 40), 2)
    tiles[2, 2] = tiles[30, 30] = 1                                   # the main water and another, far away
    return tiles


def test_trip_turn_fires_lead_steps_before_the_turn_of_a_returned_trip_found_by_excursions():
    import numpy as np

    from rlmt_repro.collection.intervene import TRIP_MIN_DISTANCE, trip_turn_choice
    from rlmt_repro.probing.behaviour import excursions

    tiles = _trip_tiles()
    out, back = [(1, 0)] * 15, [(-1, 0)] * 15                         # (3, 2) -> (18, 2) -> (3, 2): back in view
    traj, vit = _life([(0, 0)] + out + back, (3, 2), tiles, {1})
    trips, _ = excursions(np.array(traj), np.array(vit), tiles, TRIP_MIN_DISTANCE, 1, 10 ** 9)
    assert [t["outcome"] for t in trips] == ["returned"]
    rng = np.random.default_rng(0)
    age, trip = trip_turn_choice(traj, vit, tiles, 12, lambda a: True, rng)
    assert trip["apex"] == 16 and age == 4 and trip["start"] == 1   # the turn is excursions' apex; 4 > start 1
    assert (trip["home_row"], trip["home_col"]) == (2, 2)
    assert trip_turn_choice(traj, vit, tiles, 15, lambda a: True, rng) is None      # 16 - 15 = 1: the trip's start
    assert trip_turn_choice(traj, vit, tiles, 12, lambda a: a != 4, rng) is None    # the step admits no event
    away, vit_away = _life([(0, 0)] + out, (3, 2), tiles, {1})                     # never comes back: no turn
    assert trip_turn_choice(away, vit_away, tiles, 4, lambda a: True, rng) is None


def test_trip_turn_never_draws_a_trip_whose_main_water_changed_on_the_way_out():
    """A drink at another water ends a trip from its start (behaviour.excursions, 22 Nov): two visits beside the way
    out make that water the main water, so there is no trip from the first one, only a later trip from the second."""
    import numpy as np

    from rlmt_repro.collection.intervene import trip_turn_choice

    tiles = _trip_tiles()
    tiles[5, 1] = 1                                                   # beside (5, 2), 3 tiles from the main water
    moves = ([(0, 0), (1, 0), (1, 0), (0, 0), (-1, 0), (0, 0), (0, 0), (1, 0), (0, 0)]   # two visits at (5, 1)
             + [(1, 0)] * 13 + [(-1, 0)] * 15)                        # (5, 2) -> (18, 2) -> (3, 2)
    traj, vit = _life(moves, (3, 2), tiles, {1, 4, 9})
    assert traj[3] == traj[8] == (5, 2) and traj[22] == (18, 2) and traj[-1] == (3, 2)
    assert trip_turn_choice(traj, vit, tiles, 12, lambda a: True, np.random.default_rng(0)) is None
    age, trip = trip_turn_choice(traj, vit, tiles, 8, lambda a: True, np.random.default_rng(0))
    assert (trip["home_row"], trip["home_col"], trip["start"], trip["apex"], age) == (5, 1, 10, 22, 14)
    traj, vit = _life(moves, (3, 2), tiles, {1})                      # the same way without the two drinks
    age, trip = trip_turn_choice(traj, vit, tiles, 12, lambda a: True, np.random.default_rng(0))
    assert (trip["home_row"], trip["home_col"], trip["start"], age) == (2, 2, 1, trip["apex"] - 12)


def test_trip_turn_draws_each_qualifying_trip_and_only_those():
    import numpy as np

    from rlmt_repro.collection.intervene import TRIP_MIN_DISTANCE, trip_turn_choice
    from rlmt_repro.probing.behaviour import excursions

    tiles = _trip_tiles()
    leg = [(1, 0)] * 14 + [(-1, 0)] * 14 + [(0, 0)]                   # out to 14 tiles and back, a pause
    short = [(1, 0)] * 6 + [(-1, 0)] * 6 + [(0, 0)]                   # out to 7: its turn is too close to its start
    traj, vit = _life([(0, 0)] + leg + short + leg + leg, (3, 2), tiles, {1})
    trips, _ = excursions(np.array(traj), np.array(vit), tiles, TRIP_MIN_DISTANCE, 1, 10 ** 9)
    assert [t["outcome"] for t in trips] == ["returned"] * 4
    drawn = {trip_turn_choice(traj, vit, tiles, 12, lambda a: True, np.random.default_rng(k))[1]["start"]
             for k in range(60)}
    assert drawn == {t["start"] for t in trips if t["apex"] - t["start"] > 12} and len(drawn) == 3
