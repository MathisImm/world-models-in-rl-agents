import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pufferlib") is None or importlib.util.find_spec("nmmo") is None,
    reason="NMMO/PufferLib dependencies are not installed",
)


def test_masked_gae_stops_at_lives_and_agent_slots():
    import numpy as np

    from rlmt_repro.training.reinforcement_learning.clean_pufferl import masked_gae, transition_valid

    # Slot 0: a0 a1 a2(terminated) a3(new life) a4 | slot 1: b0 b1(truncated) b2(first step after reset)
    slots = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    dones = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=float)
    truncateds = np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=float)
    rewards = np.array([0, 1, -1, 5, 2, 0, 3, 9], dtype=float)
    values = np.array([0, 0, 0, 0, 0, 0, 10, 0], dtype=float)
    idxs = list(range(8))

    valid = transition_valid(idxs, slots, dones, truncateds)
    assert valid.tolist() == [True, True, False, True, False, True, False]
    adv = masked_gae(idxs, valid, rewards, values, dones, gamma=1.0, gae_lambda=1.0)
    # a1->a2 ends the life (no bootstrap); b0->b1 is truncated (bootstrapped with V(b1) = 10)
    assert adv.tolist() == [0.0, -1.0, 0.0, 2.0, 0.0, 13.0, 0.0]


@pytest.mark.parametrize("layers", [1, 2])
def test_recompute_with_resets_matches_step_by_step_rollout(layers):
    import torch
    from torch import nn

    from pufferlib.frameworks.cleanrl import sample_logits
    from rlmt_repro.training.reinforcement_learning.clean_pufferl import recompute_with_resets

    torch.manual_seed(0)

    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.dec, self.val = nn.Linear(3, 4), nn.Linear(5, 2), nn.Linear(5, 1)

        def encode_observations(self, x):
            return self.enc(x), None

        def decode_actions(self, h, lookup):
            return self.dec(h), self.val(h)

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy, self.recurrent = Base(), nn.LSTM(4, 5, num_layers=layers)

    class Agent(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = Wrapper()

    agent = Agent()
    rows, steps = 2, 6
    obs = torch.randn(rows, steps, 3)
    actions = torch.randint(0, 2, (rows, steps))
    starts = torch.zeros(rows, steps, dtype=torch.bool)
    starts[:, 0] = True
    starts[0, 3] = True  # slot 0 begins a new life at step 3

    # Rollout: one step at a time, state zeroed at life starts; record the state before every step.
    h = torch.zeros(layers, rows, 5)
    c = torch.zeros(layers, rows, 5)
    stored_h = torch.zeros(rows, steps, layers, 5)
    stored_c = torch.zeros(rows, steps, layers, 5)
    rollout_logprob = torch.zeros(rows, steps)
    with torch.no_grad():
        for t in range(steps):
            keep = (~starts[:, t]).float().view(1, rows, 1)
            h, c = h * keep, c * keep
            stored_h[:, t], stored_c[:, t] = h.transpose(0, 1), c.transpose(0, 1)
            enc, _ = agent.policy.policy.encode_observations(obs[:, t])
            out, (h, c) = agent.policy.recurrent(enc.unsqueeze(0), (h, c))
            logits, _ = agent.policy.policy.decode_actions(out[0], None)
            _, rollout_logprob[:, t], _ = sample_logits(logits, action=actions[:, t])

    # Whole sequence, and two segments of three steps that start from the stored state.
    with torch.no_grad():
        full, _, _ = recompute_with_resets(agent, obs, actions, stored_h, stored_c, starts)
        assert torch.allclose(full.view(rows, steps), rollout_logprob, atol=1e-6)
        for s in (slice(0, 3), slice(3, 6)):
            seg, _, _ = recompute_with_resets(agent, obs[:, s], actions[:, s], stored_h[:, s], stored_c[:, s], starts[:, s])
            assert torch.allclose(seg.view(rows, 3), rollout_logprob[:, s], atol=1e-6)


def test_a_memoryless_agent_is_every_step_a_life_start():
    """train.memoryless marks every step as a start: the update then recomputes each step from the zero state, so the
    log-probability of a step cannot depend on anything earlier in the sequence."""
    import torch
    from torch import nn

    from rlmt_repro.training.reinforcement_learning.clean_pufferl import recompute_with_resets

    torch.manual_seed(1)

    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.dec, self.val = nn.Linear(3, 4), nn.Linear(5, 2), nn.Linear(5, 1)

        def encode_observations(self, x):
            return self.enc(x), None

        def decode_actions(self, h, lookup):
            return self.dec(h), self.val(h)

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy, self.recurrent = Base(), nn.LSTM(4, 5)

    class Agent(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = Wrapper()

    agent = Agent()
    rows, steps = 2, 5
    obs, actions = torch.randn(rows, steps, 3), torch.randint(0, 2, (rows, steps))
    zeros = torch.zeros(rows, steps, 1, 5)
    every = torch.ones(rows, steps, dtype=torch.bool)
    with torch.no_grad():
        full, _, _ = recompute_with_resets(agent, obs, actions, zeros, zeros, every)
        changed = obs.clone()
        changed[:, :3] = torch.randn(rows, 3, 3)                       # rewrite the past, keep the last two steps
        again, _, _ = recompute_with_resets(agent, changed, actions, zeros, zeros, every)
    full, again = full.view(rows, steps), again.view(rows, steps)
    assert torch.allclose(full[:, 3:], again[:, 3:], atol=1e-6)        # no memory of the rewritten steps
    assert not torch.allclose(full[:, :3], again[:, :3])
