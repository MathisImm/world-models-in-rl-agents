"""The encoder hooks fire on every forward pass. Only the rollout in collect.py clears them; intervene.py and
dynamics.py never touch them, so an unbounded buffer here is a memory leak that grows with the whole run."""
import types
from collections import deque

import torch
from torch import nn

from rlmt_repro.collection.collect import ActivationCollector


def _collector():
    """An ActivationCollector with only what the hooks need - building a real one wants an environment."""
    c = object.__new__(ActivationCollector)
    inner = types.SimpleNamespace(tile_encoder=nn.Linear(4, 3), proj_fc=nn.Linear(4, 2))
    c.policy = types.SimpleNamespace(policy=types.SimpleNamespace(policy=inner))
    # __init__ sets these as bounded deques; mirrored here because building a real collector wants an environment
    c.tile_outputs, c.proj_outputs = deque(maxlen=1), deque(maxlen=1)
    c._register_hooks()
    return c, inner


def test_the_hooks_keep_one_output_however_many_passes_run():
    c, inner = _collector()
    for _ in range(1000):
        inner.tile_encoder(torch.zeros(2, 4))
        inner.proj_fc(torch.zeros(2, 4))
    assert len(c.tile_outputs) == 1 and len(c.proj_outputs) == 1


def test_the_kept_output_is_the_most_recent_one():
    c, inner = _collector()
    inner.proj_fc(torch.zeros(2, 4))
    last = inner.proj_fc(torch.ones(2, 4))
    assert torch.allclose(c.proj_outputs[-1], last.detach())


def test_clearing_leaves_the_bound_in_place():
    """collect.py clears between ticks and then reads '[-1] if the buffer is non-empty', so both must still work."""
    c, inner = _collector()
    c.proj_outputs.clear()
    assert not c.proj_outputs
    for _ in range(50):
        inner.proj_fc(torch.zeros(2, 4))
    assert len(c.proj_outputs) == 1
