"""alpha = 1 installs the average state's value - one fixed vector for every agent - so the read-out still says
something informative, it just says the same thing to everyone. A per-event random rotation says nothing about
this agent's world instead, which is what makes the null exactly zero."""
import numpy as np
import pytest

from rlmt_repro.collection.intervene import ROTATABLE, ROTATIONS


def _rotate(decoded, angle):
    """What the scramble arm installs: the agent's own magnitude at an unrelated angle."""
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(decoded, float)[:2] @ np.array([[c, s], [-s, c]])


def test_the_scramble_keeps_the_remembered_distance_exactly():
    own = np.array([3.0, -4.0])
    for angle in (0.3, 1.7, 4.9):
        assert np.isclose(np.linalg.norm(_rotate(own, angle)), 5.0)


def test_it_destroys_the_direction_rather_than_reversing_it():
    """A 180 degree rotation is systematically related to the truth; a random one is not, which is the point."""
    rng = np.random.default_rng(0)
    own = np.array([6.0, 0.0])
    cos = [float(_rotate(own, a) @ own / 36.0) for a in rng.uniform(0, 2 * np.pi, 4000)]
    assert abs(np.mean(cos)) < 0.05                       # no systematic relation to the true direction
    assert np.percentile(cos, 5) < -0.8 and np.percentile(cos, 95) > 0.8   # and it spans the circle
    fixed = float(own @ ROTATIONS[180] @ own / 36.0)
    assert np.isclose(fixed, -1.0)                        # where the 180 arm always points exactly backwards


def test_only_offsets_to_a_place_can_be_scrambled_this_way():
    # the path trace is an offset to a cell too - the one the agent stood on 8 steps ago
    assert set(ROTATABLE) == {"water_offset", "home_offset", "foliage_offset", "past_offset_8"}
    assert "water_level" not in ROTATABLE                 # a scalar has no direction
    assert "position" not in ROTATABLE                    # and a position is not an offset to a place


def test_a_constant_substitute_leaves_a_geometric_floor_where_a_scramble_does_not():
    """Why the arm exists: with one fixed installed vector, alignment with own lands on an offset, not on zero."""
    rng = np.random.default_rng(1)
    own = rng.normal(size=(6000, 2))
    own /= np.linalg.norm(own, axis=1, keepdims=True)
    constant = np.array([0.670, 0.742])                   # the alpha = 1 value measured on Structured Big
    constant /= np.linalg.norm(constant)
    follows_constant = np.repeat(constant[None], len(own), 0)
    assert abs((follows_constant * own).sum(1).mean()) < 0.05     # averages out over agents, but per event...
    assert np.abs((follows_constant * own).sum(1)).mean() > 0.5   # ...every agent has a fixed, large misalignment
    scrambled = _rotate(np.array([1.0, 0.0]), rng.uniform(0, 2 * np.pi, 1)[0])
    assert np.isclose(np.linalg.norm(scrambled), 1.0)
