"""An agent that homes by the edited position walks along -shift; a placebo does not."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "fictive_displacement.py"
_spec = importlib.util.spec_from_file_location("fictive_displacement", _path)
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)


def _events(rng, n, follows_shift, arms=("treated", "placebo")):
    angle = rng.uniform(0, 2 * np.pi, n)
    own = np.rint(np.stack([8 * np.sin(angle), 8 * np.cos(angle)], 1))
    shift_angle = rng.uniform(0, 2 * np.pi, n)
    shift = 6 * np.stack([np.cos(shift_angle), np.sin(shift_angle)], 1)
    arm = np.array(arms)[np.arange(n) % len(arms)]
    goal = np.where((arm == "treated")[:, None] & follows_shift, own - shift, own)
    step = np.rint(4 * goal / np.linalg.norm(goal, axis=1, keepdims=True))
    step = np.where((arm == "placebo")[:, None], step + rng.normal(0, 3, (n, 2)), step)  # a held placebo wanders
    return pd.DataFrame({"experiment": "edit", "edit_target": "position", "run": "pilot_x_s1", "episode": np.arange(n) // 5,
                         "arm": arm, "need": "thirsty", "own_dr": own[:, 0], "own_dc": own[:, 1],
                         "injected_dr": own[:, 0] - shift[:, 0], "injected_dc": own[:, 1] - shift[:, 1],
                         "dr_4": step[:, 0], "dc_4": step[:, 1]})


def _rows(frame):
    rows = pd.DataFrame(fd.summarise(frame, [4], np.random.default_rng(1)))
    return rows[(rows.need == "all") & (rows.home_distance == "all")]


def test_following_the_shift_shows_along_minus_shift_and_ignoring_it_does_not():
    rng = np.random.default_rng(0)
    got = _rows(_events(rng, 4000, True)).set_index("metric")
    assert got.loc["along_shift", "ci_low"] > 0.5
    assert got.loc["closer_fictive", "difference"] > 0
    got = _rows(_events(rng, 4000, False)).set_index("metric")
    assert got.loc["along_shift", "ci_low"] < 0 < got.loc["along_shift", "ci_high"]


def test_a_sham_arm_separates_the_false_information_from_the_damage_a_held_placebo_does():
    """Both arms are re-written every held step, but only the placebo's direction is random: it wanders away from
    home, which inflates treated - placebo on the distance metrics while along_shift stays honest."""
    rng = np.random.default_rng(2)
    rows = _rows(_events(rng, 6000, True, arms=("treated", "placebo", "sham")))
    assert set(zip(rows.arm, rows.reference)) == {("treated", "placebo"), ("treated", "sham"), ("placebo", "sham")}
    along = rows[rows.metric == "along_shift"].set_index(["arm", "reference"])
    assert along.loc[("treated", "placebo"), "ci_low"] > 0.5
    assert along.loc[("treated", "sham"), "ci_low"] > 0.5                      # the same effect against the sham
    assert along.loc[("placebo", "sham"), "ci_low"] < 0 < along.loc[("placebo", "sham"), "ci_high"]
    home = rows[rows.metric == "closer_home"].set_index(["arm", "reference"])
    assert home.loc[("placebo", "sham"), "ci_high"] < 0                        # the damage the held placebo does
    assert (home.loc[("treated", "placebo"), "difference"]
            > home.loc[("treated", "sham"), "difference"])                     # which inflates treated - placebo


def test_fade_logs_what_it_installed_not_what_the_agent_had():
    """move_toward_injected is projected on the logged `injected`. Writing the agent's own offset there made it an
    alias for move_toward_own - harmless for the alpha ladder, where fade scales the agent's own value and the two
    are collinear by construction, but wrong for the scramble arm, which installs a rotation."""
    import inspect
    import re

    from rlmt_repro.collection import intervene

    src = inspect.getsource(intervene.InterventionRollout._apply_fade)
    # the event must carry the installed target, not the agent's own offset
    assert re.search(r'"injected":\s*installed', src), "fade must log the installed value"
    assert re.search(r'installed\s*=\s*offset if target is None else', src), "blind installs nothing in the read-out"
    assert '"injected": offset' not in src, "the old aliasing is back"
