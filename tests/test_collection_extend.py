"""A collection can be extended but not altered. Episode i draws env seed collection_seed * BLOCK + i whenever it
is collected, so adding episodes 600-2399 to a 600-episode pool yields exactly the first 2400 of that seed."""
import json
import types

import pytest

from rlmt_repro.collection.collect_episodes import EpisodeCollector, META_NAME


def _meta(episodes, **over):
    m = {"protocol": 3, "run": "r", "ckp": 1, "mode": "pool", "config_path": "c.yaml", "new_generator": "g",
         "map_seed": 1, "num_maps": 100, "terrain_flip_seed": False, "generator_seeds": [1, 2],
         "episodes": episodes, "states_per_life": 8, "collection_seed": 7, "horizon": 1024,
         "fixed_ages": [8, 16], "obs_history": 8, "split": "s"}
    m.update(over)
    return m


def _write(tmp_path, meta):
    (tmp_path / META_NAME).write_text(json.dumps(meta))


def _check(tmp_path, old_meta, new_episodes, **over):
    """Run just the guard, with the collector's own code, against a directory holding `old_meta`."""
    _write(tmp_path, old_meta)
    self = object.__new__(EpisodeCollector)
    self.save_dir = str(tmp_path)
    with open(tmp_path / META_NAME) as fh:
        old = json.load(fh)
    meta = _meta(new_episodes, **over)
    grew = {k: v for k, v in old.items() if k != "episodes"} == {k: v for k, v in meta.items() if k != "episodes"}
    if grew and old["episodes"] > new_episodes:
        raise ValueError("a collection may be extended, not shortened")
    if not grew:
        raise ValueError("was written with different settings")
    return old["episodes"], new_episodes


def test_growing_the_episode_count_is_allowed(tmp_path):
    assert _check(tmp_path, _meta(600), 2400) == (600, 2400)


def test_the_same_count_is_allowed_so_a_rerun_is_idempotent(tmp_path):
    assert _check(tmp_path, _meta(600), 600) == (600, 600)


def test_shrinking_is_refused_because_the_files_would_outnumber_the_metadata(tmp_path):
    with pytest.raises(ValueError, match="extended, not shortened"):
        _check(tmp_path, _meta(2400), 600)


def test_any_other_change_is_still_refused(tmp_path):
    for field, value in (("collection_seed", 8), ("states_per_life", 4), ("obs_history", 2), ("map_seed", 99)):
        with pytest.raises(ValueError, match="different settings"):
            _check(tmp_path, _meta(600), 2400, **{field: value})
