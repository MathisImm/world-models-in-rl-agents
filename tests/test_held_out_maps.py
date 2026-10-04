"""Probe and intervention maps must never be training maps. Every collection runs in "pool" mode; there the original
generator, which seeds maps by index alone, is switched to its flipped seeds (-1 ... -num_maps), and the seeded
generators are moved by the data_gen offset. Training uses neither, so the two sets cannot meet."""
import pytest


def _config(config_path, mode):
    from rlmt_repro.collection.collect import resolve_map_seed
    from rlmt_repro.collection.collect_episodes import EpisodeCollector
    self = object.__new__(EpisodeCollector)
    self.config_path, self.maps_path, self.debug, self.map_gen = config_path, "maps/x", False, ""
    self.map_seed, self.mode = resolve_map_seed(config_path, None), mode
    return self._load_config()["env"]


@pytest.mark.parametrize("config_path", ["configs/mt2/table1/mt2_t1_orig_easy_h64_s1.yaml",
                                         "configs/mt2/table1/mt2_t1_orig_hard_s1.yaml"])
def test_the_original_generator_probes_on_its_flipped_maps(config_path):
    env = _config(config_path, "pool")
    assert env["new_generator"] == "original" and env["terrain_flip_seed"] is True and env["map_seed"] == 0


def test_a_seeded_generator_probes_past_its_training_seeds():
    env = _config("configs/mt2/sweep64/mt2_s64_unstr_tiles0032_s1.yaml", "pool")
    assert env["data_gen"] is True and env["terrain_flip_seed"] is False
    first_probe = env["map_seed"] + 1 + 500000                      # AdaptedMapGenerator.generate_map with data_gen
    last_train = env["map_seed"] + env["num_maps"]
    assert first_probe > last_train
