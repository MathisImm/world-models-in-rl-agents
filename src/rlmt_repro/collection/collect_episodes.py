"""Collect one file per episode for the probes of the rerun programme.

Per episode, on the run's pool of probe maps (disjoint from the RL training maps; split into train, validation and
test by map id afterwards with assign_split):
  * meta: run, checkpoint, split, episode index and environment seed, map id and generator seed, horizon
  * tiles: the generated map (material index per tile, int16)
  * per agent life:
      - trajectory: (row, col) at spawn (index 0) and after every step alive (index = age), int16
      - vitals: (health, food, water) at spawn and after every step alive (index = age), int16
      - actions: the action heads chosen at every age before the last (index = age; it led to age + 1), int16
      - death_tick (None when alive at the end of the episode) and censored flag, for held-out survival
      - sampled: m states at uniformly sampled ages (reservoir sampling over the life), each with age, row, col,
        observation, the last K observations (oldest first, zero-padded before spawn), tile observation, encoded
        observation, encoded tiles, hidden and cell state; the three observations are int16 (since 2026-10-05,
        exact: every value is checked; earlier pools hold int64)
      - final: the same record for the last step alive
      - fixed: the same record at every fixed age (steps since spawn) the agent reached, so agents can be
        compared at the same time since spawn regardless of how long they survived

  * depletion_events: (tick, row, col, 1 depleted / 0 available again) for every change of a tile's depletion state,
    so the resource state of any tile at any tick can be reconstructed

The environment seed of episode i is collection_seed * 1,000,000 + i. The map of an episode is the first draw of
the seeded environment RNG and is checked against the map file, so every episode knows its map, and an interrupted
collection resumes exactly by skipping episode files that already exist.
"""
import argparse
import hashlib
import json
import os
from collections import deque

import numpy as np
import torch
from nmmo.lib import seeding

from ..training.adapted_map_generator import INDEX_SEEDED_GENERATORS, SEEDED_GENERATORS
from .collect import ActivationCollector, resolve_map_seed

EPISODE_SEED_BLOCK = 1_000_000
PROTOCOL = "episodes-v3"
META_NAME = "collection_meta_episodes_v3.json"
SPLIT_FRACTIONS = (("train", 0.70), ("validation", 0.15), ("test", 0.15))


def assign_split(split_seed, map_seed, map_id, fractions=SPLIT_FRACTIONS):
    """Map-grouped split: a map always lands in the same split for a given split seed (SHA-256 of the three ids).

    Map-grouped re-splits only change split_seed; no episode or map is shared between splits.
    """
    if abs(sum(f for _, f in fractions) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    digest = hashlib.sha256(f"{split_seed}:{map_seed}:{map_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2 ** 64
    edge = 0.0
    for name, fraction in fractions:
        edge += fraction
        if u < edge:
            return name
    return fractions[-1][0]  # u within float rounding of 1


class Reservoir:
    """Uniform random sample of at most m steps from a stream of unknown length (Vitter's algorithm R)."""

    def __init__(self, m, rng):
        if m < 1:
            raise ValueError(f"states per life must be >= 1, got {m}")
        self.m = m
        self.rng = rng
        self.seen = 0
        self.items = []

    def slot(self):
        """Register one more step; return the index it should be stored at, or None if it is not sampled."""
        self.seen += 1
        if len(self.items) < self.m:
            self.items.append(None)
            return len(self.items) - 1
        j = int(self.rng.integers(self.seen))
        return j if j < self.m else None


def _record(tick, row, col, step, idx, tile_number, history_len):
    obs, enc_obs, enc_tiles, h, c, history = step
    window = torch.zeros(history_len, obs.shape[1], dtype=obs.dtype)
    window[history_len - len(history):] = history[:, idx]
    return {
        "age": tick, "row": row, "col": col,
        "obs": obs[idx].clone(), "obs_history": window, "tile_obs": obs[idx, -tile_number:].clone(),
        "enc_obs": enc_obs[idx].clone(), "enc_tiles": enc_tiles[idx].clone(),
        "h": h[:, idx].clone(), "c": c[:, idx].clone(),
    }


OBS_FIELDS = ("obs", "obs_history", "tile_obs")   # integer observations, stored as int16 since 2026-10-05


def exact_int16(t, name):
    """t as int16, raising unless every value is an integer inside the int16 range: storage must not change a value.
    Observations are counts, ids, levels and ticks (0 to 2,048 on every pool checked); int64 storage made them 77-96 %
    of a pool's size."""
    if t.dtype.is_floating_point and not torch.equal(t, torch.round(t)):
        raise ValueError(f"{name}: non-integer values cannot be stored as int16")
    info = torch.iinfo(torch.int16)
    if t.numel() and (int(t.min()) < info.min or int(t.max()) > info.max):
        raise ValueError(f"{name}: values {int(t.min())}..{int(t.max())} outside the int16 range")
    return t.to(torch.int16)


def _stack(records):
    """Stack a list of records (sorted by age) into one dict of tensors; None when the list is empty."""
    if not records:
        return None
    records = sorted(records, key=lambda r: r["age"])
    out = {k: torch.tensor([r[k] for r in records], dtype=torch.int32) for k in ("age", "row", "col")}
    for k in ("obs", "obs_history", "tile_obs", "enc_obs", "enc_tiles"):
        out[k] = torch.stack([r[k] for r in records])
    for k in OBS_FIELDS:
        out[k] = exact_int16(out[k], k)
    for k in ("h", "c"):
        out[k] = torch.stack([r[k] for r in records], dim=1)  # (layers, n, hidden)
    return out


class EpisodeCollector(ActivationCollector):
    def __init__(self, states_per_life, collection_seed, fixed_ages, obs_history, **kwargs):
        if kwargs.get("mode") != "pool":
            raise ValueError("episode collection runs on the probe map pool (mode='pool')")
        super().__init__(collect_tile_survival=False, **kwargs)
        if collection_seed < 0:
            raise ValueError(f"collection seed must be >= 0, got {collection_seed}")
        self.states_per_life = states_per_life
        self.collection_seed = collection_seed
        if not fixed_ages or min(fixed_ages) < 1 or max(fixed_ages) > self.horizon:
            raise ValueError(f"fixed ages must lie in [1, {self.horizon}], got {fixed_ages}")
        self.fixed_ages = sorted(set(fixed_ages))
        if obs_history < 1:
            raise ValueError(f"observation history must be >= 1 step, got {obs_history}")
        self.obs_history = obs_history

    def _map_id(self, env_seed):
        rng, _ = seeding.np_random(env_seed)
        return int(rng.integers(self.config["env"]["num_maps"])) + 1

    def _check_map(self, map_id):
        cfg = self.env.env.env.config
        path = os.path.join(cfg.PATH_CWD, cfg.PATH_MAPS, cfg.PATH_MAP_SUFFIX.format(map_id))
        if not np.array_equal(np.load(path), np.asarray(self.realm.map.repr)):
            raise RuntimeError(f"episode map does not match {path}: the map id derived from the seed is wrong")

    def _generator_seed(self, map_id):
        """Seed the map generator used for map file map<map_id> (AdaptedMapGenerator.generate_map, AdaptedTerrain)."""
        env = self.config["env"]
        flip = bool(env["terrain_flip_seed"])
        if env["new_generator"] in SEEDED_GENERATORS:
            return map_id + env["map_seed"] + 500000 * bool(env["data_gen"]) + 500000 * flip
        if env["new_generator"] in INDEX_SEEDED_GENERATORS:
            return -map_id if flip else map_id
        raise ValueError(f"unknown seeding for generator {env['new_generator']!r}")

    def _vitals(self, aid):
        resources = self.realm.players[aid].resources
        return int(resources.health.val), int(resources.food.val), int(resources.water.val)

    def _depleted(self):
        """Positions of the tiles whose resource is depleted now (the map keeps them in its update list)."""
        return {tuple(int(v) for v in t.pos) for t in self.realm.map.update_list if t.depleted}

    def _write_protocol_meta(self, n_episodes):
        env = self.config["env"]
        meta = {
            "protocol": PROTOCOL, "run": self.run_name, "ckp": self.ckp, "mode": self.mode,
            "config_path": str(self.config_path), "new_generator": env["new_generator"],
            "map_seed": env["map_seed"], "num_maps": env["num_maps"], "terrain_flip_seed": bool(env["terrain_flip_seed"]),
            "generator_seeds": [self._generator_seed(1), self._generator_seed(env["num_maps"])],
            "episodes": n_episodes, "states_per_life": self.states_per_life,
            "collection_seed": self.collection_seed, "horizon": self.horizon, "fixed_ages": self.fixed_ages,
            "obs_history": self.obs_history,
            "obs_dtype": "int16",
            "split": "assign_split(split_seed, map_seed, map_id): train/validation/test 70/15/15",
        }
        path = os.path.join(self.save_dir, META_NAME)
        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
            # A collection may be *extended*: the loop above skips episodes that already exist, and episode i draws
            # env seed collection_seed * EPISODE_SEED_BLOCK + i whenever it is collected, so episodes 600 to 2399
            # added to a 600-episode pool give exactly the first 2400 episodes of that seed - one sample, not two.
            # Everything except the count still has to match exactly, and the count may only grow: a smaller number
            # would leave a pool whose metadata disagrees with the files in it.
            grew = {k: v for k, v in old.items() if k != "episodes"} == {k: v for k, v in meta.items()
                                                                        if k != "episodes"}
            if grew and old["episodes"] > n_episodes:
                raise ValueError(f"{path} already holds {old['episodes']} episodes; a collection may be extended, "
                                 f"not shortened to {n_episodes}")
            if not grew:
                raise ValueError(f"{path} was written with different settings: {old} vs {meta}")
            if old["episodes"] < n_episodes:
                print(f"extending {self.save_dir}: {old['episodes']} -> {n_episodes} episodes "
                      f"(seed {self.collection_seed}; the existing ones are kept and not recomputed)", flush=True)
        elif any(f.startswith("episode_") for f in os.listdir(self.save_dir)):
            raise FileExistsError(f"{self.save_dir} holds episode files without {path}; refusing to add to them")
        with open(path, "w") as fh:
            json.dump(meta, fh, indent=2)
        return meta

    def collect(self, n_episodes):
        if n_episodes < 1:
            raise ValueError(f"number of episodes must be >= 1, got {n_episodes}")
        meta = self._write_protocol_meta(n_episodes)
        for ep in range(n_episodes):
            path = os.path.join(self.save_dir, f"episode_{ep:06d}.pt")
            if os.path.exists(path):
                continue
            data = self._collect_episode(ep, meta)
            torch.save(data, path + ".tmp")
            os.replace(path + ".tmp", path)
            if self.debug:
                print(f"saved {path}: {len(data['agents'])} agents, map {data['meta']['map_id']}")
        self.env.close()

    def _collect_episode(self, ep, meta):
        env_seed = self.collection_seed * EPISODE_SEED_BLOCK + ep
        torch.manual_seed(env_seed)
        rng = np.random.default_rng(env_seed)

        obs, _ = self.env.reset(seed=env_seed)
        map_id = self._map_id(env_seed)
        self._check_map(map_id)
        tiles = torch.as_tensor(np.asarray(self.realm.map.repr), dtype=torch.int16)
        obs_tensor = torch.from_numpy(np.array(list(obs.values())).reshape(self.n_agents, -1)).to(self.device)
        with torch.no_grad():
            actions, _, _, _, state = self.policy(obs_tensor, None)
        self.proj_outputs, self.tile_outputs = [], []

        lives = {aid: {"positions": [], "vitals": [], "actions": [], "reservoir": Reservoir(self.states_per_life, rng),
                       "fixed": [], "last": None, "death_tick": None} for aid in range(1, self.n_agents + 1)}
        # Spawn positions: the reset observation already shows the spawn neighbourhood (trajectory index 0).
        # (the game state is only built on the first step, so positions come from the realm's players)
        spawn_ids = sorted(self.realm.players.keys())
        if spawn_ids != list(range(1, self.n_agents + 1)):
            raise RuntimeError(f"expected all {self.n_agents} agents alive at reset, got {spawn_ids}")
        for aid in spawn_ids:
            player = self.realm.players[aid]
            lives[aid]["positions"].append((int(player.row.val), int(player.col.val)))
            lives[aid]["vitals"].append(self._vitals(aid))
        alive_before = set(lives)
        fixed = set(self.fixed_ages)
        history = deque([obs_tensor.cpu()], maxlen=self.obs_history)  # the reset observation is the first input
        depleted = self._depleted()
        if depleted:
            raise RuntimeError(f"episode {ep} starts with depleted tiles {sorted(depleted)}")
        events = []
        tick = 0
        while True:
            chosen = actions.cpu().numpy().reshape(self.n_agents, -1)  # heads chosen from the previous observation
            _, obs_tensor, actions, state, _, _, _, _ = self._step_environment(actions, state)
            tick += 1
            if tick > self.horizon:
                raise RuntimeError(f"episode {ep} did not end at the horizon {self.horizon}")
            self.group.update(self.env.env.env.game_state)
            alive_ids = sorted(self.group.alive_agents)
            if not set(alive_ids) <= alive_before:
                raise RuntimeError(f"agents {sorted(set(alive_ids) - alive_before)} alive again at tick {tick}: respawns "
                                   f"are not supported (records use age = tick)")
            rows = np.asarray(self.group.row).reshape(-1)
            cols = np.asarray(self.group.col).reshape(-1)
            if len(rows) != len(alive_ids) or len(cols) != len(alive_ids):
                raise RuntimeError(f"{len(rows)} positions for {len(alive_ids)} alive agents at tick {tick}")
            history.append(obs_tensor.cpu())
            step = (obs_tensor.cpu(), self.proj_outputs[-1].cpu(), self.tile_outputs[-1].cpu(),
                    state[0].cpu(), state[1].cpu(), torch.stack(list(history)))
            now = self._depleted()
            events += [(tick, r, c, 1) for r, c in sorted(now - depleted)]
            events += [(tick, r, c, 0) for r, c in sorted(depleted - now)]
            depleted = now
            self.proj_outputs, self.tile_outputs = [], []

            for aid in alive_before - set(alive_ids):
                lives[aid]["death_tick"] = tick
            for k, aid in enumerate(alive_ids):
                life = lives[aid]
                row, col = int(rows[k]), int(cols[k])
                life["positions"].append((row, col))
                life["vitals"].append(self._vitals(aid))
                life["actions"].append(chosen[aid - 1])
                life["last"] = (tick, row, col, step, aid - 1)
                j = life["reservoir"].slot()
                if j is not None:
                    life["reservoir"].items[j] = _record(tick, row, col, step, aid - 1, self.tile_number, self.obs_history)
                if tick in fixed:
                    life["fixed"].append(_record(tick, row, col, step, aid - 1, self.tile_number, self.obs_history))
            alive_before = set(alive_ids)
            if self.env.done:
                break

        agents = {}
        for aid, life in lives.items():
            last = life["last"]
            agents[aid] = {
                "death_tick": life["death_tick"],
                "censored": life["death_tick"] is None,
                "trajectory": torch.tensor(life["positions"], dtype=torch.int16).reshape(-1, 2),
                "vitals": torch.tensor(life["vitals"], dtype=torch.int16).reshape(-1, 3),
                "actions": torch.as_tensor(np.array(life["actions"]).reshape(len(life["actions"]), -1), dtype=torch.int16),
                "sampled": _stack(life["reservoir"].items),
                "final": None if last is None else _stack([_record(*last, self.tile_number, self.obs_history)]),
                "fixed": _stack(life["fixed"]),
            }
        return {
            "meta": {"episode": ep, "env_seed": env_seed, "map_id": map_id, "generator_seed": self._generator_seed(map_id),
                     "ticks": tick, "protocol": PROTOCOL},
            "tiles": tiles,
            "depletion_events": torch.tensor(events, dtype=torch.int32).reshape(-1, 4),
            "agents": agents,
        }


def parse_fixed_ages(text):
    try:
        ages = sorted({int(a) for a in text.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"fixed ages must be comma-separated integers, got {text!r}") from exc
    if ages[0] < 1:
        raise argparse.ArgumentTypeError(f"fixed ages must be positive, got {text!r}")
    return ages


def parse_args():
    p = argparse.ArgumentParser(description="Collect per-episode probe data: sampled states per life, final states, "
                                            "trajectories and survival on held-out maps.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True, help="checkpoint update (model_NNNNNN.pt)")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--activations-dir", required=True, help="output root; episodes go to <dir>/episodes/<run>_NNNNNN/pool")
    p.add_argument("--maps-dir", required=True)
    p.add_argument("--config-path", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--map-seed", type=int, default=None,
                   help="map-seed base for configs without env.map_seed (0 = maps of the published runs); "
                        "must equal env.map_seed when the config has one")
    p.add_argument("--episodes", type=int, required=True, help="episodes collected on the probe map pool")
    p.add_argument("--states-per-life", type=int, required=True, help="states sampled uniformly per agent life")
    p.add_argument("--fixed-ages", type=parse_fixed_ages, required=True,
                   help="comma-separated ages (steps since spawn) at which every agent alive then is recorded, e.g. 8,16,32,64,128")
    p.add_argument("--collection-seed", type=int, required=True, help="episode i uses env seed collection_seed * 1e6 + i")
    p.add_argument("--obs-history", type=int, required=True, help="observations kept per record (current one last)")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    map_seed = resolve_map_seed(args.config_path, args.map_seed)
    collector = EpisodeCollector(
        states_per_life=args.states_per_life, collection_seed=args.collection_seed, fixed_ages=args.fixed_ages,
        obs_history=args.obs_history,
        run_name=args.run_id, base_path=args.runs_dir, config_path=args.config_path,
        save_dir=os.path.join(args.activations_dir, "episodes", args.run_id),
        maps_path=os.path.join(args.maps_dir, args.run_id, "pool"), debug=args.debug, mode="pool",
        ckp=args.ckp, map_seed=map_seed, device=args.device,
    )
    collector.collect(args.episodes)


if __name__ == "__main__":
    main()
