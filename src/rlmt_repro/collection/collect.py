import os
import yaml
import json
import sys
import types
import pathlib
import time
import torch
import numpy as np
import glob
import re
from collections import deque

import pufferlib.wrappers
from nmmo.task.group import Group
from torch.utils.checkpoint import checkpoint

from rlmt_repro.training.agent_zoo.basic.reward_wrapper import RewardWrapper
from rlmt_repro.training.reinforcement_learning.environment import make_env_creator
from rlmt_repro.training.train import BASELINE_CURRICULUM, load_from_config
from rlmt_repro.training.adapted_map_generator import AdaptedMapGenerator, INDEX_SEEDED_GENERATORS, SEEDED_GENERATORS


def _register_checkpoint_compat_aliases():
    """Register sys.modules aliases so checkpoints saved from the original
    flat package layout (agent_zoo.basic.baseline_policy.*) can be unpickled
    when the package is now under rlmt_repro.training.*."""
    import rlmt_repro.training.agent_zoo as _az
    import rlmt_repro.training.agent_zoo.basic as _azb
    import rlmt_repro.training.agent_zoo.basic.baseline_policy as _bp

    def _alias(old, real):
        if old not in sys.modules:
            m = types.ModuleType(old)
            m.__dict__.update(real.__dict__)
            m.__name__ = old
            sys.modules[old] = m

    _alias('agent_zoo', _az)
    _alias('agent_zoo.basic', _azb)
    _alias('agent_zoo.basic.baseline_policy', _bp)


_register_checkpoint_compat_aliases()


class ActivationCollector:
    def __init__(self, run_name, config_path, base_path, save_dir, collect_tile_survival=False, buffer_size=3, maps_path="./maps/test",
                 mode="train", debug=False, ckp=None, map_seed=None, single_number=1, map_gen="", device=None):
        self.mode = mode
        self.run_name = run_name
        self.base_path = base_path
        self.config_path = config_path
        self.save_dir = save_dir
        self.collect_tile_survival = collect_tile_survival
        self.buffer_size = buffer_size
        self.debug = debug
        self.maps_path = maps_path
        self.ckp = ckp
        self.map_seed = map_seed
        self.single_number = single_number
        self.map_gen = map_gen
        if device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda' (--device), got {device!r}")
        self.requested_device = device

        self.config = self._load_config()
        # A memoryless control (train.memoryless) was trained with its state reset before every step; collecting it
        # with the state carried over would hand it a memory it never had.
        self.memoryless = bool(self.config["train"].get("memoryless", False))
        self.env = self._create_environment()
        self.n_agents = self.config["env"]["num_agents"]
        self.horizon = self.config["env"]["max_episode_length"]
        self.tile_number = self.config["policy"]["crop"] ** 2

        self.group = Group(list(range(1, self.n_agents + 1)))
        self.realm = self.env.env.env.realm

        self.policy = self._load_policy()
        self.device = next(self.policy.parameters()).device

        if self.map_gen:
            self.save_dir += "_" + self.map_gen

        if self.mode == "test":
            self.save_dir = os.path.join(self.save_dir, "test")
        elif self.mode == "pool":
            self.save_dir = os.path.join(self.save_dir, "pool")
        elif self.mode == "single":
            self.save_dir = os.path.join(self.save_dir, f"single_{self.single_number}")
        else:
            self.save_dir = os.path.join(self.save_dir, "train")
        os.makedirs(self.save_dir, exist_ok=True)
        print("Mode:", self.mode)
        print("Save_dir:", self.save_dir)
        print(f"Train/Test directory created: {os.path.exists(self.save_dir)}")
        print(f"Train/Test directory writable: {os.access(self.save_dir, os.W_OK)}")
        # Only the most recent encoder output is ever read - every use is [-1] - so the hooks keep one and drop the
        # rest. They fire on every forward pass, and the rollouts that never clear them (collection/intervene.py and
        # collection/dynamics.py, which do not read them at all) grew an unbounded list of CPU tensors: an
        # interchange run with --replay makes two passes an episode and was OOM-killed at 31 GiB after 2,133 of
        # 3,000 episodes, having slowed from 7 to 27 ms a tick on the way.
        self.tile_outputs = deque(maxlen=1)
        self.proj_outputs = deque(maxlen=1)
        self._register_hooks()

        if self.collect_tile_survival:
            self.obs_buffer = deque(maxlen=self.buffer_size)
            self.tile_obs_buffer = deque(maxlen=self.buffer_size)
            self.encoded_obs_buffer = deque(maxlen=self.buffer_size)
            self.encoded_tiles_buffer = deque(maxlen=self.buffer_size)
            self.lstm_state_buffer = deque(maxlen=self.buffer_size)

    def _load_config(self):
        config = load_from_config("basic", config_path=self.config_path, debug=False)
        config["env"]["maps_path"] = 'maps/train_basic_data' if self.maps_path is None else self.maps_path
        config["env"]["map_force_generation"] = False
        config["env"]["data_gen"] = True
        config.env["map_generator"] = AdaptedMapGenerator
        if self.map_gen:
            config["env"]["new_generator"] = self.map_gen

        config["env"].setdefault("curriculum_file_path", BASELINE_CURRICULUM)
        config["env"]["map_force_generation"] = True

        if self.debug:
            config["env"]["num_maps"] = 100
        if self.map_seed is None:
            raise ValueError("map_seed must be explicit (resolved in main from env.map_seed or --map-seed)")
        config["env"]["map_seed"] = self.map_seed

        # else:
        #     config["env"]["num_maps"] = 10000

        if self.mode == "test":
            config["env"]["terrain_flip_seed"] = True  # This ensures flipped test maps
            config["env"]["num_maps"] = int(config["env"]["num_maps"] * 0.3)
        elif self.mode == "pool":
            # One pool of probe maps, split into train/validation/test by map id afterwards. Seeded generators are
            # kept apart from the training maps by the data_gen offset; the original generator seeds by map index
            # only, so its pool uses the flipped maps.
            generator = config["env"]["new_generator"]
            if generator in SEEDED_GENERATORS:
                config["env"]["terrain_flip_seed"] = False
            elif generator in INDEX_SEEDED_GENERATORS:
                config["env"]["terrain_flip_seed"] = True
            else:
                raise ValueError(f"no probe map pool disjoint from the training maps for generator {generator!r}")
        elif self.mode == "single":
            config["env"]["terrain_flip_seed"] = False  # Just to be explicit
            config["env"]["num_maps"] = 1
        else:
            config["env"]["terrain_flip_seed"] = False  # Just to be explicit
            config["env"]["num_maps"] = int(config["env"]["num_maps"] * 0.7)
        # Convert necessary parts to namespace objects.
        n_config = {}
        for n, v in config.items():
            if n in ["env", "reward_wrapper"]:
                n_config[n] = pufferlib.namespace(**v)
        return config

    def _create_environment(self):
        env_creator = make_env_creator(reward_wrapper_cls=RewardWrapper)
        n_config = {n: pufferlib.namespace(**v) for n, v in self.config.items() if n in ["env", "reward_wrapper"]}
        return env_creator(**n_config)

    def _load_policy(self):
        # maybe find an eleganter method...
        run_path = os.path.join(self.base_path, self.run_name)
        model_files = [f for f in os.listdir(run_path) if f.endswith(".pt") and f.startswith("model")]
        model_files.sort()
        if self.ckp is None:
            raise ValueError("ckp must be explicit (--ckp or --all-ckpts)")
        model_name = 'model_{:06d}.pt'.format(self.ckp)
        if model_name not in model_files:
            raise FileNotFoundError(f"{model_name} not found in {run_path}")
        model_path = os.path.join(run_path, model_name)
        self.save_dir = self.save_dir + model_name[5:-3]
        if self.debug:
            print("Loading model from {}".format(model_path))
            print("Save_dir {}".format(self.save_dir))

        # Checkpoints were saved on GPU; load them onto the requested device.
        return torch.load(model_path, map_location=self.requested_device, weights_only=False)

    def _register_hooks(self):
        def tile_hook_fn(module, input, output):
            self.tile_outputs.append(output.detach().cpu())
            return output

        def proj_hook_fn(module, input, output):
            self.proj_outputs.append(output.detach().cpu())
            return output

        self.tile_hook = self.policy.policy.policy.tile_encoder.register_forward_hook(tile_hook_fn)
        self.proj_hook = self.policy.policy.policy.proj_fc.register_forward_hook(proj_hook_fn)

    def _reset_environment(self):
        obs, _ = self.env.reset()
        obs_tensor = torch.from_numpy(
            np.array(list(obs.values())).reshape(self.n_agents, -1)
        ).to(self.device)
        with torch.no_grad():
            actions, logprob, entropy, value, state = self.policy(obs_tensor, None)
        return obs, obs_tensor, actions, state

    def _step_environment(self, actions, state):
        actions_dict = {i + 1: np.array(actions[i].to("cpu")) for i in range(self.n_agents)}
        obs, rewards, dones, truncateds, infos = self.env.step(actions_dict)
        obs_tensor = torch.from_numpy(
            np.array(list(obs.values())).reshape(self.n_agents, -1)
        ).to(self.device)
        with torch.no_grad():
            actions, logprob, entropy, value, state = self.policy(obs_tensor, None if self.memoryless else state)
        return obs, obs_tensor, actions, state, rewards, dones, truncateds, infos

    def _find_last_saved_file(self, pattern):
        """Find the last saved file that matches the pattern."""
        files = glob.glob(os.path.join(self.save_dir, pattern))
        if not files:
            return None
        return max(files, key=os.path.getmtime)

    def _get_resume_batch_index(self, save_every, samples_per_file):
        """Find the batch index to resume from."""
        pattern = f"obs_tile_enc_tenc_hidden_cell_row_col_agents_evr{save_every}_*.pt"
        last_file = self._find_last_saved_file(pattern)
        if not last_file:
            return 0

        # Extract the batch index from the filename
        match = re.search(r'evr\d+_(\d+)\.pt$', last_file)
        if match:
            batch_index = int(match.group(1)) + 1
            print(f"Resuming from batch {batch_index}")
            return batch_index
        return 0

    def _get_resume_survival_step(self):
        """Find the last saved step for survival data collection."""
        pattern = "map_id_step_obs_tile_enc_tenc_hidden_cell_*.pt"
        last_file = self._find_last_saved_file(pattern)
        if not last_file:
            return 0, 0

        # Extract the step from the filename
        match = re.search(r'hidden_cell_(\d+)\.pt$', last_file)
        if match:
            last_step = int(match.group(1))
            processed_count = len(glob.glob(os.path.join(self.save_dir, pattern)))
            print(f"Resuming from step {last_step}, already processed {processed_count} episodes")
            return last_step, processed_count
        return 0, 0

    def collect_location_data(self, sample_number=50_000, samples_per_file=100, save_every=1):
        start_time = time.time()
        data = {}
        last_reset = 0

        # Find where to resume from
        resume_batch_idx = self._get_resume_batch_index(save_every, samples_per_file)
        start_sample = resume_batch_idx * samples_per_file * save_every

        # If we're resuming, skip some samples
        if start_sample > 0:
            print(f"Resuming collection from sample {start_sample}/{sample_number * save_every}")

        obs, obs_tensor, actions, state = self._reset_environment()

        for i in range(start_sample, sample_number * save_every):
            if (i - last_reset) == self.horizon or self.env.done:
                last_reset = i
                obs, obs_tensor, actions, state = self._reset_environment()

            obs, obs_tensor, actions, state, rewards, dones, truncateds, infos = \
                self._step_environment(actions, state)

            self.group.update(self.env.env.env.game_state)
            alive_ids = sorted(list(self.group.alive_agents))
            alive_indices = torch.tensor(alive_ids, dtype=torch.int64) - 1

            alive_obs = obs_tensor.cpu().index_select(0, alive_indices)
            alive_state = (
                state[0].cpu().index_select(1, alive_indices),
                state[1].cpu().index_select(1, alive_indices)
            )
            tile_obs = alive_obs[:, -self.tile_number:]
            alive_row = torch.from_numpy(self.group.row[:, None])
            alive_col = torch.from_numpy(self.group.col[:, None])
            alive_positions = (alive_row, alive_col)

            # Data structure is preserved.
            if i % save_every == 0:
                data[i] = (
                    alive_obs,  # Observations
                    tile_obs,  # Tile observations
                    self.proj_outputs[-1].index_select(0, alive_indices),  # Encoded observations
                    self.tile_outputs[-1].index_select(0, alive_indices),  # Encoded tiles
                    alive_state,  # (hidden state, cell state)
                    alive_positions,  # Positions (row, col)
                    torch.tensor(alive_ids, dtype=torch.int64)  # Agent IDs
                )

            self.proj_outputs.clear()
            self.tile_outputs.clear()

            batch_idx = i // (samples_per_file * save_every)
            if (i + 1) % (samples_per_file * save_every) == 0:
                file_name = os.path.join(
                    self.save_dir,
                    f"obs_tile_enc_tenc_hidden_cell_row_col_agents_evr{save_every}_{batch_idx}.pt"
                )
                save_data = {k // save_every: v for k, v in data.items()}
                torch.save(save_data, file_name)
                if self.debug:
                    print(f"Saved {len(save_data)} samples as: {file_name}")
                data = {}

                # Save checkpoint file to indicate progress
                with open(os.path.join(self.save_dir, "checkpoint.txt"), "w") as f:
                    f.write(f"last_batch={batch_idx}\nsample={i + 1}/{sample_number * save_every}")

        end_time = time.time()
        print(f"Time taken: {end_time - start_time:.2f}s, Time per step: {(end_time - start_time) / 1000:.4f}s")

    def collect_survival_data(self, sample_number=50_000):
        start_time = time.time()
        last_reset = 0

        # Find where to resume from
        resume_step, processed_count = self._get_resume_survival_step()
        last_reset = resume_step
        counter = processed_count
        i = resume_step

        if counter > 0:
            print(f"Resuming from step {resume_step}, already processed {counter}/{sample_number} episodes")

        obs, obs_tensor, actions, state = self._reset_environment()
        tile_data = torch.LongTensor(self.realm.map.repr)
        data = {"tiles": tile_data}

        while counter < sample_number:
            if self.env.done:
                counter += 1
                self._save_survival_data(data, i, last_reset)
                last_reset = i
                obs, obs_tensor, actions, state = self._reset_environment()
                tile_data = torch.LongTensor(self.realm.map.repr)
                data = {"tiles": tile_data}

                # Save progress checkpoint
                with open(os.path.join(self.save_dir, "survival_checkpoint.txt"), "w") as f:
                    f.write(f"last_step={i}\nprocessed={counter}/{sample_number}")

            obs, obs_tensor, actions, state, rewards, dones, truncateds, infos = \
                self._step_environment(actions, state)

            self.group.update(self.env.env.env.game_state)
            alive_ids = sorted(list(self.group.alive_agents))
            alive_indices = torch.tensor(alive_ids, dtype=torch.int64) - 1

            self.obs_buffer.append(obs_tensor.cpu())
            self.tile_obs_buffer.append(obs_tensor.cpu()[:, -self.tile_number:])
            self.encoded_obs_buffer.append(self.proj_outputs[-1] if self.proj_outputs else None)
            self.encoded_tiles_buffer.append(self.tile_outputs[-1] if self.tile_outputs else None)
            self.lstm_state_buffer.append((state[0].cpu(), state[1].cpu()))

            self.proj_outputs.clear()
            self.tile_outputs.clear()

            if self.realm.players.dead_this_tick:
                died_agents = self.realm.players.dead_this_tick
                if died_agents:
                    died_indices = torch.tensor(
                        [agent_id - 1 for agent_id in died_agents], dtype=torch.int64
                    )
                    for idx, agent_id in enumerate(died_agents):
                        data[agent_id] = self._create_agent_activation_record(
                            agent_id, i, died_indices, idx, survived=False
                        )

            if ((i - last_reset) == self.horizon - 1 or self.env.done) and alive_ids:
                for idx, agent_id in enumerate(alive_ids):
                    data[agent_id] = self._create_agent_activation_record(
                        agent_id, i, alive_indices, idx, survived=True
                    )

            i += 1

        self.env.close()
        end_time = time.time()
        print(f"Time taken: {end_time - start_time:.2f}s, Time per step: {(end_time - start_time) / 1000:.4f}s")

    def _create_agent_activation_record(self, agent_id, step, indices, idx, survived):
        record = {
            'agent_id': agent_id,
            'step': step,
        }
        if survived:
            record['survived'] = True
        record['observations'] = [buf.index_select(0, indices)[idx] for buf in list(self.obs_buffer)[:-1]]
        record['tile_observations'] = [buf.index_select(0, indices)[idx] for buf in list(self.tile_obs_buffer)[:-1]]
        record['encoded_obs'] = [buf.index_select(0, indices)[idx] if buf is not None else None
                                 for buf in list(self.encoded_obs_buffer)[:-1]]
        record['encoded_tiles'] = [buf.index_select(0, indices)[idx] if buf is not None else None
                                   for buf in list(self.encoded_tiles_buffer)[:-1]]
        record['lstm_state'] = [
            (buf[0].index_select(1, indices)[:, idx], buf[1].index_select(1, indices)[:, idx])
            for buf in list(self.lstm_state_buffer)[:-1]
        ]
        return record

    def _save_survival_data(self, data, step, last_reset):
        file_name = os.path.join(self.save_dir, f"map_id_step_obs_tile_enc_tenc_hidden_cell_{last_reset}.pt")
        torch.save(data, file_name)
        if self.debug:
            print(f"Saved data for {len(data) - 1} agents as: {file_name}")

    def _split_samples(self, sample_number, minimum):
        n = int(sample_number * (0.3 if self.mode == "test" else 0.7))
        if n < minimum:
            raise ValueError(f"{self.mode} split of {sample_number} samples is {n} < {minimum}")
        return n

    def _write_meta(self, sample_number):
        """Record the map seeds and sample count of this split next to its data; refuse to mix settings."""
        env = self.config["env"]
        offset = env["map_seed"] + 500000 * bool(env["data_gen"]) + 500000 * bool(env["terrain_flip_seed"])
        seeded = env["new_generator"] in SEEDED_GENERATORS  # one list, kept with the generators
        meta = {
            "run": self.run_name, "ckp": self.ckp, "mode": self.mode, "config_path": str(self.config_path),
            "new_generator": env["new_generator"], "map_seed": env["map_seed"], "num_maps": env["num_maps"],
            # Perlin-noise generators ignore map_seed; only the listed generators use this range.
            "generator_seed_range": [offset + 1, offset + env["num_maps"]] if seeded else None,
            "unit": "episodes" if self.collect_tile_survival else "steps", "samples": sample_number,
        }
        name = "collection_meta_episodes.json" if self.collect_tile_survival else "collection_meta_steps.json"
        path = os.path.join(self.save_dir, name)
        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
            if old != meta:
                raise ValueError(f"{path} was written with different settings: {old} vs {meta}")
        else:
            prefix = "map_id_step_" if self.collect_tile_survival else "obs_tile_enc_tenc_hidden_cell_row_col_agents_evr1_"
            if any(f.startswith(prefix) for f in os.listdir(self.save_dir)):
                raise FileExistsError(f"{self.save_dir} already holds data without {name}; refusing to add to or overwrite it")
        with open(path, "w") as fh:
            json.dump(meta, fh, indent=2)

    def run(self, sample_number=50_000, samples_per_file=100, save_every=1):
        if self.mode == "single":
            self.collect_survival_data(sample_number)
        elif self.collect_tile_survival:
            sample_number = self._split_samples(sample_number, minimum=1)
            self._write_meta(sample_number)
            self.collect_survival_data(sample_number)
        else:
            sample_number = self._split_samples(sample_number, minimum=samples_per_file)
            self._write_meta(sample_number)
            print("Collecting {sample_number} samples".format(sample_number=sample_number))

            self.collect_location_data(sample_number, samples_per_file, save_every)


def parse_arguments():
    import argparse
    parser = argparse.ArgumentParser(description='Collect activation data from NMMO agents.')
    parser.add_argument('--runs', nargs='+', default=None,
                        help='List of run names to process')
    parser.add_argument('--run-id', type=str, default=None,
                        help='Single run id to process. Alias for --runs RUN_ID.')
    parser.add_argument('--runs-dir', '--base-path', dest='base_path', type=str, default="runs",
                        help='Base path for trained models')
    parser.add_argument('--activations-dir', '--save-path', dest='save_path', type=str, default="activations",
                        help='Base path to save activation data')
    parser.add_argument('--config-path', '--config_path', dest='config_path', type=str, default=None,
                        help='Config path')
    parser.add_argument('--maps-dir', '--maps_path', dest='maps_path', type=str, default="maps",
                        help='Maps path')
    parser.add_argument('--samples', type=int, default=10000, help='Number of samples to collect')
    parser.add_argument('--samples-per-file', type=int, default=100, help='Number of samples per file')
    parser.add_argument('--save-every', type=int, default=1, help='Save every nth sample')
    parser.add_argument('--buffer-size', type=int, default=1, help='Buffer size for survival data')
    parser.add_argument('--map-seed', type=int, default=None,
                        help='Map-seed base for configs without env.map_seed (0 = maps of the published runs); '
                             'must equal env.map_seed when the config has one')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--location-only', action='store_true', default=False, help='Only collect location data')
    parser.add_argument('--survival-only', action='store_true', default=False, help='Only collect survival data')
    parser.add_argument('--all-ckpts', action='store_true', help='Create a dataset for each available checkpoint')
    parser.add_argument('--ckp', type=int, default=None, help='Checkpoint number')
    parser.add_argument('--single-maps', type=int, default=4000, help='Number of single map datasets for the special probe')
    parser.add_argument('--map-generator', '--map_generator', dest='map_generator', type=str, default="", help='sets a different map_generator')
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True,
                        help='Device for policy inference; checkpoints are loaded onto it')
    parser.add_argument('--wandb-mode', choices=["disabled", "offline", "online"], default="disabled",
                        help='Accepted for interface consistency; collection does not initialize W&B.')
    return parser.parse_args()

def get_ckp_numbers(base_path, run_name):
    run_path = os.path.join(base_path, run_name)
    model_files = [f for f in os.listdir(run_path) if f.endswith(".pt") and f.startswith("model")]
    model_files.sort()
    checkpoint_numbers = [int(f.split("_")[1].split('.')[0]) for f in model_files]
    return checkpoint_numbers


def resolve_map_seed(config_path, cli_map_seed):
    """Map-seed base of a collection: env.map_seed from the run config or --map-seed, never implicit.

    Generated maps use seed = map_seed + idx + 1, plus 500,000 for probe data (data_gen) and another 500,000 for
    the test split (terrain_flip_seed). Configs of the published runs have no env.map_seed; they used base 0.
    """
    with open(config_path) as fh:
        env = yaml.safe_load(fh)["basic"]["env"]
    if "map_seed" in env:
        if cli_map_seed is not None and cli_map_seed != env["map_seed"]:
            raise SystemExit(f"--map-seed {cli_map_seed} contradicts env.map_seed {env['map_seed']} in {config_path}")
        return int(env["map_seed"])
    if cli_map_seed is None:
        raise SystemExit(f"{config_path} has no env.map_seed: pass --map-seed (0 = maps of the published runs)")
    return cli_map_seed


def main():
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    args = parse_arguments()
    if args.run_id:
        args.runs = [args.run_id]
    if not args.runs:
        raise SystemExit("Provide --run-id or --runs.")
    if not args.all_ckpts and args.ckp is None:
        raise SystemExit("Pass --ckp N or --all-ckpts: there is no default checkpoint.")
    # this complicated to run all, if no only flag is provided
    run_location = not args.survival_only # and not args.special_only
    run_survival = not args.location_only # and not args.special_only
    # run_special = not args.survival_only and not args.location_only
    buffer_size = args.buffer_size +1
    map_gen = args.map_generator
    single_map = args.single_maps
    if args.debug:
        args.single_maps = 3



    if args.debug:
        args.samples = 5
        args.samples_per_file = 100

    for run_name in args.runs:
        if args.all_ckpts:
            checkpoint_numbers = get_ckp_numbers(args.base_path, run_name)
        elif args.ckp is not None:
            checkpoint_numbers = [args.ckp, ]
            print(f"Using checkpoint: {args.ckp}")
        else:
            checkpoint_numbers = [None, ]

        for ckp in checkpoint_numbers:
            if args.debug:
                print(f"Run name: {run_name}", f"Base path: {args.base_path}")
            if args.config_path is not None:
                config_path = args.config_path
            else:
                config_path = os.path.join(args.base_path, run_name, f"{run_name}_config.yaml")
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found for run {run_name}: {config_path}")
            map_seed = resolve_map_seed(config_path, args.map_seed)

            save_dir = os.path.join(args.save_path, run_name)
            print(f"\nProcessing run: {run_name}")

            if run_location:
                print(f"Collecting location data for {run_name} (Train Set)")
                collector = ActivationCollector(
                    run_name=run_name,
                    base_path=args.base_path,
                    config_path=config_path,
                    save_dir=save_dir,
                    collect_tile_survival=False,
                    maps_path=os.path.join(args.maps_path, run_name,"train"),
                    debug=args.debug,
                    mode="train",
                    ckp=ckp,
                    map_gen=map_gen,
                    map_seed=map_seed,
                    device=args.device,
                )
                if args.debug:
                    samples = 1000  # 700 train / 300 test steps: at least one file per split
                else:
                    samples = args.samples
                collector.run(sample_number=samples, samples_per_file=args.samples_per_file,
                              save_every=args.save_every)

                print(f"Collecting location data for {run_name} (Test Set)")
                collector_test = ActivationCollector(
                    run_name=run_name,
                    base_path=args.base_path,
                    config_path=config_path,
                    save_dir=save_dir,
                    collect_tile_survival=False,
                    maps_path=os.path.join(args.maps_path, run_name,"test"),  # could be "./maps/test" here explicitly
                    debug=args.debug,
                    mode="test",
                    ckp=ckp,
                    map_gen=map_gen,
                    map_seed=map_seed,
                    device=args.device,
                )
                collector_test.run(sample_number=samples, samples_per_file=args.samples_per_file,
                                   save_every=args.save_every)
            if run_survival:
                print(f"Collecting survival data for {run_name} (Train Set)")
                collector = ActivationCollector(
                    run_name=run_name,
                    base_path=args.base_path,
                    config_path=config_path,
                    save_dir=save_dir,
                    collect_tile_survival=True,
                    buffer_size=buffer_size,
                    maps_path=os.path.join(args.maps_path, run_name, "train"),
                    debug=args.debug,
                    mode="train",
                    ckp=ckp,
                    map_gen=map_gen,
                    map_seed=map_seed,
                    device=args.device,
                )

                samples = args.samples
                if args.debug:
                    samples = 30

                collector.run(sample_number=samples)

                print(f"Collecting survival data for {run_name} (Test Set)")
                collector_test = ActivationCollector(
                    run_name=run_name,
                    base_path=args.base_path,
                    config_path=config_path,
                    save_dir=save_dir,
                    collect_tile_survival=True,
                    buffer_size=buffer_size,
                    maps_path=os.path.join(args.maps_path, run_name, "test"),  # could be "./maps/test" here explicitly
                    debug=args.debug,
                    mode="test",
                    ckp=ckp,
                    map_gen=map_gen,
                    map_seed=map_seed,
                    device=args.device,
                )
                collector_test.run(sample_number=samples, samples_per_file=args.samples_per_file,
                                   save_every=args.save_every)


if __name__ == "__main__":
    main()
