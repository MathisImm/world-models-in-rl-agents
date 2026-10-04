"""Linearised recurrent dynamics on real rollout states: are the codes maintained, integrated and coupled?

A decodable code says nothing about what the recurrence does with it. At sampled (agent, tick) pairs of a normal
rollout (no intervention) this module takes the LSTM step the agent actually made - its encoded observation x_t and its
previous state (h_{t-1}, c_{t-1}) - and re-runs that step with small perturbations of the previous state along a
variable's read-out axes, decoding the new state:

  * **gain** (per variable, 2x2 for offsets and positions, 1x1 for levels): change of the variable decoded from c_t
    (and from h_t) per unit installed in the previous state, by symmetric finite differences of size --eps. Modes: the
    perturbation written to both h_{t-1} and c_{t-1} ("both"), to c_{t-1} only ("c_only") or to h_{t-1} only ("h_only").
    A diagonal near 1 in "both" means the step carries the variable over; near 0 means the step overwrites it from the
    input; "c_only" against "h_only" shows which tensor carries it;
  * **cross gains** ("both" mode): change of another variable decoded at t per unit of position (or home offset)
    installed at t-1. If the home offset were computed from a position code in a common frame, a position perturbation
    would move the decoded home offset by -1 per tile; 0 means they are kept separately;
  * **integration**: the decoded change of position, home offset and nearest-water offset over the real step, with the
    agent's real move, so the analysis can regress one on the other (slope 1 for position, -1 for offsets to fixed
    places, when the code integrates movement).

Perturbations follow the read-out's steering axes (cov W, or difference of means with --steer dim) and change the
read-out by exactly the requested amount in that tensor. Read-outs of the same targets on c and h come from
probing/linear_readout.py --save-readout (--extra-targets home_water).
"""
import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import torch

from ..drink_sites import DrinkMemory
from .collect import resolve_map_seed
from .collect_episodes import EPISODE_SEED_BLOCK, EpisodeCollector
from .intervene import WATER, VIEW_RADIUS, load_readout, need_class, nearest_remembered

VARIABLES = ("position", "home_water", "nearest_water", "past_offset_8", "spawn_offset", "water")
MODES = ("both", "c_only", "h_only")
CROSS = (("position", "home_water"), ("position", "nearest_water"), ("position", "spawn_offset"),
         ("home_water", "position"), ("nearest_water", "position"))
INTEGRATION = ("position", "home_water", "nearest_water")


def edit_vectors(readout):
    """(k, d) rows that change the read-out's k outputs by exactly one unit each along its steering axes."""
    weights, _, axes = readout
    if axes is None:
        raise ValueError("dynamics needs steering axes (--steer whitened or dim)")
    gram = weights.T @ axes
    return np.linalg.solve(gram.T, np.eye(weights.shape[1])) @ axes.T


def perturbation_batch(h_prev, c_prev, vectors_h, vectors_c, variables, eps):
    """Previous states for one agent: the base state first, then for every variable, mode, coordinate and sign one
    perturbed copy. Returns (h, c) of shape (1, B, d) and the index of every perturbation."""
    hs, cs, index = [h_prev], [c_prev], []
    for variable in variables:
        for mode in MODES:
            for k in range(vectors_c[variable].shape[0]):
                for sign in (1.0, -1.0):
                    dh = sign * eps * vectors_h[variable][k] if mode in ("both", "h_only") else 0.0
                    dc = sign * eps * vectors_c[variable][k] if mode in ("both", "c_only") else 0.0
                    hs.append(h_prev + dh)
                    cs.append(c_prev + dc)
                    index.append((variable, mode, k, sign))
    as_tensor = lambda rows: torch.as_tensor(np.stack(rows)[None], dtype=torch.float32)
    return as_tensor(hs), as_tensor(cs), index


def step_gains(lstm, x, h_prev, c_prev, readouts_c, readouts_h, variables, eps):
    """Gains and cross gains of one real LSTM step (see the module text). x: (input,) encoded observation; h_prev,
    c_prev: (d,) previous state. Returns {(variable, mode, tensor): (k, k) gain}, {(source, target): (k_t, k_s) gain}
    and the decoded values of the base step {variable: (c value, h value)}."""
    vectors_h = {v: edit_vectors(readouts_h[v]) for v in variables}
    vectors_c = {v: edit_vectors(readouts_c[v]) for v in variables}
    h, c, index = perturbation_batch(h_prev, c_prev, vectors_h, vectors_c, variables, eps)
    xs = torch.as_tensor(np.repeat(np.asarray(x, dtype=np.float32)[None, None], h.shape[1], axis=1))
    with torch.no_grad():
        _, (h_new, c_new) = lstm(xs, (h, c))
    h_new, c_new = h_new[0].double().numpy(), c_new[0].double().numpy()
    decode = {(v, "c"): c_new @ readouts_c[v][0] + readouts_c[v][1] for v in readouts_c}
    decode.update({(v, "h"): h_new @ readouts_h[v][0] + readouts_h[v][1] for v in readouts_h})
    position = {key: i + 1 for i, key in enumerate(index)}
    gains, cross = {}, {}
    for variable in variables:
        k_n = vectors_c[variable].shape[0]
        for mode in MODES:
            for tensor in ("c", "h"):
                g = np.zeros((k_n, k_n))
                for k in range(k_n):
                    plus, minus = position[(variable, mode, k, 1.0)], position[(variable, mode, k, -1.0)]
                    g[:, k] = (decode[(variable, tensor)][plus] - decode[(variable, tensor)][minus]) / (2 * eps)
                gains[(variable, mode, tensor)] = g
    for source, target in CROSS:
        if source not in variables or target not in readouts_c:
            continue
        k_s = vectors_c[source].shape[0]
        g = np.zeros((readouts_c[target][0].shape[1], k_s))
        for k in range(k_s):
            plus, minus = position[(source, "both", k, 1.0)], position[(source, "both", k, -1.0)]
            g[:, k] = (decode[(target, "c")][plus] - decode[(target, "c")][minus]) / (2 * eps)
        cross[(source, target)] = g
    base = {v: (decode[(v, "c")][0], decode[(v, "h")][0] if (v, "h") in decode else None) for v in readouts_c}
    return gains, cross, base


def gain_columns(variables, readouts_c):
    columns = []
    for v in variables:
        k_n = readouts_c[v][0].shape[1]
        for mode in MODES:
            for tensor in ("c", "h"):
                columns += [f"gain_{v}_{mode}_{tensor}_{i}{j}" for i in range(k_n) for j in range(k_n)]
    for source, target in CROSS:
        if source in variables and target in readouts_c:
            columns += [f"cross_{source}_to_{target}_{i}{j}" for i in range(readouts_c[target][0].shape[1])
                        for j in range(readouts_c[source][0].shape[1])]
    return columns


class DynamicsRollout(EpisodeCollector):
    """Normal rollouts; at sampled (agent, tick) pairs the agent's real LSTM step is re-run with perturbations."""

    def __init__(self, readouts_c, readouts_h, variables, eps, sample_prob, min_age, low_level, high_level,
                 analysis_seed, **kwargs):
        super().__init__(**kwargs)
        if self.memoryless:
            raise ValueError("a memoryless control carries no state between steps, so there is nothing to edit or "
                             "follow; it is probed and its behaviour read, not intervened on")
        missing = [v for v in variables if v not in readouts_c or v not in readouts_h]
        if missing:
            raise ValueError(f"read-outs on c and h are missing for {missing}")
        self.readouts_c, self.readouts_h, self.variables, self.eps = readouts_c, readouts_h, variables, eps
        self.sample_prob, self.min_age = sample_prob, min_age
        self.low_level, self.high_level = low_level, high_level
        self.rng = np.random.default_rng(analysis_seed)
        self.lstm = self.policy.policy.recurrent
        if not isinstance(self.lstm, torch.nn.LSTM) or self.lstm.num_layers != 1:
            raise ValueError("expected a one-layer torch.nn.LSTM as policy.policy.recurrent")
        self._captured = {}
        self.lstm.register_forward_pre_hook(self._capture_inputs)

    def _capture_inputs(self, module, args):
        x, previous = args
        self._captured = {"x": x.detach().clone(),
                          "previous": None if previous is None else (previous[0].detach().clone(),
                                                                     previous[1].detach().clone())}

    def _env_step(self, actions):
        actions_dict = {i + 1: np.array(actions[i].to("cpu")) for i in range(self.n_agents)}
        obs, _, _, _, _ = self.env.step(actions_dict)
        return torch.from_numpy(np.array(list(obs.values())).reshape(self.n_agents, -1)).to(self.device)

    def run(self, n_episodes, out_csv):
        if os.path.exists(out_csv):
            raise SystemExit(f"{out_csv} exists; choose a new file")
        base_fields = ["run", "ckp", "episode", "agent", "tick", "need", "water_level", "food_level", "move_dr",
                       "move_dc", "home_known", "home_dr", "home_dc", "water_known", "water_dr", "water_dc"]
        decoded_fields = []
        for v in self.variables:
            k_n = self.readouts_c[v][0].shape[1]
            for when in ("prev", "now"):
                decoded_fields += [f"decoded_{when}_{v}_c_{i}" for i in range(k_n)]
        fields = base_fields + decoded_fields + gain_columns(self.variables, self.readouts_c)
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        with open(out_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            total = 0
            for ep in range(n_episodes):
                start = time.time()
                rows = self._episode(ep)
                writer.writerows(rows)
                fh.flush()
                total += len(rows)
                if self.debug:
                    print(f"episode {ep}: {total} states so far ({time.time() - start:.1f} s)", flush=True)
        print(f"{total} states -> {out_csv}")

    def _episode(self, ep):
        env_seed = self.collection_seed * EPISODE_SEED_BLOCK + ep
        torch.manual_seed(env_seed)
        obs, _ = self.env.reset(seed=env_seed)
        tiles = np.asarray(self.realm.map.repr)
        water_cells = [tuple(int(v) for v in cell) for cell in np.argwhere(tiles == WATER)]
        water_set = set(water_cells)
        obs_tensor = torch.from_numpy(np.array(list(obs.values())).reshape(self.n_agents, -1)).to(self.device)
        with torch.no_grad():
            actions, _, _, _, state = self.policy(obs_tensor, None)
        positions, vitals, seen = {}, {}, {aid: {} for aid in range(1, self.n_agents + 1)}
        drinks = {aid: DrinkMemory() for aid in range(1, self.n_agents + 1)}
        previous_decoded = {}
        for aid in sorted(self.realm.players):
            player = self.realm.players[aid]
            positions[aid] = (int(player.row.val), int(player.col.val))
            vitals[aid] = self._vitals(aid)
        rows, tick = [], 0
        while True:
            obs_tensor = self._env_step(actions)
            tick += 1
            self.group.update(self.env.env.env.game_state)
            alive = sorted(self.group.alive_agents)
            r_, c_ = np.asarray(self.group.row).reshape(-1), np.asarray(self.group.col).reshape(-1)
            moves = {}
            for k, aid in enumerate(alive):
                before, water_before = positions[aid], vitals[aid][2]
                positions[aid] = (int(r_[k]), int(c_[k]))
                moves[aid] = (positions[aid][0] - before[0], positions[aid][1] - before[1])
                vitals[aid] = self._vitals(aid)
                if vitals[aid][2] > water_before:
                    drinks[aid].drink(tick, before, water_set)
                for r, c in water_cells:
                    if abs(r - positions[aid][0]) <= VIEW_RADIUS and abs(c - positions[aid][1]) <= VIEW_RADIUS:
                        seen[aid][(r, c)] = tick
            with torch.no_grad():
                actions, _, _, _, state = self.policy(obs_tensor, state)
            if not self.env.done:
                for aid in alive:
                    if tick < self.min_age or self.rng.random() >= self.sample_prob:
                        continue
                    rows.append(self._row(ep, aid, tick, moves[aid], vitals[aid], positions[aid], drinks[aid],
                                          seen[aid]))
            if self.env.done:
                break
        return rows

    def _row(self, ep, aid, tick, move, vit, position, drinks, seen):
        x = self._captured["x"][0, aid - 1].cpu().numpy()
        h_prev = self._captured["previous"][0][0, aid - 1].cpu().double().numpy()
        c_prev = self._captured["previous"][1][0, aid - 1].cpu().double().numpy()
        gains, cross, base = step_gains(self.lstm, x, h_prev, c_prev, self.readouts_c, self.readouts_h,
                                        self.variables, self.eps)
        home = drinks.home()
        water_offset, _ = nearest_remembered(seen, position)
        row = {"run": self.run_name, "ckp": self.ckp, "episode": ep, "agent": aid, "tick": tick,
               "need": need_class(vit, self.low_level, self.high_level) or "", "water_level": vit[2],
               "food_level": vit[1], "move_dr": move[0], "move_dc": move[1], "home_known": int(home is not None),
               "home_dr": "" if home is None else home[0][0] - position[0],
               "home_dc": "" if home is None else home[0][1] - position[1],
               "water_known": int(water_offset is not None),
               "water_dr": "" if water_offset is None else water_offset[0],
               "water_dc": "" if water_offset is None else water_offset[1]}
        for v in self.variables:
            w, b, _ = self.readouts_c[v]
            prev_value = np.atleast_1d(c_prev @ w + b)
            for i, value in enumerate(prev_value):
                row[f"decoded_prev_{v}_c_{i}"] = float(value)
            for i, value in enumerate(np.atleast_1d(base[v][0])):
                row[f"decoded_now_{v}_c_{i}"] = float(value)
        for (v, mode, tensor), g in gains.items():
            for i in range(g.shape[0]):
                for j in range(g.shape[1]):
                    row[f"gain_{v}_{mode}_{tensor}_{i}{j}"] = float(g[i, j])
        for (source, target), g in cross.items():
            for i in range(g.shape[0]):
                for j in range(g.shape[1]):
                    row[f"cross_{source}_to_{target}_{i}{j}"] = float(g[i, j])
        return row


def load_readouts(path, variables, steer):
    return {v: load_readout(path, v, steer) for v in variables}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-id", required=True)
    p.add_argument("--ckp", type=int, required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--maps-dir", required=True)
    p.add_argument("--config-path", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--map-seed", type=int, default=None)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--collection-seed", type=int, required=True)
    p.add_argument("--readout", required=True, help="read-outs on c (linear_readout --input c --extra-targets home_water)")
    p.add_argument("--readout-h", required=True, help="read-outs of the same targets on h")
    p.add_argument("--variables", default=",".join(VARIABLES))
    p.add_argument("--steer", choices=("whitened", "dim"), default="whitened")
    p.add_argument("--eps", type=float, required=True, help="perturbation size in decoded units")
    p.add_argument("--sample-prob", type=float, required=True, help="chance a living agent is sampled at a tick")
    p.add_argument("--min-age", type=int, default=8)
    p.add_argument("--low-level", type=int, default=40)
    p.add_argument("--high-level", type=int, default=70)
    p.add_argument("--analysis-seed", type=int, default=0)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    variables = tuple(v for v in args.variables.split(",") if v)
    if not variables or any(v not in VARIABLES for v in variables):
        raise SystemExit(f"--variables must come from {VARIABLES}")
    rollout = DynamicsRollout(
        readouts_c=load_readouts(args.readout, variables, args.steer),
        readouts_h=load_readouts(args.readout_h, variables, args.steer), variables=variables, eps=args.eps,
        sample_prob=args.sample_prob, min_age=args.min_age, low_level=args.low_level, high_level=args.high_level,
        analysis_seed=args.analysis_seed, states_per_life=1, collection_seed=args.collection_seed, fixed_ages=[1],
        obs_history=1, run_name=args.run_id, base_path=args.runs_dir, config_path=args.config_path,
        save_dir=os.path.join(os.path.dirname(os.path.abspath(args.out_csv)), "rollout"),
        maps_path=os.path.join(args.maps_dir, args.run_id, "pool"), debug=args.debug, mode="pool", ckp=args.ckp,
        map_seed=resolve_map_seed(args.config_path, args.map_seed), device=args.device)
    rollout.run(args.episodes, args.out_csv)


if __name__ == "__main__":
    main()
