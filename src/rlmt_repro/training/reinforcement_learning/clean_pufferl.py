# ruff: noqa: E722, F841

# Copied from: https://github.com/PufferAI/PufferLib/blob/0.7/clean_pufferl.py
# from pdb import set_trace as T
import os
import random
import time
import uuid

from collections import defaultdict
from datetime import timedelta

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

import pufferlib
import pufferlib.utils
import pufferlib.emulation
import pufferlib.vectorization
import pufferlib.frameworks.cleanrl
import pufferlib.policy_pool

SKIP_LOG_KEYS = ["curriculum/Task_", "env_id"]


def transition_valid(idxs, slots, dones, truncateds):
    """valid[k] is True when sorted buffer element k has a successor step of the same agent life.

    Used with train.lstm_reset. The last element of an agent slot in the buffer has no successor, and an element
    whose own done or truncated flag is set is a terminal observation, so the next element of that slot belongs to
    a new life.
    """
    idx = np.asarray(idxs)
    cur, nxt = idx[:-1], idx[1:]
    terminal = np.asarray(dones)[cur].astype(bool) | np.asarray(truncateds)[cur].astype(bool)
    return (np.asarray(slots)[cur] == np.asarray(slots)[nxt]) & ~terminal


def masked_gae(idxs, valid, rewards, values, dones, gamma, gae_lambda):
    """GAE over the slot-sorted buffer that never crosses an agent slot or a life (advantage 0 where invalid).

    Rewards and done flags stored with element j belong to the transition into j. A truncated successor is
    bootstrapped with its value; a terminated one is not.
    """
    idx = np.asarray(idxs)
    advantages = np.zeros(len(idx) - 1, dtype=np.float32)
    lastgaelam = 0.0
    for k in reversed(range(len(idx) - 1)):
        if not valid[k]:
            lastgaelam = 0.0
            continue
        i, j = idx[k], idx[k + 1]
        nonterminal = 1.0 - float(dones[j])
        delta = rewards[j] + gamma * values[j] * nonterminal - values[i]
        lastgaelam = delta + gamma * gae_lambda * nonterminal * lastgaelam
        advantages[k] = lastgaelam
    return advantages


def recompute_with_resets(agent, obs, actions, stored_h, stored_c, use_stored):
    """Log-probabilities, entropies and values for (rows, T) sequences with recurrent resets.

    stored_h / stored_c (rows, T, layers, hidden) hold the rollout state before each step. use_stored (rows, T) marks
    steps whose input state is the stored one (segment start, new life, switch of agent slot); elsewhere the state
    is carried over from the previous step, so gradients flow through time within a segment.
    """
    wrapper, base = agent.policy, agent.policy.policy
    rows, steps = obs.shape[:2]
    hidden, lookup = base.encode_observations(obs.reshape(rows * steps, *obs.shape[2:]))
    hidden = hidden.view(rows, steps, -1)
    h = stored_h[:, 0].transpose(0, 1).contiguous()
    c = stored_c[:, 0].transpose(0, 1).contiguous()
    outs = []
    for t in range(steps):
        if t > 0:
            u = use_stored[:, t].view(1, rows, 1)
            h = torch.where(u, stored_h[:, t].transpose(0, 1), h).contiguous()  # cuDNN needs contiguous states
            c = torch.where(u, stored_c[:, t].transpose(0, 1), c).contiguous()  # (non-contiguous with 2+ layers)
        out, (h, c) = wrapper.recurrent(hidden[:, t].unsqueeze(0), (h, c))
        outs.append(out[0])
    logits, value = base.decode_actions(torch.stack(outs, dim=1).reshape(rows * steps, -1), lookup)
    _, logprob, entropy = pufferlib.frameworks.cleanrl.sample_logits(logits, action=actions.contiguous())
    return logprob, entropy, value


def masked_mean(x, w):
    return x.mean() if w is None else (x * w).sum() / w.sum().clamp(min=1.0)


@pufferlib.dataclass
class Performance:
    total_uptime = 0
    total_updates = 0
    total_global_step = 0
    total_agent_steps = 0
    epoch_time = 0
    epoch_sps = 0
    env_time = 0
    env_sps = 0
    inference_time = 0
    inference_sps = 0
    train_time = 0
    train_sps = 0
    train_memory = 0
    train_pytorch_memory = 0
    misc_time = 0


@pufferlib.dataclass
class Losses:
    policy_loss = 0
    value_loss = 0
    entropy = 0
    old_approx_kl = 0
    approx_kl = 0
    clipfrac = 0
    explained_variance = 0
    recompute_max_abs_logratio = 0
    valid_fraction = 0


@pufferlib.dataclass
class Charts:
    global_step = 0
    SPS = 0
    learning_rate = 0
    agent_step = 0
    agent_SPS = 0


def create(
    self: object = None,
    config: pufferlib.namespace = None,
    exp_name: str = None,
    track: bool = False,
    # Agent
    agent: nn.Module = None,
    agent_creator: callable = None,
    agent_kwargs: dict = None,
    # Environment
    env_creator: callable = None,
    env_creator_kwargs: dict = None,
    vectorization: ... = pufferlib.vectorization.Serial,
    # Evaluation or replay mode
    eval_mode: bool = False,
    eval_model_path: str = None,
    # Policy Pool options
    policy_selector: callable = None,
):
    if config is None:
        config = pufferlib.args.CleanPuffeRL()

    if exp_name is None:
        exp_name = str(uuid.uuid4())[:8]

    wandb = None
    if track:
        import wandb

    start_time = time.time()
    # Random streams (python, numpy, torch, the environments) are seeded per seed and resume point (run_seed): a job
    # that resumes a run continues from the saved update with streams of its own instead of replaying update 0's.
    path = os.path.join(config.data_dir, exp_name)
    trainer_path = os.path.join(path, "trainer_state.pt")
    resume_state = torch.load(trainer_path, weights_only=True) if os.path.exists(trainer_path) else {}
    seed = run_seed(config.seed, resume_state.get("update", 0), config.num_envs)
    seed_everything(seed, config.torch_deterministic)
    total_updates = config.total_timesteps // config.batch_size
    # Learning-rate annealing is scheduled over total_updates; stop_update ends training earlier without
    # changing that schedule. null in the config trains to total_updates.
    stop_update = total_updates if config.stop_update is None else config.stop_update
    if not 0 < stop_update <= total_updates:
        raise ValueError(f"stop_update {stop_update} must be in (0, {total_updates}]")
    if not eval_mode and any(k != 0 for k in config.pool_kernel):
        raise ValueError("train.pool_kernel with opponent policies (ids > 0) is not supported: pufferlib's policy store "
                         "would load saved checkpoints as opponents with torch's weights_only default; use [0]")
    if not hasattr(config, "lstm_reset"):
        raise ValueError("Set train.lstm_reset: true resets the recurrent state at episode boundaries, "
                         "false keeps the behaviour of the published runs")
    # train.memoryless (2026-10-04): the memoryless control. The recurrent state is reset before every step, in the
    # rollout and in the update, through the same machinery that resets it at life starts - so the network, its size
    # and its training are those of the recurrent agent and only the carry-over between steps is gone. Absent in a
    # config means false, which is what every run before this date trained with.
    if getattr(config, "memoryless", False) and not config.lstm_reset:
        raise ValueError("train.memoryless resets the state through the lstm_reset machinery; set lstm_reset: true")

    device = config.device

    # Create environments, agent, and optimizer
    init_profiler = pufferlib.utils.Profiler(memory=True)
    with init_profiler:
        pool = vectorization(
            env_creator,
            env_kwargs=env_creator_kwargs,
            num_envs=config.num_envs,
            envs_per_worker=config.envs_per_worker,
            envs_per_batch=config.envs_per_batch,
            env_pool=config.env_pool,
            mask_agents=True,
        )

    obs_shape = pool.single_observation_space.shape
    atn_shape = pool.single_action_space.shape
    num_agents = pool.agents_per_env
    total_agents = num_agents * config.num_envs

    # Resume state (loaded above, before seeding): optimizer state and counters
    if resume_state:
        model_path = os.path.join(path, resume_state["model_name"])
        agent = torch.load(model_path, map_location=device, weights_only=False)
        print(
            f'Resumed from update {resume_state["update"]} '
            f'with policy {resume_state["model_name"]}; random streams seeded with {seed}'
        )
    else:
        agent = pufferlib.emulation.make_object(
            agent, agent_creator, [pool.driver_env], agent_kwargs
        )

    global_step = resume_state.get("global_step", 0)
    agent_step = resume_state.get("agent_step", 0)
    update = resume_state.get("update", 0)

    optimizer = optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)

    uncompiled_agent = agent  # Needed to save the model
    if config.compile:
        agent = torch.compile(agent, mode=config.compile_mode)

    if config.verbose:
        n_params = sum(p.numel() for p in agent.parameters() if p.requires_grad)
        print(f"Model Size: {n_params//1000} K parameters")
        print(f"Obs size: {obs_shape[0]} -- {pool.driver_env.obs_sz}")

    opt_state = resume_state.get("optimizer_state_dict", None)
    if opt_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])

    # Create policy pool
    pool_agents = num_agents * pool.envs_per_batch
    pool_path = eval_model_path if eval_mode else path
    if policy_selector is None:
        policy_selector = pufferlib.policy_pool.RandomPolicySelector(seed)
    policy_pool = pufferlib.policy_pool.PolicyPool(
        agent,
        pool_agents,
        atn_shape,
        device,
        pool_path,
        config.pool_kernel,
        policy_selector,
    )

    # Allocate Storage
    storage_profiler = pufferlib.utils.Profiler(memory=True, pytorch_memory=True).start()
    next_lstm_state = []
    pool.async_reset(seed)
    next_lstm_state = None
    if hasattr(agent, "lstm"):
        shape = (agent.lstm.num_layers, total_agents, agent.lstm.hidden_size)
        next_lstm_state = (
            torch.zeros(shape).to(device),
            torch.zeros(shape).to(device),
        )
    obs = torch.zeros(config.batch_size + 1, *obs_shape)
    actions = torch.zeros(config.batch_size + 1, *atn_shape, dtype=int)
    logprobs = torch.zeros(config.batch_size + 1)
    rewards = torch.zeros(config.batch_size + 1)
    dones = torch.zeros(config.batch_size + 1)
    truncateds = torch.zeros(config.batch_size + 1)
    values = torch.zeros(config.batch_size + 1)

    obs_ary = np.asarray(obs)
    actions_ary = np.asarray(actions)
    logprobs_ary = np.asarray(logprobs)
    rewards_ary = np.asarray(rewards)
    dones_ary = np.asarray(dones)
    truncateds_ary = np.asarray(truncateds)
    values_ary = np.asarray(values)

    # train.lstm_reset: rollout state before each forward pass, life starts and agent slots per stored step
    lstm_h_ary = lstm_c_ary = starts_ary = slot_ary = reset_next = None
    if config.lstm_reset and next_lstm_state is not None:
        layers, hidden = agent.lstm.num_layers, agent.lstm.hidden_size
        lstm_h_ary = np.zeros((config.batch_size + 1, layers, hidden), dtype=np.float32)
        lstm_c_ary = np.zeros((config.batch_size + 1, layers, hidden), dtype=np.float32)
        starts_ary = np.zeros(config.batch_size + 1, dtype=bool)
        slot_ary = np.zeros(config.batch_size + 1, dtype=np.int64)
        reset_next = np.zeros(total_agents, dtype=bool)

    storage_profiler.stop()

    # "charts/actions": wandb.Histogram(b_actions.cpu().numpy()),
    init_performance = pufferlib.namespace(
        init_time=time.time() - start_time,
        init_env_time=init_profiler.elapsed,
        init_env_memory=init_profiler.memory,
        tensor_memory=storage_profiler.memory,
        tensor_pytorch_memory=storage_profiler.pytorch_memory,
    )

    return pufferlib.namespace(
        self,
        # Agent, Optimizer, and Environment
        config=config,
        pool=pool,
        agent=agent,
        uncompiled_agent=uncompiled_agent,
        optimizer=optimizer,
        policy_pool=policy_pool,
        # Logging
        exp_name=exp_name,
        wandb=wandb,
        learning_rate=config.learning_rate,
        losses=Losses(),
        init_performance=init_performance,
        performance=Performance(),
        # Storage
        sort_keys=[],
        next_lstm_state=next_lstm_state,
        obs=obs,
        actions=actions,
        logprobs=logprobs,
        rewards=rewards,
        dones=dones,
        values=values,
        obs_ary=obs_ary,
        actions_ary=actions_ary,
        logprobs_ary=logprobs_ary,
        rewards_ary=rewards_ary,
        dones_ary=dones_ary,
        truncateds_ary=truncateds_ary,
        values_ary=values_ary,
        # Misc
        total_updates=total_updates,
        stop_update=stop_update,
        seed=seed,
        lstm_h_ary=lstm_h_ary,
        lstm_c_ary=lstm_c_ary,
        starts_ary=starts_ary,
        slot_ary=slot_ary,
        reset_next=reset_next,
        update=update,
        global_step=global_step,
        agent_step=agent_step,
        device=device,
        start_time=start_time,
        eval_mode=eval_mode,
    )


@pufferlib.utils.profile
def evaluate(data):
    config = data.config
    # TODO: Handle update on resume
    if data.wandb is not None and data.performance.total_uptime > 0:
        data.wandb.log(
            {
                "agent_SPS": data.agent_SPS,
                "mean_reward": data.reward,
                "mean_return": data.mean_return,
                "agent_step": data.agent_step,
                "global_step": data.global_step,
                "learning_rate": data.optimizer.param_groups[0]["lr"],
                **{f"losses/{k}": v for k, v in data.losses.items()},
                **{f"performance/{k}": v for k, v in data.performance.items()},
                **{f"{k}": v for k, v in data.stats.items()},  # comes with stats/ prefix
                **{
                    f"skillrank/{policy}": elo
                    for policy, elo in data.policy_pool.ranker.ratings.items()
                },
            }
        )

    # update_policies() changes the policy id (in kernel) - policy mapping
    # It's good for training but not wanted for replay or evaluation, so we skip it
    if not data.eval_mode:
        data.policy_pool.update_policies()

    # Track cumulative episode returns for each environment/agents
    number = data.next_lstm_state[0].shape[1]
    episode_returns = {env_id: 0.0 for env_id in range(number)}  # Assuming N environments
    env_started = {env_id: False for env_id in range(number)}
    completed_returns = []


    # performance = defaultdict(list)
    env_profiler = pufferlib.utils.Profiler()
    inference_profiler = pufferlib.utils.Profiler()
    eval_profiler = pufferlib.utils.Profiler(memory=True, pytorch_memory=True).start()
    misc_profiler = pufferlib.utils.Profiler()

    ptr = step = padded_steps_collected = agent_steps_collected = 0
    infos = defaultdict(lambda: defaultdict(list))
    while True:
        step += 1
        if ptr == config.batch_size + 1:
            break

        with env_profiler:
            o, r, d, t, i, env_id, mask = data.pool.recv()
            life_ended = np.asarray(d, dtype=bool).reshape(-1) | np.asarray(t, dtype=bool).reshape(-1)

        for env, reward, done in zip(env_id, r, d):
            if not env_started[env]:
                if done:  # First reset detected
                    env_started[env] = True
                continue  # Skip updates until reset
            episode_returns[env] += reward  # Accumulate reward after first reset

            if done:  # If episode terminates, store return
                completed_returns.append(episode_returns[env])
                episode_returns[env] = 0.0  # Reset return for next episode

        with misc_profiler:
            i = data.policy_pool.update_scores(i, "return")
            # TODO: Update this for policy pool
            for ii, ee in zip(i["learner"], env_id):
                ii["env_id"] = ee
                # print("check")

        with inference_profiler, torch.no_grad():
            o = torch.as_tensor(o)
            r = torch.as_tensor(r).float().to(data.device).view(-1)
            d = torch.as_tensor(d).float().to(data.device).view(-1)

            agent_steps_collected += sum(mask)
            padded_steps_collected += len(mask)

            # Multiple policies will not work with new envpool
            next_lstm_state = data.next_lstm_state
            if next_lstm_state is not None:
                next_lstm_state = (
                    next_lstm_state[0][:, env_id],
                    next_lstm_state[1][:, env_id],
                )
                if config.lstm_reset:
                    # A slot starts a new life after its agent terminated or was truncated and stays at zero while
                    # padded (agent absent); the state is zeroed before the forward pass.
                    # Bookkeeping in NumPy: small CPU torch ops per step slowed the whole rollout about 2x.
                    mask_np = np.asarray(mask, dtype=bool)
                    starts = data.reset_next[env_id] | ~mask_np
                    if getattr(config, "memoryless", False):
                        starts = np.ones_like(mask_np)  # every step starts from the zero state
                    keep = torch.from_numpy((~starts).astype(np.float32)).to(next_lstm_state[0].device).view(1, -1, 1)
                    next_lstm_state = (next_lstm_state[0] * keep, next_lstm_state[1] * keep)
                    pre_h = next_lstm_state[0].cpu().numpy()
                    pre_c = next_lstm_state[1].cpu().numpy()

            actions, logprob, value, next_lstm_state = data.policy_pool.forwards(
                o.to(data.device), next_lstm_state
            )

            if next_lstm_state is not None:
                h, c = next_lstm_state
                data.next_lstm_state[0][:, env_id] = h
                data.next_lstm_state[1][:, env_id] = c
                if config.lstm_reset:
                    # A padded step also advances the state (from zero), so the first real step after padding
                    # (the reset observation of the next episode) must start from zero as well.
                    data.reset_next[env_id] = life_ended | ~mask_np

            value = value.flatten()

        with misc_profiler:
            actions = actions.cpu().numpy()

            # Index alive mask with policy pool idxs...
            # TODO: Find a way to avoid having to do this
            learner_mask = torch.Tensor(mask * data.policy_pool.mask)

            # Ensure indices do not exceed batch size
            indices = torch.where(learner_mask)[0][: config.batch_size - ptr + 1].numpy()
            end = ptr + len(indices)

            # Batch indexing
            data.obs_ary[ptr:end] = o.cpu().numpy()[indices]
            data.values_ary[ptr:end] = value.cpu().numpy()[indices]
            data.actions_ary[ptr:end] = actions[indices]
            data.logprobs_ary[ptr:end] = logprob.cpu().numpy()[indices]
            data.rewards_ary[ptr:end] = r.cpu().numpy()[indices]
            data.dones_ary[ptr:end] = d.cpu().numpy()[indices]
            if config.lstm_reset and data.lstm_h_ary is not None:
                data.truncateds_ary[ptr:end] = np.asarray(t, dtype=float).reshape(-1)[indices]
                data.lstm_h_ary[ptr:end] = pre_h[:, indices].transpose(1, 0, 2)
                data.lstm_c_ary[ptr:end] = pre_c[:, indices].transpose(1, 0, 2)
                data.starts_ary[ptr:end] = starts[indices]
                data.slot_ary[ptr:end] = np.asarray(env_id)[indices]
            data.sort_keys.extend([(env_id[i], step) for i in indices])

            # Update pointer
            ptr += len(indices)

            for policy_name, policy_i in i.items():
                for agent_i in policy_i:
                    for name, dat in unroll_nested_dict(agent_i):
                        infos[policy_name][name].append(dat)

        with env_profiler:
            data.pool.send(actions)

    eval_profiler.stop()


    if completed_returns:  # Only log if we completed episodes
        mean_return = sum(completed_returns) / len(completed_returns)
        completed_returns.clear()  # Clear after logging
    else:
        mean_return = None  # No completed episodes yet

    data.mean_return = mean_return
    data.agent_step += agent_steps_collected
    data.global_step += padded_steps_collected
    data.reward = float(torch.mean(data.rewards))
    data.SPS = int(padded_steps_collected / eval_profiler.elapsed)
    data.agent_SPS = int(agent_steps_collected / eval_profiler.elapsed)

    perf = data.performance
    perf.total_uptime = int(time.time() - data.start_time)
    perf.total_global_step = data.global_step
    perf.total_agent_steps = data.agent_step
    perf.env_time = env_profiler.elapsed
    perf.env_sps = int(agent_steps_collected / env_profiler.elapsed)
    perf.inference_time = inference_profiler.elapsed
    perf.inference_sps = int(padded_steps_collected / inference_profiler.elapsed)
    perf.eval_time = eval_profiler.elapsed
    perf.eval_sps = int(agent_steps_collected / eval_profiler.elapsed)
    perf.eval_memory = eval_profiler.end_mem
    perf.eval_pytorch_memory = eval_profiler.end_torch_mem
    perf.misc_time = misc_profiler.elapsed

    data.stats = {}

    # Get stats only from the learner
    for k, v in infos["learner"].items():
        try:  # TODO: Better checks on log data types
            # Skip the unnecessary info from the stats
            if not any(skip in k for skip in SKIP_LOG_KEYS):
                data.stats[k] = np.mean(v)
        except:
            continue

    if config.verbose:
        print_dashboard(data.stats, data.init_performance, data.performance)

    return data.stats, infos


@pufferlib.utils.profile
def train(data):
    if done_training(data):
        raise RuntimeError(f"Stop update {data.stop_update} already reached")

    config = data.config
    # assert data.num_steps % bptt_horizon == 0, "num_steps must be divisible by bptt_horizon"
    train_profiler = pufferlib.utils.Profiler(memory=True, pytorch_memory=True)
    train_profiler.start()

    if config.anneal_lr:
        frac = 1.0 - (data.update - 1.0) / data.total_updates
        lrnow = frac * config.learning_rate
        data.optimizer.param_groups[0]["lr"] = lrnow

    num_minibatches = config.batch_size // config.bptt_horizon // config.batch_rows
    idxs = sorted(range(len(data.sort_keys)), key=data.sort_keys.__getitem__)
    data.sort_keys = []
    b_idxs = (
        torch.Tensor(idxs)
        .long()[:-1]
        .reshape(config.batch_rows, num_minibatches, config.bptt_horizon)
        .transpose(0, 1)
    )

    # bootstrap value if not done
    reset_mode = config.lstm_reset and data.lstm_h_ary is not None
    with torch.no_grad():
        if reset_mode:
            valid = transition_valid(idxs, data.slot_ary, data.dones_ary, data.truncateds_ary)
            advantages = torch.as_tensor(masked_gae(idxs, valid, data.rewards_ary, data.values_ary, data.dones_ary,
                                                    config.gamma, config.gae_lambda), device=data.device)
        else:
            advantages = torch.zeros(config.batch_size, device=data.device)
            lastgaelam = 0
            for t in reversed(range(config.batch_size)):
                i, i_nxt = idxs[t], idxs[t + 1]
                nextnonterminal = 1.0 - data.dones[i_nxt]
                nextvalues = data.values[i_nxt]
                delta = (
                    data.rewards[i_nxt] + config.gamma * nextvalues * nextnonterminal - data.values[i]
                )
                advantages[t] = lastgaelam = (
                    delta + config.gamma * config.gae_lambda * nextnonterminal * lastgaelam
                )

    # Flatten the batch
    data.b_obs = b_obs = torch.Tensor(data.obs_ary[b_idxs])
    b_actions = torch.Tensor(data.actions_ary[b_idxs]).to(data.device, non_blocking=True)
    b_logprobs = torch.Tensor(data.logprobs_ary[b_idxs]).to(data.device, non_blocking=True)
    b_dones = torch.Tensor(data.dones_ary[b_idxs]).to(data.device, non_blocking=True)
    b_values = torch.Tensor(data.values_ary[b_idxs]).to(data.device, non_blocking=True)
    b_advantages = advantages.reshape(
        config.batch_rows, num_minibatches, config.bptt_horizon
    ).transpose(0, 1)
    b_returns = b_advantages + b_values

    # Optimizing the policy and value network
    train_time = time.time()
    pg_losses, entropy_losses, v_losses, clipfracs, old_kls, kls = [], [], [], [], [], []
    mb_obs_buffer = torch.zeros_like(b_obs[0], pin_memory=(data.device == "cuda"))

    b_stored = b_valid = None
    if reset_mode:
        b_np = b_idxs.numpy()
        use_stored = data.starts_ary[b_np].copy()
        slots = data.slot_ary[b_np]
        use_stored[..., 1:] |= slots[..., 1:] != slots[..., :-1]
        use_stored[..., 0] = True
        b_stored = (data.lstm_h_ary[b_np], data.lstm_c_ary[b_np], use_stored)
        b_valid = torch.as_tensor(valid).reshape(
            config.batch_rows, num_minibatches, config.bptt_horizon).transpose(0, 1)
    first_minibatch = True
    for epoch in range(config.update_epochs):
        lstm_state = None
        for mb in range(num_minibatches):
            mb_obs_buffer.copy_(b_obs[mb], non_blocking=True)
            mb_obs = mb_obs_buffer.to(data.device, non_blocking=True)
            # mb_obs = b_obs[mb].to(data.device, non_blocking=True)
            mb_actions = b_actions[mb].contiguous()
            mb_values = b_values[mb].reshape(-1)
            mb_advantages = b_advantages[mb].reshape(-1)
            mb_returns = b_returns[mb].reshape(-1)

            if hasattr(data.agent, "lstm") and b_stored is not None:
                newlogprob, entropy, newvalue = recompute_with_resets(
                    data.uncompiled_agent, mb_obs, mb_actions,
                    torch.as_tensor(b_stored[0][mb]).to(data.device),
                    torch.as_tensor(b_stored[1][mb]).to(data.device),
                    torch.as_tensor(b_stored[2][mb]).to(data.device),
                )
            elif hasattr(data.agent, "lstm"):
                _, newlogprob, entropy, newvalue, lstm_state = data.agent(
                    mb_obs, state=lstm_state, action=mb_actions
                )
                lstm_state = (lstm_state[0].detach(), lstm_state[1].detach())
            else:
                _, newlogprob, entropy, newvalue = data.agent(
                    mb_obs.reshape(-1, *data.pool.single_observation_space.shape),
                    action=mb_actions,
                )

            logratio = newlogprob - b_logprobs[mb].reshape(-1)
            if first_minibatch:
                # Weights are still those of the rollout, so recomputed log-probabilities should equal the stored ones.
                data.losses.recompute_max_abs_logratio = logratio.detach().abs().max().item()
                if config.verbose:
                    print(f"[update {data.update}] recompute max |logratio| {data.losses.recompute_max_abs_logratio:.2e}")
                first_minibatch = False
            ratio = logratio.exp()

            with torch.no_grad():
                # calculate approx_kl http://joschu.net/blog/kl-approx.html
                old_approx_kl = (-logratio).mean()
                old_kls.append(old_approx_kl.item())
                approx_kl = ((ratio - 1) - logratio).mean()
                kls.append(approx_kl.item())
                clipfracs += [((ratio - 1.0).abs() > config.clip_coef).float().mean().item()]

            mb_advantages = mb_advantages.reshape(-1)
            w = None if b_valid is None else b_valid[mb].reshape(-1).to(data.device, torch.float32)
            if config.norm_adv:
                if w is None:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )
                else:
                    n_valid = w.sum().clamp(min=2.0)
                    adv_mean = (mb_advantages * w).sum() / n_valid
                    adv_std = torch.sqrt((((mb_advantages - adv_mean) ** 2) * w).sum() / (n_valid - 1))
                    mb_advantages = (mb_advantages - adv_mean) / (adv_std + 1e-8) * w

            # Policy loss
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(
                ratio, 1 - config.clip_coef, 1 + config.clip_coef
            )
            pg_loss = masked_mean(torch.max(pg_loss1, pg_loss2), w)
            pg_losses.append(pg_loss.item())

            # Value loss
            newvalue = newvalue.view(-1)
            if config.clip_vloss:
                v_loss_unclipped = (newvalue - mb_returns) ** 2
                v_clipped = mb_values + torch.clamp(
                    newvalue - mb_values,
                    -config.vf_clip_coef,
                    config.vf_clip_coef,
                )
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * masked_mean(v_loss_max, w)
            else:
                v_loss = 0.5 * masked_mean((newvalue - mb_returns) ** 2, w)
            v_losses.append(v_loss.item())

            entropy_loss = masked_mean(entropy, w)
            entropy_losses.append(entropy_loss.item())

            loss = pg_loss - config.ent_coef * entropy_loss + v_loss * config.vf_coef
            data.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(data.agent.parameters(), config.max_grad_norm)
            data.optimizer.step()

        if config.target_kl is not None:
            if approx_kl > config.target_kl:
                break

    train_profiler.stop()
    y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
    if b_valid is not None:
        keep = b_valid.numpy().astype(bool)
        y_pred, y_true = y_pred[keep], y_true[keep]
        data.losses.valid_fraction = float(keep.mean())
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

    losses = data.losses
    losses.policy_loss = np.mean(pg_losses)
    losses.value_loss = np.mean(v_losses)
    losses.entropy = np.mean(entropy_losses)
    losses.old_approx_kl = np.mean(old_kls)
    losses.approx_kl = np.mean(kls)
    losses.clipfrac = np.mean(clipfracs)
    losses.explained_variance = explained_var

    perf = data.performance
    perf.total_uptime = int(time.time() - data.start_time)
    perf.total_updates = data.update + 1
    perf.train_time = time.time() - train_time
    perf.train_sps = int(config.batch_size / perf.train_time)
    perf.train_memory = train_profiler.end_mem
    perf.train_pytorch_memory = train_profiler.end_torch_mem
    perf.epoch_time = perf.eval_time + perf.train_time
    perf.epoch_sps = int(config.batch_size / perf.epoch_time)

    if config.verbose:
        print_dashboard(data.stats, data.init_performance, data.performance)

    data.update += 1
    write_progress(data)
    if data.update % config.checkpoint_interval == 0 or done_training(data):
        save_checkpoint(data)


def close(data):
    data.pool.close()

    if data.wandb is not None:
        artifact_name = f"{data.exp_name}_model"
        artifact = data.wandb.Artifact(artifact_name, type="model")
        model_path = save_checkpoint(data)
        artifact.add_file(model_path)
        data.wandb.run.log_artifact(artifact)
        data.wandb.finish()


def done_training(data):
    return data.update >= data.stop_update


def write_progress(data):
    """Heartbeat for the cluster job script: <data_dir>/<run>/progress.txt holds the number of completed updates and
    is rewritten after every update, so a run whose file stops changing is stuck."""
    path = os.path.join(data.config.data_dir, data.exp_name)
    os.makedirs(path, exist_ok=True)
    progress_path = os.path.join(path, "progress.txt")
    with open(progress_path + ".tmp", "w") as fh:
        fh.write(f"update {data.update} agent_step {data.agent_step} time {time.time():.0f}\n")
    os.replace(progress_path + ".tmp", progress_path)


def save_checkpoint(data):
    path = os.path.join(data.config.data_dir, data.exp_name)
    if not os.path.exists(path):
        os.makedirs(path)

    model_name = f"model_{data.update:06d}.pt"
    model_path = os.path.join(path, model_name)

    # Already saved
    if os.path.exists(model_path):
        return model_path

    torch.save(data.uncompiled_agent, model_path)

    state = {
        "optimizer_state_dict": data.optimizer.state_dict(),
        "global_step": data.global_step,
        "agent_step": data.agent_step,
        "update": data.update,
        "model_name": model_name,
        "job_seed": data.seed,  # seed of the random streams of the job that saved this state (run_seed)
    }

    if data.wandb:
        state["exp_name"] = data.exp_name

    state_path = os.path.join(path, "trainer_state.pt")
    torch.save(state, state_path + ".tmp")
    os.rename(state_path + ".tmp", state_path)

    if data.config.verbose:
        print(f"Model saved to {model_path}")

    return model_path


SEED_STRIDE, WORKER_STRIDE = 10_000_000, 100


def run_seed(seed, update, num_envs):
    """Seed of the random streams of a job that starts at `update`: seed * SEED_STRIDE + update * WORKER_STRIDE.

    PufferLib seeds environment worker w with (seed + w), so with the configured seed directly, consecutive seeds
    share all but one environment stream (seed 2, worker 0 = seed 1, worker 1), and a resumed job replays the streams
    of update 0. Spacing seeds by SEED_STRIDE and resume points by WORKER_STRIDE keeps every worker stream distinct
    across seeds and resume points for up to WORKER_STRIDE workers and SEED_STRIDE / WORKER_STRIDE updates; the
    result stays below numpy's 2**32 limit for seeds below 429.
    """
    if not 0 < num_envs <= WORKER_STRIDE:
        raise ValueError(f"num_envs must be in (0, {WORKER_STRIDE}] for distinct environment streams, got {num_envs}")
    if not 0 <= update < SEED_STRIDE // WORKER_STRIDE:
        raise ValueError(f"update {update} outside [0, {SEED_STRIDE // WORKER_STRIDE}) for distinct resume seeds")
    derived = seed * SEED_STRIDE + update * WORKER_STRIDE
    if seed < 0 or derived + num_envs >= 2 ** 32:
        raise ValueError(f"train.seed {seed} gives seed {derived}, outside numpy's range [0, 2**32)")
    return derived


def seed_everything(seed, torch_deterministic):
    random.seed(seed)
    np.random.seed(seed)
    if seed is not None:
        torch.manual_seed(seed)

    # NOTE: Deterministic torch operations tend to have worse performance than nondeterministic ones
    # https://pytorch.org/docs/2.1/generated/torch.use_deterministic_algorithms.html
    if torch_deterministic:
        torch.backends.cudnn.deterministic = torch_deterministic
        # os env var CUBLAS_WORKSPACE_CONFIG was set to :4096:8
        # See https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
        torch.use_deterministic_algorithms(torch_deterministic)
        # With torch >= 2.2, check also https://pytorch.org/docs/2.2/deterministic.html
        # torch.utils.deterministic.fill_uninitialized_memory = torch_deterministic


def unroll_nested_dict(d):
    if not isinstance(d, dict):
        return d

    for k, v in d.items():
        if isinstance(v, dict):
            for k2, v2 in unroll_nested_dict(v):
                yield f"{k}/{k2}", v2
        else:
            yield k, v


def print_dashboard(stats, init_performance, performance):
    output = []
    data = {**init_performance, **performance}
    #  Only show these stats in the dashboard
    if "length" in stats:
        data["length"] = stats["length"]

    grouped_data = defaultdict(dict)

    for k, v in data.items():
        if k == "total_uptime":
            v = timedelta(seconds=v)
        if "memory" in k:
            v = pufferlib.utils.format_bytes(v)
        elif "time" in k:
            try:
                v = f"{v:.2f} s"
            except:
                pass

        first_word, *rest_words = k.split("_")
        rest_words = " ".join(rest_words).title()

        grouped_data[first_word][rest_words] = v

    for main_key, sub_dict in grouped_data.items():
        output.append(f"{main_key.title()}")
        for sub_key, sub_value in sub_dict.items():
            output.append(f"    {sub_key}: {sub_value}")

    print("\033c", end="")
    print("\n".join(output))
    time.sleep(1 / 20)

# def compute_mean_return(rewards, dones, gamma):
#     """Compute the mean episode return from a sequence of rewards and done flags."""
#     episode_returns = []
#     episode_return = 0.0
#     # Process each reward in order.
#     for r, done in zip(rewards, dones):
#         episode_return = episode_return * gamma + r  # accumulate discounted reward
#         if done:  # episode ends, record the return and reset
#             episode_returns.append(episode_return)
#             episode_return = 0.0
#     # Optionally, if an episode did not end, you can add the partial return.
#     if episode_returns:
#         return np.mean(episode_returns)
#     else:
#         return episode_return
