from ...reinforcement_learning.stat_wrapper import BaseStatWrapper
# import functools
import gymnasium
import copy
import functools
from pettingzoo.utils.env import AgentID
from collections import defaultdict
from nmmo.core.env import Env
from collections import deque

import numpy as np

MASK = [
    True, True, False, False, True,  # 0-4
    True, True, True, True, True,  # 5-9
    False, False, True, True, True,  # 10-14
    True, True, True, True, True,  # 15-19
    True, False, False, False, False,  # 20-24
    False, False, False, False, False,  # 25-29
    False  # 30
]

class RewardWrapper(BaseStatWrapper):
    def __init__(
        # BaseStatWrapper args
        self,
        env,
        eval_mode=False,
        early_stop_agent_num=0,
        stat_prefix=None,
        use_custom_reward=True,
        # Custom reward wrapper args
        # heal_bonus_weight=0,
        # explore_bonus_weight=0,
        # clip_unique_event=3,
        health_weight=0.01,
        no_item=False,
        no_npcs=False,
        base_health=100,
        exploration_weight=0,
        exploration_memory=0,
        exploration_type=None,
        reward_function="diff" # keep_healthy
    ):
        super().__init__(env, eval_mode, early_stop_agent_num, stat_prefix, use_custom_reward)
        self.stat_prefix = stat_prefix
        self.exploration_memory = exploration_memory

        self.base_health = base_health
        # self.heal_bonus_weight = heal_bonus_weight
        # self.explore_bonus_weight = explore_bonus_weight
        # self.clip_unique_event = clip_unique_event

        self.prev_health = None
        self.mask = MASK
        if no_item:
            self.mask[7]=False
        if no_npcs:
            self.mask[1]=False

        self.health_weight = health_weight
        self.exploration_weight = exploration_weight
        self.exploration_type = exploration_type

        if self.exploration_weight:
            self.unexplored_tiles = None
            self.border =self.env.config.MAP_CENTER//2

        if reward_function == "diff":
            self.reward_function = self._diff_reward
        elif reward_function == "keep_healthy":
            self.reward_function = self._keep_healthy_reward


    def _diff_reward(self, health, agent_id):
        # calc changes
        health_change = health - self.prev_health[agent_id]
        # save values
        self.prev_health[agent_id] = health
        return health_change* self.health_weight

    def _keep_healthy_reward(self, health, agent_id):
        rew = 0
        # if in bad state reward continues to decrease
        if health < 50:
            # rew = (health - 50)*4
            # rew *= self.health_weight
            rew = (health - 50)
        if (health - self.prev_health[agent_id]) > 0:
        # else:
            # calc if change is positive, reward for healing
            # rew = float((health - self.prev_health[agent_id]) > 0)
            rew += (float((health - self.prev_health[agent_id]) > 0) * (100-health))


        # save values
        self.prev_health[agent_id] = health

        return rew  * self.health_weight
        # return rew

    # adapt obs_space
    @functools.cached_property
    def observation_space(self):
        # Get the base observation space from the environment
        x = super().observation_space
        def obs_fct(agent: AgentID) -> gymnasium.spaces.Space:
            base_space = copy.deepcopy(x(agent))

            # Remove the "Task" observation, since we're not using it.
            if "Task" in base_space.spaces:
                base_space.spaces.pop("Task")

            # Update "Tile" space by removing the first two columns.
            tile_space = base_space["Tile"]
            # Assuming tile_space is a gym.spaces.Box with shape (rows, cols)
            new_tile_shape = (tile_space.shape[0], tile_space.shape[1] - 2)
            new_tile_low = tile_space.low[:, 2:]
            new_tile_high = tile_space.high[:, 2:]
            base_space["Tile"] = gymnasium.spaces.Box(
                low=new_tile_low,
                high=new_tile_high,
                shape=new_tile_shape,
                dtype=tile_space.dtype
            )

            # Update "Entity" space by applying the self.mask.
            entity_space = base_space["Entity"]
            # Here, sum(MASK) gives the new number of columns.
            new_entity_shape = (entity_space.shape[0], sum(self.mask))
            new_entity_low = entity_space.low[:, self.mask]
            new_entity_high = entity_space.high[:, self.mask]
            base_space["Entity"] = gymnasium.spaces.Box(
                low=new_entity_low,
                high=new_entity_high,
                shape=new_entity_shape,
                dtype=entity_space.dtype
            )

            # Return the updated observation space as a Dict space.
            return gymnasium.spaces.Dict(base_space)
        return obs_fct

    def reset(self, **kwargs):
        """Called at the start of each episode"""
        # print("Reset")
        self.prev_health = {i : self.base_health for i in self.env.possible_agents}
        if self.exploration_weight:
            n = self.env.config.MAP_CENTER+1
            if self.exploration_type == "count":
                self.exploration_counts = {i: np.ones((n, n), dtype=int) for i in self.env.possible_agents}
            elif self.exploration_type == "keep_moving":
                self.exploration_counts = {i: deque(maxlen=self.exploration_memory+1) for i in self.env.possible_agents}
            else:
                self.unexplored_tiles = {i : np.ones((n, n), dtype=bool) for i in self.env.possible_agents}
        self._reset_reward_vars()

        return super().reset(**kwargs)

    def _reset_reward_vars(self):
        self._history = {
            agent_id: {
                "prev_price": 0,
                "prev_moves": [],
            }
            for agent_id in self.env.possible_agents
        }

    """
    @functools.cached_property
    def observation_space(self):
        '''If you modify the shape of features, you need to specify the new obs space'''
        return super().observation_space
    """
    #Took out col and row information, the task embedding, and the unnecessary entity information
    def observation(self, agent_id, agent_obs):
        """Called before observations are returned from the environment

        Use this to define custom featurizers. Changing the space itself requires you to
        define the observation space again (i.e. Gym.spaces.Dict(gym.spaces....))
        """
        # print("check")
        if 'Task' in agent_obs.keys():
            agent_obs.pop('Task')
            agent_obs['Tile'] = agent_obs['Tile'][:, 2:] # check whether format still works
            agent_obs['Entity'] = agent_obs['Entity'][:, self.mask]

        return agent_obs

    def action(self, agent_id, agent_atn):
        """Called before actions are passed from the model to the environment"""
        # Keep track of the previous price and moves for each agent
        # self._history[agent_id]["prev_price"] = agent_atn["Sell"]["Price"]
        # self._history[agent_id]["prev_moves"].append(agent_atn["Move"]["Direction"])
        return agent_atn

    def reward_terminated_truncated_info(self, agent_id, reward, terminated, truncated, info):
        realm = self.env.realm

        if agent_id in realm.players:
            # current health
            health = realm.players[agent_id].health.val
            # if health < 100:
            #     print("check")

            # calc reward
            reward = reward + self.reward_function(health, agent_id)
            # info = {"task": reward}

            if self.exploration_weight:
                r = self.env.realm.players[agent_id].row.val - self.border
                c = self.env.realm.players[agent_id].col.val - self.border
                # assert r >= 0 and c >= 0
                if self.exploration_type == "count":
                    self.exploration_counts[agent_id][r, c] += 1
                    count = self.exploration_counts[agent_id][r, c]
                    reward += self.exploration_weight/np.sqrt(count)
                elif self.exploration_type == "keep_moving":
                    self.exploration_counts[agent_id].append((c, r))
                    o_c, o_r =  self.exploration_counts[agent_id][0]
                    exp_rew = np.sqrt((o_c - c)**2 + (o_r - r)**2) * self.exploration_weight
                    reward += exp_rew
                else:
                    if self.unexplored_tiles[agent_id][r, c]:
                        reward += self.exploration_weight
                        self.unexplored_tiles[agent_id][r, c] = False


        return reward, terminated, truncated, info

class RewEnv(Env):
    def _compute_rewards(self):
        # Initialization
        agents = set(self._current_agents)
        infos = {agent_id: {'task': {}} for agent_id in agents}
        rewards = defaultdict(int)

        # Clean up unnecessary game state, which cause memory leaks
        if self.game_state is not None:
            self.game_state.clear_cache()
            self.game_state = None

        # Compute Rewards and infos
        self.game_state = self._gamestate_generator.generate(self.realm, self.obs)
        # for task in self.tasks:
        #     if agents.intersection(task.assignee):  # evaluate only if the agents are current
        #         task_rewards, task_infos = task.compute_rewards(self.game_state)
        #         for agent_id, reward in task_rewards.items():
        #             if agent_id in agents:
        #                 rewards[agent_id] = rewards.get(agent_id, 0) + reward
        #                 infos[agent_id]['task'][task.name] = task_infos[agent_id]  # include progress, etc.
        #     else:
        #         task.close()  # To prevent memory leak

        # Reward for frozen agents (recon, resurrected, frozen) is 0 because they cannot act
        for agent_id, agent in self.realm.players.items():
            if agent.status.frozen:
                rewards[agent_id] = 0

        # Reward for dead agents is defined by the game
        # NOTE: Resurrected agents are frozen and in the realm.players, so run through
        # self._dead_this_tick to give out the dead reward
        if self.game.assign_dead_reward:
            for agent_id in self._dead_this_tick:
                rewards[agent_id] = -1

        return rewards, infos
