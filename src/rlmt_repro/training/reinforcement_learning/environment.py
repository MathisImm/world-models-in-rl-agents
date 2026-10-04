from argparse import Namespace
from pathlib import Path

import nmmo
import nmmo.core.config as nc
import nmmo.core.game_api as ng
import pufferlib
import pufferlib.emulation
from nmmo.core.terrain import MapGenerator

from pettingzoo.utils.wrappers.base_parallel import BaseParallelWrapper
from syllabus.core import PettingZooMultiProcessingSyncWrapper as SyllabusSyncWrapper

from ..syllabus_wrapper import SyllabusTaskWrapper

from ..agent_zoo.basic.reward_wrapper import RewEnv

BASELINE_CURRICULUM = str(
    Path(__file__).resolve().parents[1] / "curriculum_generation" / "curriculum_with_embedding.pkl"
)

class AdaptedConfig(
    nc.Medium,
    nc.Terrain,
    nc.Resource,
    nc.Combat,
    nc.NPC,
    nc.Progression,
    nc.Item,
    nc.Equipment,
    nc.Profession,
    nc.Exchange,
):
    """Configuration for Neural MMO with adapted settings from environment arguments."""

    def __init__(self, env_args: Namespace):
        super().__init__()

        # Core environment settings
        self.set("PROVIDE_ACTION_TARGETS", True)
        self.set("PROVIDE_NOOP_ACTION_TARGET", True)
        self.set("MAP_FORCE_GENERATION", getattr(env_args, 'map_force_generation', False))
        self.set("MAP_GENERATE_PREVIEWS", getattr(env_args, 'map_generate_previews', False))
        self.set("TERRAIN_FLIP_SEED", getattr(env_args, "terrain_flip_seed", False))
        self.set("DATA_GEN", getattr(env_args, 'data_gen', False))

        self.set("HORIZON", getattr(env_args, 'max_episode_length', None))

        # Map configuration
        self.set("PATH_MAPS", getattr(env_args, 'maps_path', None))
        self.set("MAP_N", getattr(env_args, 'num_maps', None))
        self.set("MAP_CENTER", getattr(env_args, 'map_center', None))
        self.set("MAP_SIZE", getattr(env_args, 'map_size', None))

        # Agent and NPC settings
        self.set("PLAYER_N", getattr(env_args, 'num_agents', None))
        self.set("NPC_N", getattr(env_args, 'num_npcs', None))
        self.set("NPC_LEVEL_MAX", getattr(env_args, 'npc_level_max', None))
        self.set("PLAYER_VISION_RADIUS", getattr(env_args, 'player_vision_radius', 7))
        self.set("PLAYER_N_OBS", getattr(env_args, 'player_n_obs', 100))
        self.set("TASK_EMBED_DIM", getattr(env_args, 'task_embed_dim', getattr(env_args, 'task_size', None)))

        # Terrain settings
        # self.set("RESOURCE_RESILIENT_POPULATION", getattr(env_args, 'resilient_population', None))
        # self.set("RESOURCE_FOILAGE_CAPACITY", getattr(env_args, 'resource_foilage_capacity', None))
        # self.set("RESOURCE_FOILAGE_RESPAWN", getattr(env_args, 'resource_foilage_respawn', None))
        self.set("TERRAIN_SCATTER_EXTRA_RESOURCES", getattr(env_args, 'terrain_scatter_extra_resources', True))
        self.set("TERRAIN_FOILAGE", getattr(env_args, 'terrain_foilage', 0.85))
        self.set("TERRAIN_WATER", getattr(env_args, 'terrain_water', 0.30))
        self.set("TERRAIN_GRASS", getattr(env_args, 'terrain_grass', 0.7))
        self.set("TERRAIN_FREQUENCY", getattr(env_args, 'terrain_frequency', -3))
        self.set("TERRAIN_FREQUENCY_OFFSET", getattr(env_args, 'terrain_frequency_offset', 7))
        self.set("TERRAIN_TILES_PER_OCTAVE", getattr(env_args, 'terrain_tiles_per_octave', 8))

        # Resource settings
        self.set("RESOURCE_BASE", getattr(env_args, 'resource_base', 100))
        self.set("RESOURCE_DEPLETION_RATE", getattr(env_args, 'resource_depletion_rate', 5))
        self.set("RESOURCE_STARVATION_RATE", getattr(env_args, 'resource_starvation_rate', 10))
        self.set("RESOURCE_DEHYDRATION_RATE", getattr(env_args, 'resource_dehydration_rate', 10))
        self.set("RESOURCE_RESILIENT_POPULATION", getattr(env_args, 'resource_resilient_population', 0))
        self.set("RESOURCE_DAMAGE_REDUCTION", getattr(env_args, 'resource_damage_reduction', 0.5))
        self.set("RESOURCE_FOILAGE_CAPACITY", getattr(env_args, 'resource_foliage_capacity', 1))
        self.set("RESOURCE_FOILAGE_RESPAWN", getattr(env_args, 'resource_foliage_respawn', 0.025))
        self.set("RESOURCE_HARVEST_RESTORE_FRACTION", getattr(env_args, 'resource_harvest_restore_fraction', 1.0))
        self.set("RESOURCE_HEALTH_REGEN_THRESHOLD", getattr(env_args, 'resource_health_regen_threshold', 0.5))
        self.set("RESOURCE_HEALTH_RESTORE_FRACTION", getattr(env_args, 'resource_health_restore_fraction', 0.1))

        # Combat settings
        self.set("COMBAT_MELEE_REACH", getattr(env_args, 'combat_melee_reach', 3))
        self.set("COMBAT_RANGE_REACH", getattr(env_args, 'combat_range_reach', 3))
        self.set("COMBAT_MAGE_REACH", getattr(env_args, 'combat_mage_reach', 3))

        # Progression settings
        self.set("PROGRESSION_SPAWN_CLUSTERS", getattr(env_args, 'progression_spawn_clusters', None))
        self.set("PROGRESSION_SPAWN_UNIFORMS", getattr(env_args, 'progression_spawn_uniforms', None))

        # Death fog
        death_fog_tick = getattr(env_args, 'death_fog_tick', None)
        self.set(
            "PLAYER_DEATH_FOG",
            death_fog_tick if isinstance(death_fog_tick, int) else None,
        )

        # Spawn immunity
        self.set("COMBAT_SPAWN_IMMUNITY", getattr(env_args, 'spawn_immunity', None))

        # Game packs and curriculum
        self.set("GAME_PACKS", [(ng.AgentTraining, 1)])
        self.set("CURRICULUM_FILE_PATH", getattr(env_args, 'curriculum_file_path', BASELINE_CURRICULUM))

        # System enablement flags
        self.set("TERRAIN_SYSTEM_ENABLED", getattr(env_args, 'terrain_system_enabled', True))
        self.set("COMBAT_SYSTEM_ENABLED", getattr(env_args, 'combat_system_enabled', True))
        self.set("PROGRESSION_SYSTEM_ENABLED", getattr(env_args, 'progression_system_enabled', False))
        self.set("ITEM_SYSTEM_ENABLED", getattr(env_args, 'item_system_enabled', False))
        self.set("EQUIPMENT_SYSTEM_ENABLED", getattr(env_args, 'equipment_system_enabled', False))
        self.set("PROFESSION_SYSTEM_ENABLED", getattr(env_args, 'profession_system_enabled', False))
        self.set("EXCHANGE_SYSTEM_ENABLED", getattr(env_args, 'exchange_system_enabled', False))
        self.set("COMMUNICATION_SYSTEM_ENABLED", getattr(env_args, 'communication_system_enabled', False))

        self.set("MAP_GENERATOR", getattr(env_args, 'map_generator', MapGenerator))
        self.set("NEW_GENERATOR", getattr(env_args, 'new_generator', False))
        self.set("MAP_RESET_FROM_FRACTAL", getattr(env_args, 'reset_from_fractal', False))
        if getattr(env_args, 'new_generator', False):
            self.set("PROGRESSION_SPAWN_CLUSTERS", 0)
            self.set("PROGRESSION_SPAWN_UNIFORMS", 0)
            if getattr(env_args, 'new_generator', False) == "structured":
                self.set("PROFESSION_SYSTEM_ENABLED", False)
            elif getattr(env_args, 'new_generator', False) == "random":
                self.set("PROGRESSION_SYSTEM_ENABLED", True)
            self.set("STRUCTURED_SHAPE", getattr(env_args, 'structured_shape', (1,1)))
            self.set("TILES", getattr(env_args, 'tiles', 10))
            self.set("TRIES", getattr(env_args, 'tries', 10))

        # for the single map version
        self.set("MAP_SEED", getattr(env_args, 'map_seed', None))






class Config(
    nc.Medium,
    nc.Terrain,
    nc.Resource,
    nc.Combat,
    nc.NPC,
    nc.Progression,
    nc.Item,
    nc.Equipment,
    nc.Profession,
    nc.Exchange,
):
    """Configuration for Neural MMO."""

    def __init__(self, env_args: Namespace):
        super().__init__()

        self.set("PROVIDE_ACTION_TARGETS", True)
        self.set("PROVIDE_NOOP_ACTION_TARGET", True)
        self.set("MAP_FORCE_GENERATION", env_args.map_force_generation)
        self.set("PLAYER_N", env_args.num_agents)
        self.set("HORIZON", env_args.max_episode_length)
        self.set("MAP_N", env_args.num_maps)
        self.set(
            "PLAYER_DEATH_FOG",
            env_args.death_fog_tick if isinstance(env_args.death_fog_tick, int) else None,
        )
        self.set("PATH_MAPS", f"{env_args.maps_path}/{env_args.map_size}/")
        self.set("MAP_CENTER", env_args.map_size)
        self.set("NPC_N", env_args.num_npcs)
        self.set("TASK_EMBED_DIM", env_args.task_size)
        self.set("RESOURCE_RESILIENT_POPULATION", env_args.resilient_population)
        self.set("COMBAT_SPAWN_IMMUNITY", env_args.spawn_immunity)

        self.set("GAME_PACKS", [(ng.AgentTraining, 1)])
        self.set("CURRICULUM_FILE_PATH", env_args.curriculum_file_path)


def make_env_creator(
    reward_wrapper_cls: BaseParallelWrapper, syllabus_wrapper=False, syllabus=None
):
    def env_creator(*args, **kwargs):
        """Create an environment."""
        env = RewEnv(AdaptedConfig(kwargs["env"]))  # args.env is provided as kwargs
        env = reward_wrapper_cls(env, **kwargs["reward_wrapper"])

        # Add Syllabus task wrapper
        if syllabus_wrapper or syllabus is not None:
            env = SyllabusTaskWrapper(env)

        # Use syllabus curriculum if provided
        if syllabus is not None:
            env = SyllabusSyncWrapper(
                env,
                syllabus.get_components(),
                update_on_step=False,
                task_space=env.task_space,
            )

        env = pufferlib.emulation.PettingZooPufferEnv(env)
        return env

    return env_creator
