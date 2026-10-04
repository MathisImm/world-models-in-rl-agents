import argparse
import faulthandler
import importlib
import inspect
import logging
import os.path
import sys
import time
import shutil
import signal
from pathlib import Path

import pufferlib
import yaml

from .reinforcement_learning import environment
from .train_helper import generate_replay, init_wandb, sweep, train
from . import syllabus_wrapper

from .adapted_map_generator import AdaptedMapGenerator
DEBUG = False
# See curriculum_generation/manual_curriculum.py for details
PACKAGE_ROOT = Path(__file__).resolve().parent
BASELINE_CURRICULUM = str(PACKAGE_ROOT / "curriculum_generation" / "curriculum_with_embedding.pkl")
#TODO: Rewrite everything based on the new pufferlib version?

#TODO: change to custom spawn?!

def load_from_config(agent, config_path, debug=False):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    default_keys = (
        "env train policy recurrent sweep_metadata sweep_metric sweep wandb reward_wrapper".split()
    )
    defaults = {key: config.get(key, {}) for key in default_keys}

    debug_config = config.get("debug", {}) if debug else {}
    agent_config = config[agent]

    combined_config = {}
    for key in default_keys:
        agent_subconfig = agent_config.get(key, {})
        debug_subconfig = debug_config.get(key, {})
        combined_config[key] = {**defaults[key], **agent_subconfig, **debug_subconfig}

    return pufferlib.namespace(**combined_config)


def get_init_args(fn):
    if fn is None:
        return {}
    sig = inspect.signature(fn)
    args = {}
    for name, param in sig.parameters.items():
        if name in ("self", "env", "policy"):
            continue
        if name in ("agent_id", "is_multiagent"):  # Postprocessor args
            continue
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        else:
            args[name] = param.default if param.default is not inspect.Parameter.empty else None
    return args


def setup_agent(module_name):
    try:
        agent_module = importlib.import_module(f"{__package__}.agent_zoo.{module_name}")
    except ModuleNotFoundError:
        raise ValueError(f"Agent module {module_name} not found under the agent_zoo directory.")

    recurrent_policy = getattr(agent_module, "Recurrent", None)

    def agent_creator(env, args):
        policy = agent_module.Policy(env, **args.policy)
        if not args.no_recurrence and recurrent_policy is not None:
            policy = recurrent_policy(env, policy, **args.recurrent)
            policy = pufferlib.frameworks.cleanrl.RecurrentPolicy(policy)
        else:
            policy = pufferlib.frameworks.cleanrl.Policy(policy)
        return policy.to(args.train.device)

    init_args = {
        "policy": get_init_args(agent_module.Policy.__init__),
        "recurrent": get_init_args(agent_module.Recurrent.__init__),
        "reward_wrapper": get_init_args(agent_module.RewardWrapper.__init__),
    }

    return agent_module, agent_creator, init_args


def combine_config_args(parser, args, config):
    clean_parser = argparse.ArgumentParser(parents=[parser])
    for name, sub_config in config.items():
        args[name] = {}
        for key, value in sub_config.items():
            data_key = f"{name}.{key}"
            cli_key = f"--{data_key}".replace("_", "-")
            if isinstance(value, bool) and value is False:
                parser.add_argument(cli_key, default=value, action="store_true")
                clean_parser.add_argument(cli_key, default=value, action="store_true")
            elif isinstance(value, bool) and value is True:
                data_key = f"{name}.no_{key}"
                cli_key = f"--{data_key}".replace("_", "-")
                parser.add_argument(cli_key, default=value, action="store_false")
                clean_parser.add_argument(cli_key, default=value, action="store_false")
            else:
                parser.add_argument(cli_key, default=value, type=type(value))
                clean_parser.add_argument(cli_key, default=value, metavar="", type=type(value))

            args[name][key] = getattr(parser.parse_known_args()[0], data_key)
        args[name] = pufferlib.namespace(**args[name])

    clean_parser.parse_args(sys.argv[1:])
    return args


def update_args(args, mode=None):
    args = pufferlib.namespace(**args)

    args.track = not args.no_track
    args.env.curriculum_file_path = args.curriculum

    vec = args.vectorization
    if vec == "serial" or args.debug:
        args.vectorization = pufferlib.vectorization.Serial
    elif vec == "multiprocessing":
        args.vectorization = pufferlib.vectorization.Multiprocessing
    elif vec == "ray":
        args.vectorization = pufferlib.vectorization.Ray
    else:
        raise ValueError("Invalid --vectorization (serial/multiprocessing/ray).")

    # TODO: load the trained baseline from wandb
    # elif args.baseline:
    #     args.track = True
    #     version = '.'.join(pufferlib.__version__.split('.')[:2])
    #     args.exp_name = f'puf-{version}-nmmo'
    #     args.wandb_group = f'puf-{version}-baseline'
    #     shutil.rmtree(f'experiments/{args.exp_name}', ignore_errors=True)
    #     run = init_wandb(args, resume=False)
    #     if args.mode == 'evaluate':
    #         model_name = f'puf-{version}-nmmo_model:latest'
    #         artifact = run.use_artifact(model_name)
    #         data_dir = artifact.download()
    #         model_file = max(os.listdir(data_dir))
    #         args.eval_model_path = os.path.join(data_dir, model_file)

    if mode in ["evaluate", "replay"]:
        assert args.eval_model_path is not None, "Eval mode requires a path to checkpoints"
        args.track = False
        # Disable env pool - see the comment about next_lstm_state in clean_pufferl.evaluate()
        args.train.env_pool = False
        args.env.resilient_population = 0
        args.reward_wrapper.eval_mode = True
        args.reward_wrapper.early_stop_agent_num = 0

    if mode == "replay":
        args.train.num_envs = args.train.envs_per_worker = args.train.envs_per_batch = 1
        args.vectorization = pufferlib.vectorization.Serial

    return args


def namespace_to_dict(value):
    if hasattr(value, "__dict__") and value.__class__.__name__ in {"namespace", "Namespace"}:
        return {k: namespace_to_dict(v) for k, v in value.__dict__.items()}
    if isinstance(value, dict):
        return {k: namespace_to_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [namespace_to_dict(v) for v in value]
    if isinstance(value, type):
        return f"{value.__module__}.{value.__name__}"
    return value


def save_effective_config(args):
    run_dir = os.path.join(args.train.data_dir, args.exp_name)
    os.makedirs(run_dir, exist_ok=True)
    run_config_target = os.path.join(run_dir, f"{args.exp_name}_config.yaml")
    effective_config = {
        "wandb": namespace_to_dict(args.wandb),
        "basic": {
            "env": namespace_to_dict(args.env),
            "train": namespace_to_dict(args.train),
            "policy": namespace_to_dict(args.policy),
            "recurrent": namespace_to_dict(args.recurrent),
            "reward_wrapper": namespace_to_dict(args.reward_wrapper),
        },
    }
    with open(run_config_target, "w") as f:
        yaml.safe_dump(effective_config, f, sort_keys=False)


#128 and 2 layers enough

def main():
    logging.basicConfig(level=logging.INFO)
    # A stuck run can be inspected: SIGUSR1 prints the Python stack of every thread to stderr, also in the environment
    # workers forked later (the cluster job script sends it before stopping an idle run).
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description="Parse environment argument", add_help=False)
    parser.add_argument(
        "-m", "--mode", type=str, default="train", choices="train sweep replay".split()
    )
    parser.add_argument(
        "-a", "--agent", type=str, default="basic", help="Agent module to use"
    )
    parser.add_argument(
        "-n", "--exp-name", type=str, default=None, help="Need exp name to resume the experiment"
    )
    parser.add_argument(
        "-p", "--eval-model-path", type=str, default=None, help="Path to model to evaluate"
    )
    parser.add_argument(
        "-c", "--curriculum", type=str, default=BASELINE_CURRICULUM, help="Path to curriculum file"
    )
    parser.add_argument(
        "-t",
        "--task-to-assign",
        type=int,
        default=None,
        help="The index of the task to assign in the curriculum file",
    )
    # parser.add_argument(
    #     "--test-curriculum", type=str, default=BASELINE_CURRICULUM, help="Path to curriculum file"
    # )
    parser.add_argument("--syllabus", action="store_true", help="Use Syllabus for curriculum")
    # parser.add_argument('--baseline', action='store_true', help='Baseline run')
    parser.add_argument(
        "--vectorization",
        type=str,
        default="multiprocessing",
        choices="serial multiprocessing ray".split(),
    )
    parser.add_argument("--no-recurrence", action="store_true", help="Do not use recurrence")
    parser.add_argument("--config", dest="config_path", type=str, default=None,
                        help="Path to the configuration file")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for checkpoints, configs, and run artifacts")
    parser.add_argument(
        "--wandb-mode",
        choices=["disabled", "offline", "online"],
        default=None,
        help="W&B logging mode; overrides wandb.mode in the config. One of the two must be set.",
    )
    if DEBUG:
        parser.add_argument("--no-track", default=True, help="Do NOT track on WandB")
        parser.add_argument("--debug", default=True, help="Debug mode")
    else:
        parser.add_argument("--no-track", action="store_true", help="Do NOT track on WandB")
        parser.add_argument("--debug", action="store_true", help="Debug mode")

    # Added arguments
    parser.add_argument("--config-path", type=str, default=None,
        help="Path to the configuration file")
    parser.add_argument(
        "--wandb-key", type=str, default=None,
        help="Optional path to a Weights & Biases API key. WANDB_API_KEY is preferred.")

    args = parser.parse_known_args()[0].__dict__
    if args["config_path"] is None:
        if {"-h", "--help"} & set(sys.argv[1:]):
            # Config keys become CLI options only once a config is loaded; show the fixed options.
            parser.print_help()
            sys.exit(0)
        raise SystemExit("Pass --config-path: there is no default config.")
    config = load_from_config(args["agent"], config_path=args["config_path"], debug=args["debug"])
    agent_module, agent_creator, init_args = setup_agent(args["agent"])

    # Update config with environment defaults
    config.policy = {**init_args["policy"], **config.policy}
    config.recurrent = {**init_args["recurrent"], **config.recurrent}
    config.reward_wrapper = {**init_args["reward_wrapper"], **config.reward_wrapper}

    # using adapted map generator
    if config.env["new_generator"] != "original":
        config.env["map_generator"] = AdaptedMapGenerator
    # Generate argparse menu from config
    args = combine_config_args(parser, args, config)
    if "map_seed" not in args["env"]:
        raise SystemExit("Set env.map_seed in the config (0 reproduces the maps of the published runs).")
    # W&B mode: --no-track or --wandb-mode override wandb.mode from the config; there is no default.
    if args["no_track"]:
        if args["wandb_mode"] not in (None, "disabled"):
            raise SystemExit(f"--no-track contradicts --wandb-mode {args['wandb_mode']}")
        wandb_mode = "disabled"
    else:
        wandb_mode = args["wandb_mode"] or args["wandb"].get("mode")
    if wandb_mode not in ("disabled", "offline", "online"):
        raise SystemExit(f"Set wandb.mode in the config or pass --wandb-mode disabled/offline/online (got {wandb_mode!r}).")
    args["wandb_mode"] = wandb_mode
    args["no_track"] = wandb_mode == "disabled"
    if wandb_mode == "offline":
        os.environ["WANDB_MODE"] = "offline"
    if args.get("output_dir"):
        args["train"].data_dir = args["output_dir"]

    # Perform mode-specific updates
    args = update_args(args, mode=args["mode"])

    # fix return tracking!
    # they just track the task returns..., so it works, but does not get tracked and therefore does not need any fixing?!?
    # but I added my own version to the script


    if args.mode in ("train", "replay") and not args.exp_name:
        raise SystemExit("Pass -n/--exp-name: it names the run directory, the W&B run id and the maps cache.")

    if args.track:

        import wandb
        # Login first with API key
        api_key = os.environ.get("WANDB_API_KEY")
        if args.wandb_key:
            with open(args.wandb_key) as f:
                api_key = f.read().strip()
        if api_key:
            wandb.login(key=api_key)
        # Then initialize wandb
        args.exp_name = init_wandb(args).id
        if not os.path.isdir(os.path.join(args.train.data_dir, "configs")):
            os.mkdir(os.path.join(args.train.data_dir, "configs"))
        config_target = os.path.join(args.train.data_dir, "configs", args.exp_name+"_config.yaml")
        if args.config_path != config_target:
            shutil.copyfile(args.config_path, config_target)
        logging.warning(args.config_path)

    # Run-unique maps cache: NMMO reuses any cached map files without checking generator or size.
    args.env.maps_path += args.exp_name

    save_effective_config(args)

    # Make default or syllabus-based env_creator
    syllabus = None
    if args.syllabus is True:
        # NOTE: Setting use_custom_reward to False will ignore the agent's custom reward
        # and only use the env-provided reward from the curriculum tasks
        args.reward_wrapper.use_custom_reward = False
        syllabus, env_creator = syllabus_wrapper.make_syllabus_env_creator(args, agent_module)
    elif True:
        args.env.curriculum_file_path = args.curriculum
        env_creator = environment.make_env_creator(reward_wrapper_cls=agent_module.RewardWrapper)
    else:
        args.env.curriculum_file_path = args.curriculum
        env_creator = environment.make_env_creator(reward_wrapper_cls=agent_module.RewardWrapper)

    if args.train.env_pool is True:
        logging.warning(
            "Env_pool is enabled. This may increase training speed but break determinism."
        )



    if args.mode == "train":
        train(args, env_creator, agent_creator, syllabus)
        exit(0)
    elif args.mode == "sweep":
        sweep(args, env_creator, agent_creator)
        exit(0)
    elif args.mode == "replay":
        args.env.num_maps=1
        args.env.map_force_generation = True
        generate_replay(args, env_creator, agent_creator)
        exit(0)
    else:
        raise ValueError("Mode must be one of train, sweep, or evaluate")


if __name__ == "__main__":
    main()
