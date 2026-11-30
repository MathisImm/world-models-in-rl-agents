"""Plain state dicts of the deposited checkpoints, each checked against a network rebuilt from its run config.

    export_state_dicts.py --list <checkpoint_sources.csv> --pulled <folder> --repo <repository root>
                          --maps-dir <scratch folder> --out <folder>

--list: checkpoint_sources.py's output (run, update, checkpoint = runs/<run>/model_<update>.pt). --pulled: the
folder the checkpoints were copied into from the cluster, with the same layout (<pulled>/runs/<run>/model_<u>.pt).
--repo: the repository whose configs/mt2/**/<run>.yaml is the run's config (exactly one per run, or it stops).
--maps-dir: where the environment built for the check writes its one map.

The checkpoints are pickled modules (torch.load(..., weights_only=False), which runs code from the file). For each
one this writes, under <out>/<run>/:
- model_<u>.pt: the checkpoint, byte for byte (its sha256 is checked against the pulled file);
- state_dict_<u>.pt: {"state_dict", "run", "update", "config"}, loadable with torch.load(...,
  weights_only=True). Not named model_*.pt, so that the code's checkpoint listing (--all-ckpts) skips it.
The check: a network built from the run config as training builds it (train.setup_agent) takes the state dict
with strict=True, every tensor equals the checkpoint's, and both networks give identical outputs (logits, value,
recurrent state) on the observations of a reset environment, from a zero state and from the state after one step.
It stops at the first failure. Writes <out>/CHECKPOINTS.csv: run, update, config, parameters, the sha256 and size
of both files (29 Nov 2026).
"""
import argparse
import glob
import hashlib
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pufferlib
import torch

import rlmt_repro.collection.collect  # noqa: F401  (registers the module aliases the pickles were saved under)
from rlmt_repro.training.adapted_map_generator import AdaptedMapGenerator
from rlmt_repro.training.reinforcement_learning.environment import make_env_creator
from rlmt_repro.training.train import BASELINE_CURRICULUM, load_from_config, setup_agent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_config(repo, run):
    found = sorted(glob.glob(os.path.join(repo, "configs", "mt2", "**", f"{run}.yaml"), recursive=True))
    if len(found) != 1:
        raise SystemExit(f"{run}: {len(found)} configs under {repo}/configs/mt2 (need exactly one): {found}")
    return os.path.relpath(found[0], repo)


def build(config_path, maps_dir):
    """(a fresh network as training builds it from the config, a batch of observations of a reset environment)."""
    cfg = load_from_config("basic", config_path=config_path, debug=False)
    cfg["env"]["maps_path"] = maps_dir
    cfg["env"]["num_maps"] = 1
    cfg["env"]["map_force_generation"] = True
    cfg["env"]["map_seed"] = 0
    cfg.env["map_generator"] = AdaptedMapGenerator
    cfg["env"].setdefault("curriculum_file_path", BASELINE_CURRICULUM)
    module, creator, _ = setup_agent("basic")
    env = make_env_creator(reward_wrapper_cls=module.RewardWrapper)(
        **{n: pufferlib.namespace(**v) for n, v in cfg.items() if n in ["env", "reward_wrapper"]})
    args = pufferlib.namespace(policy=pufferlib.namespace(**cfg["policy"]),
                               recurrent=pufferlib.namespace(**cfg["recurrent"]),
                               no_recurrence=False, train=pufferlib.namespace(device="cpu"))
    obs, _ = env.reset(seed=0)
    batch = torch.as_tensor(np.stack([obs[a] for a in sorted(obs)]))
    return creator(env, args), batch


def flat(out):
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        return [t for o in out for t in flat(o)]
    if out is None:
        return []
    raise SystemExit(f"unexpected network output {type(out)}")


def outputs(net, batch):
    """The outputs from a zero state, then from the state that step returns."""
    with torch.no_grad():
        first = net.policy(batch, None)
        second = net.policy(batch, first[-1])
    return flat(first) + flat(second)


def check(name, loaded, fresh, sd, batch):
    try:
        fresh.load_state_dict(sd, strict=True)
    except RuntimeError as err:
        raise SystemExit(f"{name}: the state dict does not fit the network of its config: {err}")
    for k, v in fresh.state_dict().items():
        if not torch.equal(v, sd[k]):
            raise SystemExit(f"{name}: {k} differs after loading")
    loaded.eval()
    fresh.eval()
    a, b = outputs(loaded, batch), outputs(fresh, batch)
    if not a:
        raise SystemExit(f"{name}: the network gave no outputs to compare")
    if len(a) != len(b) or not all(torch.equal(x, y) for x, y in zip(a, b)):
        raise SystemExit(f"{name}: the rebuilt network's outputs differ from the checkpoint's")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", required=True)
    ap.add_argument("--pulled", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--maps-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    wanted = pd.read_csv(args.list)
    for col in ("run", "update", "checkpoint"):
        if col not in wanted:
            raise SystemExit(f"{args.list}: no column {col}")
    rows, built = [], {}
    for run, update, rel in zip(wanted["run"], wanted["update"], wanted["checkpoint"]):
        name = f"{run} at update {update}"
        if rel != f"runs/{run}/model_{int(update):06d}.pt":
            raise SystemExit(f"{name}: checkpoint path {rel} does not name it")
        src = os.path.join(args.pulled, rel)
        if not os.path.isfile(src):
            raise SystemExit(f"{name}: {src} missing (pull it from the cluster first)")
        config = run_config(args.repo, run)
        if config not in built:
            built[config] = build(os.path.join(args.repo, config), os.path.join(args.maps_dir, run))
        fresh, batch = built[config]
        loaded = torch.load(src, map_location="cpu", weights_only=False)
        sd = {k: v.detach().clone() for k, v in loaded.state_dict().items()}
        check(name, loaded, fresh, sd, batch)
        dest = os.path.join(args.out, run)
        os.makedirs(dest, exist_ok=True)
        pkl = os.path.join(dest, f"model_{int(update):06d}.pt")
        shutil.copyfile(src, pkl)
        if sha256(pkl) != sha256(src):
            raise SystemExit(f"{name}: the copy differs from {src}")
        sdf = os.path.join(dest, f"state_dict_{int(update):06d}.pt")
        torch.save({"state_dict": sd, "run": run, "update": int(update), "config": config}, sdf)
        back = torch.load(sdf, map_location="cpu", weights_only=True)["state_dict"]
        if back.keys() != sd.keys() or not all(torch.equal(back[k], sd[k]) for k in sd):
            raise SystemExit(f"{name}: the saved state dict does not read back")
        rows.append((run, int(update), config, sum(v.numel() for v in sd.values()),
                     f"{run}/{os.path.basename(pkl)}", sha256(pkl), os.path.getsize(pkl),
                     f"{run}/{os.path.basename(sdf)}", sha256(sdf), os.path.getsize(sdf)))
    cols = ["run", "update", "config", "parameters", "checkpoint", "checkpoint_sha256", "checkpoint_bytes",
            "state_dict", "state_dict_sha256", "state_dict_bytes"]
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(args.out, "CHECKPOINTS.csv"), index=False)
    print(f"{len(rows)} checkpoints of {len({r[0] for r in rows})} runs checked and written to {args.out} "
          f"({sum(r[6] + r[9] for r in rows) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
