"""Arrival at the main water's lake rather than its cell: how much the pre-return arrival depends on the arrival rule.

    lake_arrival.py --config-path <run yaml> --run-id <run> --maps-dir <scratch> --out-csv <rows csv>
                    --file <pre-return csv>:<collection seed> [--file ...] [--max-episodes N]

Fig. 4b and 4d counted an agent as at its main water when it stood within one tile (Chebyshev, diagonals included) of
the main-water cell (prereturn.at_home). Lakes span several tiles, and an agent that drinks at another tile of the same
lake counts as elsewhere. The event CSVs hold offsets only, so this script regenerates every episode's map as the
rollout did (the run's probe pool with --debug, 100 maps, env.reset(seed = collection seed * EPISODE_SEED_BLOCK +
episode); intervene.py) and places each event: the agent's cell at the patch start is the map centre minus the logged
offset to it (centre_dr/dc), the main-water cell that cell plus home_dr/dc, the cell after follow step k that cell plus
dr_k/dc_k. Every main-water cell must be water on the regenerated map, otherwise the script stops (a wrong collection
seed or map pool). Three rules, per event and follow step k:

  * cell: within one tile of the main-water cell (the figures' rule until 15 Oct);
  * cell4: the main-water cell among the four neighbours, the cells an agent drinks from (rlmt_repro.drink_sites;
    prereturn.at_home since 15 Oct);
  * lake: any cell of the main water's lake (its 4-connected water component) among the four neighbours.

Per arm and step: the share that has reached the main water by k under each rule (first passage), the share that has
drunk, and, where the file has per-step gains, the share whose first drink came at the main water under each rule (a
gain at step j is credited to the position at step j-1, where the drink was taken; drink_sites). Continued shards
(<file>_from<K>.csv) are pooled with their file. The lake sizes are printed (15 Oct 2026; Fig. 4 arrival rule).
"""
import argparse
import glob
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy import ndimage

from rlmt_repro.collection.collect import ActivationCollector, resolve_map_seed
from rlmt_repro.collection.collect_episodes import EPISODE_SEED_BLOCK

WATER = 1   # nmmo material index of water (as intervene.py / memory_probes.WATER)
FOLLOW = 24
NEIGHBOURS = np.array([(-1, 0), (0, -1), (0, 1), (1, 0)])


def _prereturn():
    spec = importlib.util.spec_from_file_location("prereturn", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                            "prereturn.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def environment(config_path, run_id, maps_dir):
    """The rollout's environment without its policy: the run's probe pool (--debug: 100 maps), maps generated
    deterministically from the run's map seed into maps_dir (collect.ActivationCollector)."""
    c = ActivationCollector.__new__(ActivationCollector)
    c.mode, c.debug, c.map_gen, c.config_path = "pool", True, "", config_path
    c.maps_path = os.path.join(maps_dir, run_id, "pool")
    c.map_seed = resolve_map_seed(config_path, None)
    c.config = c._load_config()
    env = c._create_environment()
    return env, env.env.env.realm


def per_step(tiles, d):
    """(n, FOLLOW + 1, 2) cells at follow steps 0..FOLLOW (NaN after death), the main-water cells (n, 2), and per
    event and step the three rules (n, FOLLOW + 1) and the lake size (n)."""
    centre = np.array([tiles.shape[0] // 2, tiles.shape[1] // 2], float)
    start = centre - d[["centre_dr", "centre_dc"]].to_numpy(float)
    home = start + d[["home_dr", "home_dc"]].to_numpy(float)
    hi = home.astype(int)
    if not (tiles[hi[:, 0], hi[:, 1]] == WATER).all():
        bad = int((tiles[hi[:, 0], hi[:, 1]] != WATER).sum())
        raise SystemExit(f"{bad} of {len(d)} main-water cells are not water on the regenerated map")
    cells = np.full((len(d), FOLLOW + 1, 2), np.nan)
    cells[:, 0] = start
    for k in range(1, FOLLOW + 1):
        cells[:, k] = start + d[[f"dr_{k}", f"dc_{k}"]].to_numpy(float)
    labels, _ = ndimage.label(tiles == WATER)   # 4-connected lakes
    lake = labels[hi[:, 0], hi[:, 1]]
    sizes = np.bincount(labels.ravel())[lake]
    rules = {name: np.zeros((len(d), FOLLOW + 1), bool) for name in ("cell", "cell4", "lake")}
    valid = np.isfinite(cells[..., 0])
    with np.errstate(invalid="ignore"):
        rules["cell"] = (np.abs(cells - home[:, None]).max(2) <= 1) & valid
    for off in NEIGHBOURS:
        nb = cells + off
        ok = valid & (nb[..., 0] >= 0) & (nb[..., 0] < tiles.shape[0]) & (nb[..., 1] >= 0) & (nb[..., 1] < tiles.shape[1])
        r = np.where(ok, nb[..., 0], 0).astype(int)
        c = np.where(ok, nb[..., 1], 0).astype(int)
        rules["cell4"] |= ok & (r == hi[:, 0:1]) & (c == hi[:, 1:2])
        rules["lake"] |= ok & (labels[r, c] == lake[:, None])
    return {k: v.astype(bool) for k, v in rules.items()}, sizes


def summarise(d, rules, has_gains):
    rows = []
    gains = (np.stack([d[f"water_gain_{j}"].fillna(0.0).to_numpy(float) > 0 for j in range(1, FOLLOW + 1)], 1)
             if has_gains else None)
    for k in range(1, FOLLOW + 1):
        reached = {f"reached_{n}": r[:, 1:k + 1].any(1) for n, r in rules.items()}
        values = dict(reached)
        if has_gains:
            g = gains[:, :k]
            first = g.argmax(1)   # drink at follow step first+1, taken from the cell at step first
            values["drank"] = g.any(1)
            for n, r in rules.items():
                values[f"first_drink_{n}"] = g.any(1) & r[np.arange(len(d)), first]
        for arm in sorted(set(d.arm)):
            m = (d.arm == arm).to_numpy()
            rows.append({"step": k, "arm": arm, "events": int(m.sum()),
                         **{n: float(v[m].mean()) for n, v in values.items()}})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config-path", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--maps-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--file", action="append", required=True, help="<pre-return csv>:<collection seed>")
    ap.add_argument("--max-episodes", type=int, default=None, help="a quick check on the first N episodes")
    args = ap.parse_args(argv)
    pr = _prereturn()
    env, realm = environment(args.config_path, args.run_id, args.maps_dir)
    out = []
    for spec in args.file:
        path, seed = spec.rsplit(":", 1)
        parts = [path] + sorted(glob.glob(path[:-4] + "_from*.csv"))
        d = pr.pooled(parts)
        d = d[d.arm.isin(["treated", "noop"])].reset_index(drop=True)
        if args.max_episodes:
            d = d[d.episode.isin(sorted(d.episode.unique())[:args.max_episodes])].reset_index(drop=True)
        has_gains = "water_gain_1" in d
        rules = {n: np.zeros((len(d), FOLLOW + 1), bool) for n in ("cell", "cell4", "lake")}
        sizes = np.zeros(len(d), int)
        for ep, idx in d.groupby("episode").groups.items():
            env.reset(seed=int(seed) * EPISODE_SEED_BLOCK + int(ep) % pr.POOL_STRIDE)   # pooled re-keys parts
            tiles = np.asarray(realm.map.repr)
            r, s = per_step(tiles, d.loc[idx])
            for n in rules:
                rules[n][np.asarray(idx)] = r[n]
            sizes[np.asarray(idx)] = s
        t = summarise(d, rules, has_gains).assign(file=os.path.basename(path), collection_seed=int(seed))
        out.append(t)
        print(f"{os.path.basename(path)}: {len(d)} events, {d.episode.nunique()} episodes, lake size median "
              f"{np.median(sizes):.0f} (quartiles {np.percentile(sizes, 25):.0f}-{np.percentile(sizes, 75):.0f})",
              flush=True)
    pd.concat(out).to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
