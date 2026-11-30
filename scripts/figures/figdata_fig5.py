"""The data drawn in Fig. 5 (the Methods figure): one recorded map per map type for the maps subpanel (a).

    figdata_fig5.py --results <Paper/paper_results> --out-dir <dir>

Everything else in Fig. 5 is schematic (fig5_methods.py). The maps are real: recorded episodes of seed 1 at update 2,000,
episode 1 on structured 64 (the Fig. 1 map, m0_fig1), unstructured 64 and the original generator (Original Hard), and
episode 2 on structured 45 and unstructured 45 (m0_fig5_maps). Episode n of every map type is generated from the same
map seed, so a 45-tile map of episode 1 holds its 64-tile sibling's tile positions minus 19; episode 2 shows the 45-tile
maps on their own layout (Mathis, 24 Nov). Writes map_<tag>.csv, the playable area of each map (material codes).
A missing file, or a file holding another episode than its name, stops the script (2026-10-15).
"""
import argparse
import os
import re

import numpy as np
import torch

from figdata_fig1 import EPISODE as EPISODE_B, playable

MAPS = {   # tag: (manifest item, episode file under its raw folder)
    "s64": ("main/fig1/m0_fig1", EPISODE_B),
    "s45": ("main/fig5/m0_fig5_maps",
            "trained2000_fa99519/activations/episodes/mt2_s64_structds_tiles0045_s1_002000/pool/episode_000002.pt"),
    "u64": ("main/fig5/m0_fig5_maps",
            "trained2000_fa99519/activations/episodes/mt2_s64_unstr_tiles0064_s1_002000/pool/episode_000001.pt"),
    "u45": ("main/fig5/m0_fig5_maps",
            "u45_2000_6dae119/activations/episodes/mt2_s64_unstr_tiles0045_s1_002000/pool/episode_000002.pt"),
    "orig": ("main/fig5/m0_fig5_maps",
             "trained2000_fa99519/activations/episodes/mt2_t1_orig_hard_h64_s1_002000/pool/episode_000001.pt"),
}


def load_map(results, item, episode):
    path = os.path.join(results, item, "raw", episode)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: collect {os.path.basename(item)} first")
    named = re.fullmatch(r"episode_(\d+)\.pt", os.path.basename(episode))
    if named is None:
        raise SystemExit(f"{path}: not an episode_<n>.pt file")
    ep = torch.load(path, weights_only=True)
    if ep["meta"]["episode"] != int(named.group(1)):
        raise SystemExit(f"{path}: stored episode {ep['meta']['episode']}, expected {int(named.group(1))}")
    return playable(ep["tiles"].numpy())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    for tag, (item, episode) in MAPS.items():
        tiles = load_map(args.results, item, episode)
        np.savetxt(os.path.join(args.out_dir, f"map_{tag}.csv"), tiles, fmt="%d", delimiter=",")
        print(f"map_{tag}.csv: {tiles.shape[0]} x {tiles.shape[1]}, materials {sorted(np.unique(tiles).tolist())}")


if __name__ == "__main__":
    main()
