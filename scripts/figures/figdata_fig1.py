"""The data drawn in Fig. 1: the map of B behind the schematic agents.

    figdata_fig1.py --results <Paper/paper_results> --out-dir <dir>

Fig. 1 is schematic: its paths are drawn by hand on open grass and follow the measured effects (fig1.py). Its
background is a real map of B, the first recorded episode of seed 1 at update 2,000 (m0_fig1). Writes map_B.csv, the
playable area of that map (material codes). A missing file stops the script (2026-10-08).
"""
import argparse
import os

import numpy as np
import torch

EPISODE = "seeds2000_509ef6e/activations/episodes/mt2_s64_structds_tiles0064_s1_002000/pool/episode_000001.pt"


def playable(tiles):
    """The rows and columns that are not void (material 0)."""
    rows, cols = np.flatnonzero((tiles != 0).any(1)), np.flatnonzero((tiles != 0).any(0))
    return tiles[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    path = os.path.join(args.results, "main", "fig1", "m0_fig1", "raw", EPISODE)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: collect m0_fig1 first")
    ep = torch.load(path, weights_only=True)
    if ep["meta"]["episode"] != 1:
        raise SystemExit(f"{path}: stored episode {ep['meta']['episode']}, expected 1")
    os.makedirs(args.out_dir, exist_ok=True)
    np.savetxt(os.path.join(args.out_dir, "map_B.csv"), playable(ep["tiles"].numpy()), fmt="%d", delimiter=",")
    print(f"wrote map_B.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
