"""Supplementary figure: one recorded map of the original NMMO generator (Original Hard, seed 1, update 2,000, episode 1),
drawn like Fig. 5a, with a key of its four tile types. The map is the figure data of Fig. 5 (figdata_fig5.py writes
map_orig.csv); the supplement's checks on the original maps are in its environment section (Mathis, 24 Nov).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import style as st
from fig1 import TILE_CMAP
from fig5_methods import FS_SMALL, tile_map

MAP_MM = 40.0
KEY = ((2, "grass"), (4, "foliage"), (5, "stone"), (1, "water"))   # material codes of fig1.TILE_COLOURS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="the figure data of Fig. 5 (map_orig.csv)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    st.setup()
    tiles = np.loadtxt(os.path.join(args.data, "map_orig.csv"), delimiter=",").astype(int)
    codes = set(np.unique(tiles))
    if not codes <= {code for code, _ in KEY}:
        raise SystemExit(f"map_orig.csv holds material codes {sorted(codes)}, not all in the key {KEY}")
    w_mm, h_mm = 80.0, MAP_MM
    fig = plt.figure(figsize=(w_mm * st.MM, h_mm * st.MM))
    m = fig.add_axes([0, 0, MAP_MM / w_mm, 1])
    tile_map(m, tiles)
    k = fig.add_axes([0, 0, 1, 1])
    k.set_xlim(0, w_mm)
    k.set_ylim(h_mm, 0)
    k.axis("off")
    k.patch.set_alpha(0)
    for i, (code, name) in enumerate(KEY):
        y = 2.0 + i * 4.2
        k.add_patch(Rectangle((MAP_MM + 4.0, y), 3.0, 3.0, fc=TILE_CMAP(code / 5.0), ec="none"))
        k.text(MAP_MM + 8.5, y + 1.5, name, fontsize=FS_SMALL, va="center", ha="left", color=st.INK)
    st.save(fig, args.out)


if __name__ == "__main__":
    main()
