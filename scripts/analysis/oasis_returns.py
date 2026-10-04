"""Do agents leave an oasis and come back, and do they know more than one? The feasibility check for an oasis
intervention.

    oasis_returns.py <episodes dir> [...] [--radius 2] [--away 6] [--low 40] [--high 70]

An intervention that re-points a remembered oasis needs events to fire on, and the events it needs are specific:

  * the agent must have **seen at least two** oases, or there is no second place to send it to;
  * it must **leave** one, or memory is never the only guide;
  * it must be **needy while away**, or it has no reason to go anywhere;
  * and it must **return** at least sometimes, or the behaviour the edit is supposed to redirect does not exist.

A site is a connected group of oasis cells (water with foliage within `--radius`, or the reverse). An agent is *at* a
site while within one tile of it, *away* once further than `--away` (Chebyshev), and has *seen* a site once it has
been within the 3x3 view of one of its cells. A return is an arrival at a site the agent has been at before, after
being away; a switch is an arrival at a different known site.
"""
import argparse
import glob
import pathlib

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

WATER, FOLIAGE = 1, 4
REACH, VIEW = 1, 1


def oasis_sites(tiles, radius, kind="oasis"):
    """[(cells of one site)]: connected groups of the cells `kind` asks for - resource cells that have the other
    resource within `radius` ("oasis"), or simply every water or foliage cell, which is what a map without oases
    offers and what the structured maps' traplines are built on."""
    water, foliage = np.argwhere(tiles == WATER), np.argwhere(tiles == FOLIAGE)
    if kind == "water":
        cells = water
    elif kind == "foliage":
        cells = foliage
    else:
        if not len(water) or not len(foliage):
            return []
        gap = np.maximum(np.abs(water[:, None, 0] - foliage[None, :, 0]),
                         np.abs(water[:, None, 1] - foliage[None, :, 1]))
        cells = np.vstack([water[gap.min(1) <= radius], foliage[gap.min(0) <= radius]])
    if not len(cells):
        return []
    mask = np.zeros(tiles.shape, bool)
    mask[cells[:, 0], cells[:, 1]] = True
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    merged = ndimage.grey_dilation(labels, size=(2 * radius + 1, 2 * radius + 1))  # sites closer than radius join
    out = []
    for i in range(1, n + 1):
        group = np.argwhere((labels == i) | ((merged == i) & mask))
        if len(group):
            out.append(group)
    return out


def agent_rows(track, vitals, sites, away, low, high):
    """One row for one life: what it knew, whether it left, and whether it came back."""
    if not sites:
        return None
    distance = np.stack([np.maximum(np.abs(track[:, None, 0] - s[None, :, 0]),
                                    np.abs(track[:, None, 1] - s[None, :, 1])).min(1) for s in sites], 1)
    seen = (distance <= VIEW).any(0)
    at = distance <= REACH
    ever_at = at.any(0)
    food, water = vitals[:, 1], vitals[:, 2]
    needy = ((water <= low) & (food >= high)) | ((food <= low) & (water >= high))
    far = (distance > away).all(1)
    arrivals, returns, switches = 0, 0, 0
    visited = set()
    was_away = False
    for t in range(len(track)):
        if far[t]:
            was_away = True
        here = np.flatnonzero(at[t])
        if len(here) and was_away:
            arrivals += 1
            site = int(here[0])
            returns += site in visited
            switches += bool(visited) and site not in visited
            visited.add(site)
            was_away = False
        elif len(here):
            visited.add(int(here[0]))
    return {"sites_seen": int(seen.sum()), "sites_visited": int(ever_at.sum()), "ticks": len(track),
            "left_at_all": bool(far.any()), "needy_away": int((needy & far).sum()),
            "needy_away_knowing_one": int((needy & far & seen.any()).sum()),
            "arrivals": arrivals, "returns": returns, "switches": switches,
            "two_seen_and_away": bool(seen.sum() >= 2 and far.any())}


def collect(directory, radius, away, low, high, kind="oasis"):
    rows = []
    for path in sorted(glob.glob(str(pathlib.Path(directory) / "**" / "episode_*.pt"), recursive=True)):
        data = torch.load(path, weights_only=False)
        sites = oasis_sites(np.asarray(data["tiles"]), radius, kind)
        for agent, record in data["agents"].items():
            row = agent_rows(np.asarray(record["trajectory"]), np.asarray(record["vitals"], dtype=float),
                             sites, away, low, high)
            if row is not None:
                rows.append({"episode": int(data["meta"]["episode"]), "agent": int(agent), **row})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--away", type=int, default=6)
    ap.add_argument("--low", type=int, default=40)
    ap.add_argument("--high", type=int, default=70)
    ap.add_argument("--sites", choices=("oasis", "water", "foliage"), default="oasis",
                   help="what counts as a site: an oasis, or every remembered cell of one resource")
    args = ap.parse_args(argv)
    out = []
    for directory in args.dirs:
        frame = collect(directory, args.radius, args.away, args.low, args.high, args.sites)
        if frame.empty:
            print(f"{pathlib.Path(directory).name}: no oasis sites on any map")
            continue
        long_enough = frame[frame.ticks >= 40]
        out.append({
            "run": pathlib.Path(directory).name.replace("pilot_", ""), "sites": args.sites,
            "agents": len(long_enough),
            "median sites seen": long_enough.sites_seen.median(),
            "saw 2+ sites": round(float((long_enough.sites_seen >= 2).mean()), 3),
            "left an oasis": round(float(long_enough.left_at_all.mean()), 3),
            "2+ seen and away": round(float(long_enough.two_seen_and_away.mean()), 3),
            "needy ticks away (median)": long_enough.needy_away.median(),
            "returned at least once": round(float((long_enough["returns"] >= 1).mean()), 3),
            "switched sites": round(float((long_enough["switches"] >= 1).mean()), 3),
        })
    pd.set_option("display.width", 220)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
