"""Is an oasis worth remembering? Does staying where water and food are together buy an agent more life?

    oasis_value.py <episodes dir> [<episodes dir> ...] [--radius 2] [--landmark 60] [--window 40]

The functional argument for an oasis is that both needs can be met without travelling, so an agent that finds one can
stay and survive. That makes it a place worth a memory - but only if the survival advantage is real.

An **oasis cell** is a water cell with foliage within `--radius` (Chebyshev), or a foliage cell with water as close;
a **plain cell** is a resource cell without the other resource nearby. An agent is *at* a cell while it stands within
one tile of it, which is the range at which it can drink or eat.

Survivorship makes the naive comparison useless: an agent that lives longer has more time to find an oasis, so
lifespan correlates with oasis time for reasons that have nothing to do with value. Every agent is therefore
conditioned on reaching `--landmark` ticks, its behaviour is read from the `--window` ticks before that landmark, and
the outcome is the life it has *left* afterwards. Reported per map type:

  * remaining life against the share of the window spent at an oasis, and against the share at a plain resource -
    the second is the control that separates "staying at resources" from "staying at an oasis";
  * the same split into quartiles, since a slope assumes a straight line the data need not have.

Intervals resample episodes.
"""
import argparse
import glob
import pathlib

import numpy as np
import pandas as pd
import torch

WATER, FOLIAGE = 1, 4
REACH = 1  # an agent drinks or eats from a 4-neighbour, so "at" a cell means within one tile
DRAWS = 2000


def resource_cells(tiles, radius):
    """(oasis cells, plain cells): resource cells with and without the other resource within `radius`."""
    water = np.argwhere(tiles == WATER)
    foliage = np.argwhere(tiles == FOLIAGE)
    if not len(water) or not len(foliage):
        return np.empty((0, 2), int), np.vstack([water, foliage])
    gap = np.maximum(np.abs(water[:, None, 0] - foliage[None, :, 0]),
                     np.abs(water[:, None, 1] - foliage[None, :, 1]))
    water_near = gap.min(1) <= radius
    foliage_near = gap.min(0) <= radius
    oasis = np.vstack([water[water_near], foliage[foliage_near]])
    plain = np.vstack([water[~water_near], foliage[~foliage_near]])
    return oasis, plain


def share_at(track, cells):
    """Share of the ticks in `track` spent within REACH of any cell in `cells`."""
    if not len(cells) or not len(track):
        return 0.0
    gap = np.maximum(np.abs(track[:, None, 0] - cells[None, :, 0]), np.abs(track[:, None, 1] - cells[None, :, 1]))
    return float((gap.min(1) <= REACH).mean())


def lives(directory, radius, landmark, window):
    """One row per agent that reached the landmark: what it did in the window before it, and how long it then lived."""
    rows = []
    for path in sorted(glob.glob(str(pathlib.Path(directory) / "**" / "episode_*.pt"), recursive=True)):
        data = torch.load(path, weights_only=False)
        tiles = np.asarray(data["tiles"])
        oasis, plain = resource_cells(tiles, radius)
        for agent, record in data["agents"].items():
            track = np.asarray(record["trajectory"])
            if record["death_tick"] is None or bool(record.get("censored", False)) or len(track) <= landmark:
                continue  # still alive when the episode ended, or never reached the landmark: remaining life unknown
            death = int(record["death_tick"])
            piece = track[max(0, landmark - window):landmark]
            rows.append({"episode": int(data["meta"]["episode"]), "agent": int(agent),
                         "oasis_share": share_at(piece, oasis), "plain_share": share_at(piece, plain),
                         "remaining": death - landmark, "oasis_cells": len(oasis)})
    return pd.DataFrame(rows)


def slope(frame, column, rng, draws=DRAWS):
    """Least-squares slope of remaining life on `column`, with an episode-bootstrap interval."""
    x, y = frame[column].to_numpy(float), frame.remaining.to_numpy(float)
    episodes, index = np.unique(frame.episode.to_numpy(), return_inverse=True)
    per = lambda v: np.bincount(index, weights=v, minlength=len(episodes))
    n, sx, sy = per(np.ones_like(x)), per(x), per(y)
    sxx, sxy = per(x * x), per(x * y)
    w = np.vstack([np.ones(len(episodes)),
                   *[np.bincount(rng.integers(0, len(episodes), len(episodes)), minlength=len(episodes))
                     for _ in range(draws)]]).astype(float)
    n_, x_, y_, xx_, xy_ = (w @ v for v in (n, sx, sy, sxx, sxy))
    var = n_ * xx_ - x_ * x_
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(var > 0, (n_ * xy_ - x_ * y_) / var, np.nan)
    lo, hi = np.nanpercentile(beta[1:], [2.5, 97.5])
    return float(beta[0]), float(lo), float(hi)


def summarise(frame, name, rng):
    rows = []
    if len(frame) < 50:
        return rows
    for column in ("oasis_share", "plain_share"):
        point, lo, hi = slope(frame, column, rng)
        rows.append({"run": name, "metric": f"ticks of life per unit {column}", "value": point,
                     "ci_low": lo, "ci_high": hi, "agents": len(frame)})
    quartile = pd.qcut(frame.oasis_share.rank(method="first"), 4, labels=False)
    for q in range(4):
        part = frame[quartile == q]
        rows.append({"run": name, "metric": f"remaining life, oasis-share quartile {q + 1}",
                     "value": float(part.remaining.mean()), "ci_low": float(part.oasis_share.min()),
                     "ci_high": float(part.oasis_share.max()), "agents": len(part)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--radius", type=int, default=2, help="how close the other resource must be to make an oasis")
    ap.add_argument("--landmark", type=int, default=60, help="age every agent must reach to enter the comparison")
    ap.add_argument("--window", type=int, default=40, help="ticks before the landmark that behaviour is read from")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    out = []
    for directory in args.dirs:
        name = pathlib.Path(directory).name.replace("pilot_", "")
        frame = lives(directory, args.radius, args.landmark, args.window)
        if frame.empty:
            raise SystemExit(f"{directory}: no agent reached tick {args.landmark}")
        out += summarise(frame, name, rng)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
