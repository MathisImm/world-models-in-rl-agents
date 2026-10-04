"""Distances on the map the way an agent has to cover them: Manhattan moves, and the walk around what it cannot enter.

Moves are 4-connected, so the straight-line distance between two cells understates how far apart they are and the
Chebyshev distance understates it more; Manhattan is the number of moves on an open map. The walk is the number of
moves on the actual map, around water, stone and the void border: how much further than Manhattan it is says whether
"nearest" in the remembered sense is also nearest to reach.

Reaching a resource follows NMMO's rules (nmmo/systems/skill.py): water is drunk from one of its four neighbours
(harvest_adjacent) and cannot be entered; foliage is eaten standing on it (harvest).
"""
from collections import deque

import numpy as np

NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def passable(tiles):
    """Boolean map of the cells an agent can stand on (NMMO's habitable materials)."""
    import nmmo.lib.material as material
    return np.isin(tiles, [m.index for m in material.Habitable.materials])


def manhattan(cells, position):
    """Manhattan distance from `position` to each of `cells` (k, 2)."""
    return np.abs(np.asarray(cells, dtype=np.int64) - np.asarray(position, dtype=np.int64)).sum(-1)


def walk_field(free, start):
    """Moves from `start` to every cell over passable cells (-1 where unreachable); `start` itself counts as free."""
    rows, cols = free.shape
    dist = np.full(free.shape, -1, dtype=np.int64)
    r0, c0 = int(start[0]), int(start[1])
    dist[r0, c0] = 0
    queue = deque([(r0, c0)])
    while queue:
        r, c = queue.popleft()
        for dr, dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and dist[nr, nc] < 0 and free[nr, nc]:
                dist[nr, nc] = dist[r, c] + 1
                queue.append((nr, nc))
    return dist


def walk_to(field, cell, adjacent):
    """Moves needed to use the resource at `cell` given a walk_field: to a free 4-neighbour of it for water
    (adjacent=True), onto it for foliage. -1 if it cannot be reached."""
    r, c = int(cell[0]), int(cell[1])
    if not adjacent:
        return int(field[r, c])
    reach = [field[r + dr, c + dc] for dr, dc in NEIGHBOURS
             if 0 <= r + dr < field.shape[0] and 0 <= c + dc < field.shape[1] and field[r + dr, c + dc] >= 0]
    return int(min(reach)) if reach else -1


def target_geometry(cells, position, free, adjacent):
    """For the remembered cells `cells` (k, 2) of one resource seen from `position`: the index of the nearest
    (Manhattan, ties in the given order), how many there are, how many moves further the second-nearest is (-1 with
    only one), and the detour - moves to use the nearest beyond its Manhattan lower bound (-1 if unreachable)."""
    d = manhattan(cells, position)
    order = np.argsort(d, kind="stable")
    nearest = int(order[0])
    gap = int(d[order[1]] - d[nearest]) if len(d) > 1 else -1
    steps = walk_to(walk_field(free, position), cells[nearest], adjacent)
    bound = max(int(d[nearest]) - (1 if adjacent else 0), 0)
    return nearest, len(d), gap, (steps - bound if steps >= 0 else -1)
