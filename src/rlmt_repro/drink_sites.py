"""Where an agent drank and which water it treats as home: one rule for the probe targets and the rollout logging.

NMMO restores water when the agent starts a step next to a water tile. In the recorded pilot collections every rise of
the water level at age t has a water cell among the four neighbours of the position at age t - 1 (m64 structured 63,
m64 unstructured 63 and sbig_long, about 250,000 rises; never only diagonally, never on the tile), so a drink is
credited to those cells. Rises at most BOUT_GAP ages apart form one drinking bout, and a cell is credited once per bout.

  * home water: the cell with the most bouts so far (ties: the one used last, then row-major). Agents on dense
    structured maps drink 86-89 % of their bouts at one of about three cells. At sampled states the home is the
    nearest remembered water cell in 80 % (m64 structured 63), 78 % (m64 unstructured 63) and 92 % (sbig_long) of
    records, and lies 90 degrees or more from it in 14 / 8 / 1.5 %;
  * last drink site: the cell of the latest drink, the nearest to the agent when several were next to it (ties
    row-major); the same cell as the home in 86-93 % of sampled states on those pilots.

A rise without a neighbouring water cell raises: it would mean the vitals and positions are out of step.

Eating follows the same bout rule with one difference in reach. NMMO's Food skill uses `harvest`, which takes the tile
*under* the agent, where Water uses `harvest_adjacent` (nmmo/systems/skill.py). A food rise at age t is therefore
credited to the foliage cell the agent stood on at age t - 1, never to a neighbour: DrinkMemory(on_tile=True).
"""
BOUT_GAP = 2
NEIGHBOURS = ((-1, 0), (0, -1), (0, 1), (1, 0))  # row-major


def drinking_cells(water, position, on_tile=False):
    """Resource cells the agent at `position` harvests from, row-major; `water` is a set of (row, col).

    The four neighbours for water; with on_tile, the cell itself (foliage, which is eaten standing on it)."""
    r, c = int(position[0]), int(position[1])
    if on_tile:
        return [(r, c)] if (r, c) in water else []
    return [(r + dr, c + dc) for dr, dc in NEIGHBOURS if (r + dr, c + dc) in water]


class DrinkMemory:
    """Drinking history of one life, fed with every rise of its water level in age order."""

    def __init__(self, on_tile=False):
        self.on_tile = on_tile   # True for eating: foliage is harvested from the tile under the agent
        self.bouts = {}          # cell -> [bouts, age of its latest drink]
        self.last_age = None
        self.last_cells = ()
        self._bout = set()       # cells already credited in the current bout

    def drink(self, age, previous_position, water):
        """The water level rose at `age`; the agent stood at `previous_position` at age - 1."""
        cells = drinking_cells(water, previous_position, self.on_tile)
        if not cells:
            what = "food rose at age {} without a foliage cell under {}" if self.on_tile else \
                "water rose at age {} without a water cell next to {}"
            raise ValueError(what.format(age, tuple(previous_position)))
        if self.last_age is not None and age <= self.last_age:
            raise ValueError(f"drinks must come in age order ({age} after {self.last_age})")
        if self.last_age is None or age - self.last_age > BOUT_GAP:
            self._bout = set()
        for cell in cells:
            entry = self.bouts.setdefault(cell, [0, age])
            if cell not in self._bout:
                entry[0] += 1
                self._bout.add(cell)
            entry[1] = age
        self.last_age, self.last_cells = age, tuple(cells)

    def home(self):
        """(cell, bouts) of the home water, or None before the first drink."""
        if not self.bouts:
            return None
        cell = max(self.bouts, key=lambda k: (self.bouts[k][0], self.bouts[k][1], -k[0], -k[1]))
        return cell, self.bouts[cell][0]

    def last_site(self, position):
        """Cell of the latest drink nearest to `position`, or None before the first drink."""
        if not self.last_cells:
            return None
        r, c = int(position[0]), int(position[1])
        return min(self.last_cells, key=lambda k: ((k[0] - r) ** 2 + (k[1] - c) ** 2, k))
