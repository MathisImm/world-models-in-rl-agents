from nmmo.core.terrain import MapGenerator, spawn_profession_resources, Terrain
from nmmo.lib import utils, vec_noise, material
import numpy as np
from scipy import stats
from scipy.ndimage import convolve


# terrain_types = [
#     material.Water.index,
#     material.Grass.index,
#     material.Foilage.index,
#     material.Stone.index,
#     material.Ore.index,
#     material.Tree.index,
#     material.Crystal.index,
#     material.Herb.index,
#     material.Fish.index
# ]

def generate_random_terrain(config):
    terrain_types = [
        Terrain.WATER,
        Terrain.GRASS,
        Terrain.FOILAGE,
        Terrain.STONE,
        Terrain.ORE,
        Terrain.TREE,
        Terrain.CRYSTAL,
        Terrain.HERB,
        Terrain.FISH
    ]
    terrain_types_walkable = [
        Terrain.GRASS,
        Terrain.FOILAGE,
        Terrain.ORE,
        Terrain.TREE,
        Terrain.CRYSTAL,
        Terrain.HERB,
    ]
    size = config.MAP_SIZE
    terrain = np.zeros((size, size))
    tiles = np.zeros((size, size), dtype=int)
    n = size//2 + 1
    border = config.MAP_BORDER
    l1 = utils.l1_map(size)
    random_tiles = np.random.choice(terrain_types, size=(n,n), replace=True)
    tiles[border:-border+1, border:-border+1] = random_tiles
    tiles[l1 == border] = np.random.choice(terrain_types_walkable, size=(4*(size//2)), replace=True)

    return terrain, tiles

# @jit(nopython=True)
# def check_neighborhood(mask, r, c, distance=2):
#     """Check if there are any occupied cells within the specified distance."""
#     rows, cols = mask.shape
#     for i in range(max(0, r - distance), min(rows, r + distance + 1)):
#         for j in range(max(0, c - distance), min(cols, c + distance + 1)):
#             if mask[i, j]:
#                 return False
#     return True
#
#
# def generate_grid_optimized(rows, cols, num_values, max_tries):
#     """Generate a grid with values placed at least 3 cells apart."""
#     grid = np.ones((rows, cols), dtype=np.int32) * 2
#     mask = np.zeros((rows, cols), dtype=bool)
#
#     # Pre-compute valid positions (not on edges)
#     valid_positions = [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1)]
#     np.random.shuffle(valid_positions)
#     position_index = 0
#
#     placed = 0
#     tries = 0
#
#     while placed < num_values and tries < max_tries and position_index < len(valid_positions):
#         # Get next position from shuffled list instead of random generation each time
#         r, c = valid_positions[position_index]
#         position_index += 1
#
#         if not mask[r, c]:
#             if check_neighborhood(mask, r, c):
#                 grid[r, c] = np.random.choice([1, 4])
#                 mask[r, c] = True
#                 placed += 1
#
#         tries += 1
#
#         # If we've gone through all positions, reshuffle and start again
#         if position_index >= len(valid_positions):
#             np.random.shuffle(valid_positions)
#             position_index = 0
#
#     # print(f"Placed {placed}/{num_values} values in {tries} tries")
#     return grid

def generate_grid(rows, cols, num_values, max_tries, structured_shape=(1,1)):
    grid = np.ones((rows, cols), dtype=int)*2
    mask = np.zeros((rows, cols), dtype=bool)  # Tracks placed values
    x, y = structured_shape
    kernel = np.ones((int(3 + 2 * np.ceil((x+1)/2)), int(3 + 2 * np.ceil((y+1)/2))))  # for a 3 cell distance
    l_x, r_x = int(np.ceil(x/2)-1), int(x/2)
    l_y, r_y = int(np.ceil(y/2)-1), int(y/2)
    # specials = np.ones((num_values), dtype=int)
    # specials[::2] = 4
    placed = 0
    tries = 0
    while placed < num_values and tries < max_tries:
        r, c = np.random.randint(l_x+1, rows-r_x-1), np.random.randint(l_y+1, cols-r_y-1)

        if not mask[r, c]:  # If spot is empty
            # Check neighborhood
            masked_area = convolve(mask.astype(int), kernel, mode='constant') # maybe optimize this into something more efficient?
            if masked_area[r, c] == 0:  # No close neighbors
                grid[r-l_x:r+r_x+1, c-l_y:c+r_y+1] = np.random.choice([1, 4])
                mask[r-l_x:r+r_x+1, c-l_y:c+r_y+1] = True  # Mark as occupied
                placed += 1
        tries += 1


    return grid


def place_specials_mxn(height, width, num_to_place, m, n):
    """
    Place up to num_to_place special values (randomly 1 or 4) in a height x width array initialized with 2s,
    ensuring that in every m x n subarray there is at most one special. Uses a conservative local masking approach
    without full-array convolution.

    Parameters
    ----------
    height : int
        Number of rows of the array.
    width : int
        Number of columns of the array.
    num_to_place : int
        Desired number of special values to place.
    m : int
        Number of rows in the sliding window.
    n : int
        Number of columns in the sliding window.

    Returns
    -------
    A : np.ndarray, shape (height, width)
        Array filled with 2s and with placed specials (1 or 4).
    placed : int
        Number of specials actually placed (may be < num_to_place if full under constraint).
    """

    # Initialize array with base value 2
    A = np.full((height, width), 2, dtype=int)
    valid = np.ones((height, width), dtype=bool)

    placed = 0
    # Precompute random choices for special values

    # specials = np.random.choice([1, 4], size=num_to_place)
    # half the special are foliage and the others water
    specials = np.ones((num_to_place), dtype=int)
    specials[::2] = 4

    while placed < num_to_place and valid.any():
        # pick a random valid position
        valid_positions = np.argwhere(valid)
        idx = np.random.choice(len(valid_positions))
        i, j = valid_positions[idx]

        # assign special value
        A[i, j] = specials[placed]
        placed += 1

        # mark all positions whose m x n window would include (i, j) as invalid
        x0 = max(i - (m - 1), 0)
        x1 = min(i + (m - 1), height - 1)
        y0 = max(j - (n - 1), 0)
        y1 = min(j + (n - 1), width - 1)

        valid[x0:x1+1, y0:y1+1] = False

    return A, placed

def place_specials_dense(height, width, num_to_place, m, n, attempts_per_special=200, move_radius=2, shuffle_types=False):
    """Place specials with at most one per m x n window, denser than place_specials_mxn but just as disordered.

    place_specials_mxn drops specials at random valid cells until none is left, which jams at about two thirds of what
    the constraint allows. Here that random placement is followed by a repair phase: a random empty cell that conflicts
    with exactly one special is chosen, that special is moved to a free cell nearby (up to move_radius), and the cell
    is taken. The arrangement therefore stays a random packing (no lattice an agent could extrapolate) while reaching
    a higher density. Returns (array, placed); placed < num_to_place when the repair phase runs out of attempts.

    Resource types: half water, half foliage. Without shuffle_types they alternate in row-major cell order, so the next
    resource along a row is always the other type - a regularity an agent could exploit; that variant is kept only so
    the runs trained on it (generator structured_dense) keep their maps. shuffle_types assigns the types by a random
    permutation (generator structured_dense_shuffled).
    """
    A = np.full((height, width), 2, dtype=int)
    occupied = np.zeros((height, width), dtype=bool)
    valid = np.ones((height, width), dtype=bool)

    def free(r, c):
        """The cell is inside the map and no special sits in any m x n window containing it."""
        return (0 <= r < height and 0 <= c < width
                and not occupied[max(r - m + 1, 0):r + m, max(c - n + 1, 0):c + n].any())

    def take(r, c):
        occupied[r, c] = True
        valid[max(r - m + 1, 0):r + m, max(c - n + 1, 0):c + n] = False

    placed = 0
    while placed < num_to_place and valid.any():  # random sequential placement, as in place_specials_mxn
        positions = np.argwhere(valid)
        r, c = positions[np.random.randint(len(positions))]
        take(r, c)
        placed += 1

    budget = attempts_per_special * max(num_to_place - placed, 0)
    while placed < num_to_place and budget > 0:
        budget -= 1
        r, c = np.random.randint(height), np.random.randint(width)
        window = occupied[max(r - m + 1, 0):r + m, max(c - n + 1, 0):c + n]
        if occupied[r, c] or window.sum() != 1:
            continue  # empty cells blocked by a single special are the ones a small move can free
        offset = np.argwhere(window)[0]
        blocker = (max(r - m + 1, 0) + offset[0], max(c - n + 1, 0) + offset[1])
        occupied[blocker] = False
        moves = [(blocker[0] + dr, blocker[1] + dc)
                 for dr in range(-move_radius, move_radius + 1) for dc in range(-move_radius, move_radius + 1)
                 if (dr or dc)]
        np.random.shuffle(moves)
        for new_r, new_c in moves:
            if free(new_r, new_c) and not (abs(new_r - r) <= m - 1 and abs(new_c - c) <= n - 1):
                occupied[new_r, new_c] = True
                occupied[r, c] = True
                placed += 1
                break
        else:
            occupied[blocker] = True

    cells = np.argwhere(occupied)
    specials = np.ones(len(cells), dtype=int)
    specials[::2] = 4  # half foliage, half water, as in place_specials_mxn
    if shuffle_types:
        np.random.shuffle(specials)
    A[cells[:, 0], cells[:, 1]] = specials
    return A, len(cells)


def place_random(height, width, num_to_place, stone=False):
    """
    Places  num_to_place special values.

    Parameters
    ----------
    height : int
        Number of rows of the array.
    width : int
        Number of columns of the array.
    num_to_place : int
        Desired number of special values to place.

    Returns
    -------
    A : np.ndarray, shape (height, width)
        Array filled with 2s and with placed specials (1 or 4).
    placed : int
        Number of specials actually placed (may be < num_to_place if full under constraint).
    """

    # Initialize array with base value 2
    A = np.full(height * width, 2, dtype=int)
    if stone:
        third =num_to_place // 3
        A[:third] = 1
        A[third :2*third] = 4
        A[2*third:num_to_place] = 5
    else:
        A[:num_to_place//2] = 1
        A[num_to_place//2:num_to_place] = 4

    np.random.shuffle(A)
    A = A.reshape((height, width))
    return A


def generate_structured_terrain(config, new=False, unstructured=False, stone=False, dense=False, shuffled=False):
    size = config.MAP_SIZE
    terrain = np.zeros((size, size))
    tiles = np.zeros((size, size), dtype=int)
    n = size // 2 - 3
    border = config.MAP_BORDER
    # x, y = config.STRUCTURED_SHAPE
    if dense:
        new_tiles, placed = place_specials_dense(n, n, config.TILES, config.STRUCTURED_SHAPE[0] + 2,
                                                 config.STRUCTURED_SHAPE[1] + 2, shuffle_types=shuffled)
        if shuffled and placed < config.TILES:
            # the legacy generators keep their silent shortfall so their maps stay reproducible; the new one refuses
            raise ValueError(f"structured_dense_shuffled placed {placed} of {config.TILES} tiles on a {n}x{n} grid")
    elif new:
        new_tiles,_ = place_specials_mxn(n, n, config.TILES, config.STRUCTURED_SHAPE[0]+2, config.STRUCTURED_SHAPE[1]+2) # quick way, can be probably done better
    elif stone and unstructured:
        new_tiles = place_random(n, n, config.TILES, stone=True)
    elif unstructured:
        new_tiles = place_random(n,n, config.TILES)
    else:
        new_tiles = generate_grid(n, n, config.TILES, config.TRIES, config.STRUCTURED_SHAPE)

    tiles[border:-border+1, border:-border+1] = 2
    tiles[border+2:-border-1, border+2:-border-1] = new_tiles

    return terrain, tiles


# Generators seeded with np.random.seed(map index + map_seed + offsets) in AdaptedMapGenerator.generate_map, and
# generators seeded by map index only (AdaptedTerrain; train/probe maps separated by TERRAIN_FLIP_SEED).
SEEDED_GENERATORS = ("random", "structured", "structured_new", "structured_dense", "structured_dense_shuffled",
                     "unstructured")
INDEX_SEEDED_GENERATORS = ("original",)


class AdaptedMapGenerator(MapGenerator):
    def generate_map(self, idx, np_random=None):
        '''Generate a single map

        The default method is a relatively complex multiscale perlin noise method.
        This is not just standard multioctave noise -- we are seeding multioctave noise
        itself with perlin noise to create localized deviations in scale, plus additional
        biasing to decrease terrain frequency towards the center of the map

        We found that this creates more visually interesting terrain and more deviation in
        required planning horizon across different parts of the map. This is by no means a
        gold-standard: you are free to override this method and create customized terrain
        generation more suitable for your application. Simply pass MAP_GENERATOR=YourMapGenClass
        as a config argument.'''
        config = self.config
        seed = (idx + 1)
        if getattr(config, 'MAP_SEED', None) is not None:
            seed += config.MAP_SEED
        if config.DATA_GEN:
            seed += 500000
        if config.TERRAIN_FLIP_SEED:
            seed += 500000
        if config.NEW_GENERATOR == "random":
            np.random.seed(seed)
            terrain, tiles = generate_random_terrain(config)
        elif config.NEW_GENERATOR == "structured":
            np.random.seed(seed)
            terrain, tiles = generate_structured_terrain(config)
        elif config.NEW_GENERATOR == "structured_new":
            np.random.seed(seed)
            terrain, tiles = generate_structured_terrain(config, new=True)
        elif config.NEW_GENERATOR == "structured_dense":
            np.random.seed(seed)
            terrain, tiles = generate_structured_terrain(config, dense=True)
        elif config.NEW_GENERATOR == "structured_dense_shuffled":
            np.random.seed(seed)
            terrain, tiles = generate_structured_terrain(config, dense=True, shuffled=True)
        elif config.NEW_GENERATOR == "unstructured":
            np.random.seed(seed)
            terrain, tiles = generate_structured_terrain(config, unstructured=True)
        elif config.NEW_GENERATOR == "unstructured_stone":
            terrain, tiles = generate_structured_terrain(config, unstructured=True, stone=True)
        elif config.TERRAIN_SYSTEM_ENABLED:
            # AdaptedTerrain seeds by map index only: map_seed and the data_gen offset do not apply, and probe maps are
            # kept apart from the training maps by TERRAIN_FLIP_SEED (negative seeds).
            if getattr(config, 'MAP_SEED', None):
                raise ValueError(f"generator {config.NEW_GENERATOR!r} seeds maps by index only; "
                                 f"map_seed must be 0, got {config.MAP_SEED}")
            if not hasattr(self, 'interpolaters'):
                self.interpolaters = None
            terrain, tiles, _ = AdaptedTerrain.generate_terrain(config, idx, self.interpolaters)
            if config.PROFESSION_SYSTEM_ENABLED:
                spawn_profession_resources(config, tiles, np_random)
        else:
            size = config.MAP_SIZE
            terrain = np.zeros((size, size))
            tiles = np.zeros((size, size), dtype=object)

            for r in range(size):
                for c in range(size):
                    linf = max(abs(r - size // 2), abs(c - size // 2))
                    if linf <= size // 2 - config.MAP_BORDER:
                        tiles[r, c] = Terrain.GRASS
                    else:
                        tiles[r, c] = Terrain.VOID

            if config.PROFESSION_SYSTEM_ENABLED:
                spawn_profession_resources(config, tiles, np_random)

        return terrain, tiles

class AdaptedTerrain(Terrain):
    @staticmethod
    def generate_terrain(config, map_id, interpolaters):
        center = config.MAP_CENTER
        border = config.MAP_BORDER
        size = config.MAP_SIZE
        frequency = config.TERRAIN_FREQUENCY
        offset = config.TERRAIN_FREQUENCY_OFFSET
        octaves = center // config.TERRAIN_TILES_PER_OCTAVE

        # Compute a unique seed based on map index
        # Flip seed used to ensure train/eval maps are different
        seed = map_id + 1
        if config.TERRAIN_FLIP_SEED:
            seed = -seed

        # Log interpolation factor
        if not interpolaters:
            interpolaters = np.logspace(config.TERRAIN_LOG_INTERPOLATE_MIN,
                                        config.TERRAIN_LOG_INTERPOLATE_MAX, config.MAP_N)

        interpolate = interpolaters[map_id]

        # Data buffers
        val = np.zeros((size, size, octaves))
        scale = np.zeros((size, size, octaves))
        s = np.arange(size)
        X, Y = np.meshgrid(s, s)

        # Compute noise over logscaled octaves
        start = frequency
        end = min(start, start - np.log2(center) + offset)
        for idx, freq in enumerate(np.logspace(start, end, octaves, base=2)):
            val[:, :, idx] = vec_noise.snoise2(seed * size + freq * X, idx * size + freq * Y)

        # Compute L1 distance
        l1 = utils.l1_map(size)

        # Interpolation Weights
        rrange = np.linspace(-1, 1, 2 * octaves - 1)
        pdf = stats.norm.pdf(rrange, 0, interpolate)
        pdf = pdf / max(pdf)
        high = center / 2
        delta = high / octaves

        # Compute perlin mask
        noise = np.zeros((size, size))
        X, Y = np.meshgrid(s, s)
        expand = int(np.log2(center)) - 2
        for idx, octave in enumerate(range(expand, 1, -1)):
            freq, mag = 1 / 2 ** octave, 1 / 2 ** idx
            noise += mag * vec_noise.snoise2(seed * size + freq * X, idx * size + freq * Y)

        noise -= np.min(noise)
        noise = octaves * noise / np.max(noise) - 1e-12
        noise = noise.astype(int)

        # Compute L1 and Perlin scale factor
        for i in range(octaves):
            start = octaves - i - 1
            scale[l1 <= high] = np.arange(start, start + octaves)
            high -= delta

        start = noise - 1
        l1_scale = np.clip(l1, 0, size // 2 - border - 2)
        l1_scale = l1_scale / np.max(l1_scale)
        for i in range(octaves):
            idxs = l1_scale * scale[:, :, i] + (1 - l1_scale) * (start + i)
            scale[:, :, i] = pdf[idxs.astype(int)]

        # Blend octaves
        std = np.std(val)
        val = val / std
        val = scale * val
        val = np.sum(scale * val, -1)
        val = std * val / np.std(val)
        val = 0.5 + np.clip(val, -1, 1) / 2

        # Transform fractal noise to terrain
        matl = fractal_to_material(config, val)
        matl = process_map_border(config, matl, l1)

        return val, matl, interpolaters

def fractal_to_material(config, fractal, all_grass=False):
    size = config.MAP_SIZE
    matl_map = np.zeros((size, size), dtype=np.int16)
    for y in range(size):
        for x in range(size):
            if all_grass:
                matl_map[y, x] = Terrain.GRASS
                continue

            v = fractal[y, x]
            if v <= config.TERRAIN_WATER:
                mat = Terrain.WATER
            elif v <= config.TERRAIN_GRASS:
                mat = Terrain.GRASS
            elif v <= config.TERRAIN_FOILAGE:
                mat = Terrain.FOILAGE
            else:
                mat = Terrain.STONE
            matl_map[y, x] = mat
    return matl_map

def process_map_border(config, matl_map, l1=None):
    size = config.MAP_SIZE
    border = config.MAP_BORDER
    if l1 is None:
        l1 = utils.l1_map(size)

    # Void and grass border
    matl_map[l1 > size / 2 - border] = material.Void.index
    matl_map[l1 == size // 2 - border] = material.Grass.index
    edge = l1 == size // 2 - border - 1
    stone = (matl_map == material.Stone.index) | (matl_map == material.Water.index)
    # change from foilage to stone
    matl_map[edge & stone] = material.Grass.index
    return matl_map