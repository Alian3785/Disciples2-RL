"""Static territory rules shared by JAX and the standalone CUDA campaign.

No framework imports here. The two simulators use the same source orders,
fort geometry, mine chains, quotas and resource types. See docs/WORLD.md.
"""
from functools import lru_cache

MANA_KINDS = ('infernal', 'life', 'death', 'runes', 'elves')
RESOURCE_KINDS = ('gold',) + MANA_KINDS
RESOURCE_NAMES = ('Золото', 'Мана преисподней', 'Мана жизни', 'Мана смерти', 'Мана рун', 'Мана эльфов')
CITY_BONUS = (0, 10, 15, 20, 25, 30)
CITY_COST = (0, 150, 250, 500, 750, 0)
CITY_GROWTH = (0, 15, 15, 20, 20, 25)
CITY_CAPTURE_PERCENT = 100  # Installed GVars T_CAPTURE; see docs/WORLD.md.
CAPITAL_GROWTH = 10
MINE_INCOME = 50
MAX_RESOURCE = 9999
FACTION_MANA = dict(legions=0, empire=1, undead_hordes=2, mountain_clans=3, elves=4)


def base_income(faction, passive_mana=True):
    return [100] + [25 if passive_mana and i == FACTION_MANA[faction] else 0 for i in range(5)]


# Discipl2.exe table 0x6ef018 as (dr, dc): the land front spreads in four directions.
LAND_STEPS = ((1,0),(-1,0),(0,1),(0,-1))
# Discipl2.exe table 0x6f1690 as (dr, dc): the ring a painted tile checks for a mine.
MINE_RING = ((-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1))


def _heap_push(heap, item):
    """MSVC push_heap of a minimum-depth heap; equal depths keep the original's order."""
    heap.append(item)
    hole = len(heap)-1
    while hole > 0 and item[0] < heap[(hole-1)//2][0]:
        heap[hole] = heap[(hole-1)//2]
        hole = (hole-1)//2
    heap[hole] = item


def _heap_pop(heap):
    """MSVC pop_heap: Discipl2.exe 0x5e1f2f, sift the hole down, then the last item up."""
    top, last = heap[0], heap.pop()
    if not heap:
        return top
    hole, child = 0, 2
    while child < len(heap):
        if heap[child-1][0] < heap[child][0]:
            child -= 1
        heap[hole] = heap[child]
        hole, child = child, 2*child+2
    if child == len(heap):
        heap[hole] = heap[child-1]
        hole = child-1
    while hole > 0 and last[0] < heap[(hole-1)//2][0]:
        heap[hole] = heap[(hole-1)//2]
        hole = (hole-1)//2
    heap[hole] = last
    return top


@lru_cache(maxsize=64)
def land_order(size, start, rejected):
    """Tiles one source's land front visits, in the original order (Discipl2.exe 0x5e1499).

    A rejected tile (0x5e119b) is neither painted nor spread through. Tiles the owner
    already has are spread through for free, so the order does not depend on ownership.
    The start tile itself, the middle of a fort, is never painted.
    """
    heap, seen, order = [], {start}, []

    def spread(tile, depth):
        for dr, dc in LAND_STEPS:
            r, c = tile[0]+dr, tile[1]+dc
            if 0 < r < size-1 and 0 < c < size-1:
                _heap_push(heap, (depth+1, r, c))

    spread(start, 1)
    while heap:
        depth, r, c = _heap_pop(heap)
        if (r, c) in seen:
            continue
        seen.add((r, c))
        if (r, c) not in rejected:
            order.append(r*size+c)
            spread((r, c), depth)
    return tuple(order)


def fort_center(tiles):
    """Where a fort's front starts: corner + size/2, Discipl2.exe 0x5dac34."""
    rows, columns = [t[0] for t in tiles], [t[1] for t in tiles]
    return (min(rows)+(max(rows)-min(rows)+1)//2, min(columns)+(max(columns)-min(columns)+1)//2)


def land_layout(game_map, capital_position, mine_tiles, water):
    """Return each fort's ordered front and the flat initial owner grid."""
    size = int(game_map['size'])
    city_specs = game_map.get('cities', [])
    def tiles(points):
        return {tuple(p) for p in points}

    def footprint(spec):
        return tiles(spec['footprint']) if 'footprint' in spec else {tuple(spec['position'])}

    capital = tiles(game_map.get('capital_footprint', [capital_position]))
    cities = [footprint(c) for c in city_specs]
    opponents = [footprint(s) for s in game_map.get('enemy_territory_sources', [])]
    # Discipl2.exe 0x5e119b, 0x5e5c82: real players' forts stop a front except its own
    # source. Neutral cities, sites, ruins and ordinary landmarks do not stop it.
    real_forts = [capital, *(f for f, c in zip(cities, city_specs) if not c.get('neutral', True)), *opponents,
                  *(footprint(c) for c in game_map.get('enemy_capitals', []))]
    ground = tiles(game_map.get('land_blocked', game_map.get('obstacles', []))) | water | mine_tiles
    forts = (capital, *cities, *opponents)
    orders = [land_order(size, fort_center(fort),
                         frozenset(ground.union(*(f for f in real_forts if f is not fort))-fort))
              for fort in forts]
    owners = [0]*(size*size)
    for r, c in game_map.get('foreign_land', []):
        owners[r*size+c] = 2
    for fort in opponents:
        for r, c in fort:
            owners[r*size+c] = 2
    for r, c in game_map.get('starting_land', capital):
        owners[r*size+c] = 1
    return orders, owners


def mine_masks(size, mines, water):
    """Return the mine touch and chained paint bitsets for every map cell."""
    # Discipl2.exe 0x60c3b5/0x60c411: a painted tile that touches a mine also paints the
    # mine and its ring, outside the quota; those tiles can touch further mines in turn.
    # Both tables hold one bit per mine: a tile's touch_bits name the mine it touches, its
    # paint_bits every mine whose touch paints it.
    if len(mines) > 32:
        raise ValueError('A map holds at most 32 mines')
    index = {tile: i for i, tile in enumerate(mines)}

    def touched(r, c):
        return next((index[(r+dr, c+dc)] for dr, dc in MINE_RING if (r+dr, c+dc) in index),
                    index.get((r, c), -1))

    touch = [0]*(size*size)
    paint = [0]*(size*size)
    def inside(r, c):
        return 0 < r < size-1 and 0 < c < size-1

    for i, (r, c) in enumerate(mines):
        for dr, dc in ((0,0), *MINE_RING):
            if inside(r+dr, c+dc):
                touch[(r+dr)*size+c+dc] = 1 << touched(r+dr, c+dc)
        pending, done = [i], {i}
        while pending:
            mr, mc = mines[pending.pop()]
            for dr, dc in ((0,0), *MINE_RING):
                tile = (mr+dr, mc+dc)
                if inside(*tile) and tile not in water:
                    paint[tile[0]*size+tile[1]] |= 1 << i
                    chained = touched(*tile)
                    if chained >= 0 and chained not in done:
                        done.add(chained)
                        pending.append(chained)
    return touch, paint
