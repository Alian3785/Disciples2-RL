"""Land fronts for the rod planters of S100–S106."""
import hashlib
import os
from pathlib import Path

import numpy as np

from stoix.envs import number_grid_land as land


# GVars.dbf ROD_RANGE is passed to the fort spread as a quota, not a radius.
ROD_GROWTH = 2


def _fronts(size, rings, sources, count, prefix):
    """Block other rods' mine rims before building the four-way front.

    An occupied rim can close a passage or change equal-distance tie order.
    Index only the other mines reachable from this planting tile. Each bit
    in the compact index stands for one such rim, in scenario order.
    """
    masks = np.zeros(count, np.uint32)
    bases = np.full(count, -1, np.int32)
    reach = np.zeros(size * size, np.uint32)
    starts = [0]
    soil = []
    for source, site, own, rejected in sources:
        if bases[source] >= 0:
            raise ValueError("The seven Legions maps require disjoint mine rims")
        initial = land.land_order(size, site, rejected)
        # Additional occupied rims can only remove reachable cells. Include
        # every planting position for a mine, even if its order differs.
        reach[list(initial)] |= np.uint32(1 << (source if own is None else own))
        reachable = set(initial)
        others = [k for k, rim in enumerate(rings) if k != own and
                  any(y * size + x in reachable for y, x in rim)]
        masks[source] = sum(1 << k for k in others)
        bases[source] = len(soil)
        for active in range(1 << len(others)):
            sealed = rejected.union(*(rings[k] for bit, k in enumerate(others) if active >> bit & 1))
            order = land.land_order(size, site, sealed) if active else initial
            soil.append(np.asarray(order, np.uint16))
            starts.append(starts[-1] + len(order))
    return {prefix + "_mask": masks, prefix + "_base": bases, prefix + "_reach": reach,
            prefix + "_start": np.asarray(starts, np.int32),
            prefix + "_soil": np.concatenate(soil) if soil else np.zeros(1, np.uint16)}


def _tables(size, mines, centers, barriers, prefix):
    """Compile once per layout, including each state of a mountain pass."""
    mines = tuple(map(tuple, mines))
    key = hashlib.sha256(Path(__file__).read_bytes() + Path(land.__file__).read_bytes())
    key.update(repr((prefix, size, mines, centers, [sorted(r) for r in barriers])).encode())
    cache = Path(__file__).parent / ".cache" / "rods" / (key.hexdigest() + ".npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return dict(data)
    rings = [{(y + dy, x + dx) for dy, dx in land.MINE_RING
              if 0 < y + dy < size - 1 and 0 < x + dx < size - 1} for y, x in mines]
    if prefix == "rod":
        blocked, = barriers
        count = size * size
        sources = ((p[0] * size + p[1], p, j, blocked)
                   for j, rim in enumerate(rings) for p in sorted(rim - blocked))
    else:
        count = len(centers)
        sources = ((j, tuple(p), None, frozenset(barriers[j])) for j, p in enumerate(centers))
    tables = _fronts(size, rings, sources, count, prefix)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, **tables)
    tmp.replace(cache)
    return tables


def rod_tables(size, mines, blocked, water, forts):
    rejected = frozenset((*mines, *blocked, *water, *forts))
    return _tables(size, mines, (), [rejected], "rod")


def fort_tables(size, mines, centers, rejected):
    return _tables(size, mines, centers, rejected, "fort")


def front_index(tables, prefix, source, rods):
    """Host equivalent of front_index in rod_land.cuh."""
    mask = int(tables[prefix + "_mask"][source])
    index = int(tables[prefix + "_base"][source])
    active = rods & mask
    while active:
        index += 1 << (mask & ((active & -active) - 1)).bit_count()
        active &= active - 1
    return index
