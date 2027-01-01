"""Compile the JAX land orders for the two capitals and two cities in March.

A cell can change hands more than once. Each order has a bit per cell saying
whether its next quota can take that cell. Before a city is captured, the two
capitals are deterministic, so the GPU can select a precomputed daily snapshot.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.append(ROOT)

from stoix.envs.number_grid_land import (
    CAPITAL_GROWTH, CITY_CAPTURE_PERCENT, CITY_GROWTH, CITY_COST, CITY_BONUS,
    MANA_KINDS, MAX_RESOURCE, MINE_INCOME, RESOURCE_KINDS, base_income, land_layout, mine_masks,
)


def pack_masks(values):
    return np.packbits(values, axis=-1, bitorder="little").view("<u4")


class Landscape:
    """Immutable geometry shared by the GPU table compiler and the map exporter."""

    def __init__(self, size, home, capital, empire, cliffs, cities, mines, water, camps):
        if len(cities)!=2 or len(mines)!=6 or len(camps)>96 or size*size>=4095:
            raise ValueError("Invalid March territory layout")
        layout = dict(size=size, capital_footprint=capital, land_blocked=cliffs,
                      cities=[dict(position=gate) for gate,_ in cities],
                      enemy_territory_sources=[dict(footprint=empire)] if empire else [])
        orders, initial = land_layout(layout, home, set(mines), set(water))
        self.start = np.asarray(initial, np.uint8)
        self.touch, self.paint = (np.asarray(a,np.uint8) for a in mine_masks(size,mines,set(water)))
        self.centers = np.array([r*size+c for r,c in mines])
        self.camps = np.array([r*size+c for r,c in camps])
        self.foreign_growth = CAPITAL_GROWTH if empire else 0
        # The Beast Map has no hostile capital. Its fourth ordering is empty.
        if not empire:
            orders.append(())
        # Fort tiles are immutable here. JAX traverses the source's own
        # footprint at no cost and rejects the other capital's footprint.
        if np.any(self.paint[self.start!=0]):
            raise ValueError("A mine can repaint a protected capital")
        for i,order in enumerate(orders):
            if any(initial[k] and initial[k]!=(2 if i==3 else 1) for k in order):
                raise ValueError("Opposing fort in a land traversal")
        self.orders = [np.array([k for k in order if not initial[k]],np.int32) for order in orders]
        water_tiles = [r*size+c for r,c in water]
        if self.paint[water_tiles].any() or any(np.isin(o,water_tiles).any() for o in self.orders):
            raise ValueError("Land can reach a water tile")
        if not np.all(np.isin(self.centers, np.flatnonzero(self.paint))):
            raise ValueError("Missing resource patch")
        self.buffers = self._compile()

    def grow(self, owners, source, quota):
        """One ordered JAX spread. Only fresh cells touch mines, after the quota."""
        order = self.orders[source]
        who = 2 if source==3 else 1
        taken = order[owners[order]!=who][:quota]
        owners[taken] = who
        touched = np.bitwise_or.reduce(self.touch[taken],initial=0)
        if touched:
            owners[(self.paint & touched)!=0] = who

    def night(self, owners, cities=0, levels=()):
        self.grow(owners,0,CAPITAL_GROWTH)
        for i in range(2):
            if cities & (1<<i):
                self.grow(owners,i+1,CITY_GROWTH[levels[i]])
        if self.foreign_growth:
            self.grow(owners,3,self.foreign_growth)

    def amounts(self, owners):
        """Area per side and a six-bit mine mask per side, in resource order."""
        mines = owners[self.centers]
        return (int((owners==1).sum()), int((owners==2).sum()),
                int(np.packbits(mines==1,bitorder="little")[0]),
                int(np.packbits(mines==2,bitorder="little")[0]))

    def _compile(self):
        counts = np.asarray([len(o) for o in self.orders],np.int32)
        # Reindex a common set of changeable cells four ways. Unreachable
        # cells, mine centres and off-front ring cells follow the real prefix.
        # They have ownership bits but never consume a source's quota.
        live = np.unique(np.concatenate([*self.orders, np.flatnonzero(self.paint)]))
        width = (len(live)+31)//32*32
        if width>2048:
            raise ValueError("March land ranks require more than 11 bits")
        by_rank = np.zeros((4,width),np.int32)
        rank = np.full((len(self.start),4),65535,np.uint16)
        for i,order in enumerate(self.orders):
            by_rank[i,:len(live)] = np.concatenate((order,np.setdiff1d(live,order,assume_unique=True)))
            rank[by_rank[i,:len(live)],i] = np.arange(len(live))
        self.by_rank = by_rank
        self.live = live
        camp = np.full(len(self.start),127,np.uint32)
        camp[self.camps] = np.arange(len(self.camps))
        # One pair of words per candidate, already in the order that reads it.
        # The low two 11-bit fields of each word address the four ownership bits.
        a,b,c,d = rank.astype(np.uint32).T
        links = np.stack((a | b<<11 | camp<<22, c | d<<11 | self.touch.astype(np.uint32)<<22),axis=1)
        links = links[by_rank]
        patches = (np.arange(64)[:,None]&self.paint)!=0
        mine_bits = np.packbits(patches[:,self.centers],axis=1,bitorder="little").reshape(-1)
        offset = np.cumsum([0,*patches.sum(axis=1)],dtype=np.int32)
        # Source zero's synthetic tail indexes mine centres and ring cells too.
        patch = np.concatenate([rank[mask,0] for mask in patches])
        if np.any(patch>=width):
            raise ValueError("A mine touches unmapped ground")
        if mine_bits[np.bitwise_or.reduce(self.touch[np.concatenate(self.orders)])]!=63:
            raise ValueError("Unreachable resource on the campaign map")

        daily, available = [], []
        owners = self.start.copy()
        players = np.array([[1],[1],[1],[2]])
        for _ in range(4096):
            area,foreign,own,other = self.amounts(owners)
            seen = np.zeros(96,bool)
            seen[:len(self.camps)] = owners[self.camps]!=0
            daily.append((area | foreign<<12, own | other<<6, *pack_masks(seen)))
            available.append(pack_masks(owners[by_rank]!=players))
            before = owners.copy()
            self.night(owners)
            if np.array_equal(before,owners):
                break
        return dict(land_initial=self.start, land_home_rank=rank[:,0].copy(),
                    land_counts=counts, land_links=links, land_mines=mine_bits,
                    land_patch=patch, land_offsets=offset, land_daily=np.asarray(daily,np.uint32),
                    land_available=np.asarray(available,np.uint32))


@lru_cache(maxsize=4)
def landscape(size, home, capital, empire, cliffs, cities, mines, water, camps):
    return Landscape(size, home, capital, empire, cliffs, cities, mines, water, camps)


@lru_cache(maxsize=3)
def variants(layouts, schedule=()):
    """Pack every passability variant without changing the owner of existing land.

    A deterministic calendar can stay on the inexpensive precomputed path
    through dated mountain removals. City captures and conditional geography
    instead transfer the episode's actual ownership bits on the device.
    """
    width = max(m.by_rank.shape[1] for m in layouts)
    base = layouts[0]
    out = base.buffers.copy()
    for key in ("land_counts", "land_home_rank", "land_mines"):
        out[key] = np.stack([m.buffers[key] for m in layouts])
    offsets, patches, links, tiles = [], [], [], []
    cursor = 0
    for m in layouts:
        buf = m.buffers
        pad = width - m.by_rank.shape[1]
        links.append(np.pad(buf["land_links"], ((0,0),(0,pad),(0,0))))
        offsets.append(buf["land_offsets"] + cursor)
        patches.append(buf["land_patch"])
        cursor += len(patches[-1])
        ids = np.full(width, len(base.start), np.uint16)
        ids[:len(m.live)] = m.by_rank[0,:len(m.live)]
        tiles.append(ids)
    out.update(land_links=np.concatenate(links), land_offsets=np.stack(offsets),
               land_patch=np.concatenate(patches), land_tiles_by_rank=np.stack(tiles))
    if not schedule:
        words = base.buffers["land_available"]
        out["land_available"] = np.pad(words, ((0,0),(0,0),(0,width//32-words.shape[2])),
                                       constant_values=0xffffffff)
        return out
    owners = base.start.copy()
    players = np.array([[1],[1],[1],[2]])
    daily, available = [], []
    stage = 0
    for night in range(4096):
        for day,bit in schedule:
            if day == night+1:
                stage |= bit
        m = layouts[stage]
        area, foreign, own, other = m.amounts(owners)
        seen = np.zeros(96,bool)
        seen[:len(m.camps)] = owners[m.camps]!=0
        daily.append((area | foreign<<12, own | other<<6, *pack_masks(seen)))
        free = np.ones((4,width), bool)
        free[:,:m.by_rank.shape[1]] = owners[m.by_rank]!=players
        available.append(pack_masks(free))
        before = owners.copy()
        m.night(owners)
        if night+1 >= max(day for day,_ in schedule) and np.array_equal(before,owners):
            break
    out.update(land_daily=np.asarray(daily,np.uint32), land_available=np.asarray(available,np.uint32))
    return out


class Timeline:
    """Reconstruct both colours from captures, upgrades and elapsed nights."""

    def __init__(self, layout):
        self.layout = layout
        self.owners = np.zeros_like(layout.start)
        self.cities = 0
        self.before_change = None

    def change_layout(self, layout):
        # Water cannot retain land, while newly opened ground starts neutral.
        self.before_change = self.owners.copy()
        self.layout = layout
        mask = np.ones(len(self.owners), bool)
        mask[layout.live] = False
        self.owners[mask] = layout.start[mask]

    def frame(self, token, night):
        levels = [(token>>(42+3*i))&7 for i in range(2)]
        cities = (token>>36)&3
        previous = self.before_change if self.before_change is not None else self.owners.copy()
        self.before_change = None
        if not self.owners.any():
            self.owners[:] = self.layout.start
        for i,level in enumerate(levels):
            if (cities & ~self.cities) & (1<<i):
                self.layout.grow(self.owners, i+1, CITY_GROWTH[level]*CITY_CAPTURE_PERCENT//100)
        self.cities = cities
        if night:
            self.layout.night(self.owners,cities,levels)
        area,foreign,own,other = self.layout.amounts(self.owners)
        if (area,foreign,own,other)!=(token&4095,(token>>12)&4095,(token>>24)&63,(token>>30)&63):
            raise ValueError("The recorder and the map disagree on land or mine ownership")
        changed = previous!=self.owners
        return dict(added=np.flatnonzero(changed & (self.owners==1)).tolist(),
                    removed=np.flatnonzero(changed & (previous==1)).tolist(),
                    foreign_added=np.flatnonzero(changed & (self.owners==2)).tolist(),
                    foreign_removed=np.flatnonzero(changed & (previous==2)).tolist(),
                    mines=own, foreign_mines=other, tiles=area, foreign_tiles=foreign,
                    city_levels=levels, cities_owned=cities, temple=bool((token>>48)&1))
