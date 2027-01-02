"""Strategic terrain costs; Python reference campaign_env_map.py:134-200.

Road/plain/forest/water: 1/2/4/6. Living flying leader: always 2.
Forest Lord and Ranger Elf have L_PLAIN and L_FOREST but no L_WATER.
A dead leader pays 4/4/8/12: it gets no road discount (Discipl2.exe 0x603337)
and no flight or terrain boots.
"""
from stoix.envs.number_grid_terrain_data import (
    PLAIN, ROAD, FOREST, WATER, KINDS, COSTS, FLYING_HERO_IDS,
)
import jax.numpy as jnp

from stoix.envs.number_grid_fog import revealed_at
from stoix.envs.number_grid_sites import site_entries

FOREST_HERO_IDS = frozenset(('g000uu8009', 'g000uu8011'))


class TerrainRules:
    observation_size = 35  # Local 5x5 types, eight nominal entry costs, flight/death.

    def __init__(self, game_map, progression=None):
        self.size = int(game_map['size'])
        terrain = game_map.get('terrain', {})
        if not isinstance(terrain, dict) or set(terrain)-set(KINDS[1:]):
            raise ValueError('Terrain must map road, forest and water to cell lists')
        occupied = set()
        grid = [PLAIN]*(self.size*self.size)
        obstacles = {tuple(p) for p in game_map.get('obstacles', [])}
        for _, site in site_entries(game_map):
            r,c = site['position']
            obstacles.update((r+dr,c+dc) for dr in range(3) for dc in range(3))
        for ruin in game_map.get('ruins', []):
            r,c = ruin['position']
            obstacles.update((r+dr,c+dc) for dr in range(3) for dc in range(3))
        objects = {tuple(game_map['agent_position']), *map(tuple, game_map['opponent_positions'])}
        objects.add(tuple(game_map.get('capital_position', game_map['agent_position'])))
        objects.update(tuple(o['position']) for key in ('chests','cities','mines') for o in game_map.get(key, []))
        for kind, points in terrain.items():
            for point in points:
                if (not isinstance(point, (list, tuple)) or len(point)!=2
                        or any(type(v) is not int or not 0<v<self.size-1 for v in point)):
                    raise ValueError('Terrain cells must be interior integer coordinates')
                cell = tuple(point)
                if cell in occupied or cell in obstacles:
                    raise ValueError('Terrain cells overlap terrain or an obstacle')
                if kind == 'water' and cell in objects and not game_map.get('allow_water_objects', False):
                    raise ValueError('Water overlaps a map object or army')
                occupied.add(cell)
                grid[cell[0]*self.size+cell[1]] = KINDS.index(kind)
        self.grid = jnp.array(grid, jnp.int32)
        self.base_costs = jnp.array(COSTS, jnp.int32)
        self.local_offsets = jnp.array([(r,c) for r in range(-2,3) for c in range(-2,3)], jnp.int32)
        self.named = progression is not None
        if self.named:
            self.heroes = jnp.array([bool(r.get('hero')) for r in progression.rows])
            # L_PLAIN also removes the road discount (Discipl2.exe 0x603337).
            # Row zero supplies ordinary walking prices for a missing/dead hero.
            ids = [r.get('game_id') if r.get('hero') else None for r in progression.rows]
            self.flying = jnp.array([gid in FLYING_HERO_IDS for gid in ids])
            self.leader_costs = jnp.array([
                (2, 2, 2, 2) if gid in FLYING_HERO_IDS else (2, 2, 2, 6) if gid in FOREST_HERO_IDS else COSTS
                for gid in ids], jnp.int32)

    def kinds(self, positions):
        positions = jnp.clip(positions, 0, self.size-1)
        return self.grid[positions[...,0]*self.size+positions[...,1]]

    def _leader(self, state):
        if not self.named:
            return jnp.int32(0), jnp.bool_(False)
        # Native identity survives temporary combat forms. Summoned/copied heroes
        # cannot supply a travel ability or suppress the dead-leader penalty.
        ids = jnp.where(state.in_battle, state.native_ids, state.unit_ids)[:6]
        genuine = (state.summon_owner[:6]<0) & ~state.copied[:6]
        heroes = self.heroes[ids] & genuine
        hero = jnp.argmax(heroes)
        present = jnp.any(heroes)
        dead = present & (state.hp[hero]<=0)
        return jnp.where(present & ~dead, ids[hero], 0), dead

    def travel_flags(self, state):
        leader, dead = self._leader(state)
        return (self.flying[leader] if self.named else jnp.bool_(False)), dead

    def costs(self, state, item_rules=None, spells=None):
        leader, dead = self._leader(state)
        costs = self.leader_costs[leader] if self.named else self.base_costs
        if item_rules is not None:
            costs = costs.at[FOREST].set(jnp.where(~dead & item_rules.value(state,'forest',4),2,costs[FOREST]))
            costs = costs.at[WATER].set(jnp.where(~dead & item_rules.value(state,'water',4),2,costs[WATER]))
        if spells is not None:
            # Reference _campaign_tile_move_cost: a terrain spell caps the tile at
            # the plain cost before the dead-leader doubling, unlike boots.
            forest, water = spells
            costs = costs.at[FOREST].set(jnp.where(forest, jnp.minimum(costs[FOREST], 2), costs[FOREST]))
            costs = costs.at[WATER].set(jnp.where(water, jnp.minimum(costs[WATER], 2), costs[WATER]))
        return jnp.where(dead, costs.at[ROAD].set(costs[PLAIN])*2, costs)

    def move_cost(self, state, positions, item_rules=None, spells=None):
        return self.costs(state, item_rules, spells)[self.kinds(positions)]

    def observation(self, state, directions, item_rules=None, spells=None):
        flying, dead = self.travel_flags(state)
        local = state.position + self.local_offsets
        adjacent = state.position + directions
        return jnp.concatenate((jnp.where(revealed_at(state, local), self.kinds(local)/3., 0.),
            jnp.where(revealed_at(state, adjacent), self.move_cost(state,adjacent,item_rules,spells)/12., 0.),
            jnp.array([flying,dead], jnp.float32)))
