"""Shortest distances and routes to a capital guard."""
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_legacy import DIRECTIONS

UNREACHABLE = 65535


def guardian_terrain_distances(size, target, blocked):
    """Count legal terrain steps to a fixed guard tile, ignoring army occupancy."""
    if target in blocked:
        raise ValueError('Mizrael must be on an attackable entrance tile')
    unreachable = size * size + 1
    distances = np.full((size, size), unreachable, np.int32)
    distances[target] = 0
    queue = deque([target])
    while queue:
        row, column = queue.popleft()
        for dr, dc in DIRECTIONS:
            tile = row + dr, column + dc
            if (0 < tile[0] < size-1 and 0 < tile[1] < size-1 and tile not in blocked
                    and distances[tile] == unreachable):
                distances[tile] = distances[row, column] + 1
                queue.append(tile)
    return distances


def _adjacent(tiles):
    """Tiles beside any marked tile, using the same eight directions as movement."""
    size = tiles.shape[0]
    padded = jnp.pad(tiles, 1)
    return (padded[:size, :size] | padded[:size, 1:size+1] | padded[:size, 2:]
            | padded[1:size+1, :size] | padded[1:size+1, 2:]
            | padded[2:, :size] | padded[2:, 1:size+1] | padded[2:, 2:])


class GuardianRoute:
    def __init__(self, territory, forts, guard):
        self.territory = territory
        self.guard = guard
        size = territory.size
        self.walkable = (~territory.blocked_grid.reshape(size, size)
                         & jnp.pad(jnp.ones((size-2, size-2), bool), 1))
        self.forts = jnp.zeros_like(self.walkable).at[forts[:, 0], forts[:, 1]].set(True)

    def empty(self):
        return jnp.full(self.walkable.shape, UNREACHABLE, jnp.uint16)

    def _distances(self, walkable, origin, target, requested):
        """Breadth-first search from the guard, stopping when the party is reached."""
        frontier = jnp.zeros_like(walkable).at[target[0], target[1]].set(requested)
        distances = jnp.where(frontier, jnp.uint16(0), self.empty())

        def pending(carry):
            edge, distance, _ = carry
            return (distance[origin[0], origin[1]] == UNREACHABLE) & jnp.any(edge)

        def advance(carry):
            edge, distance, depth = carry
            edge = _adjacent(edge) & walkable & (distance == UNREACHABLE)
            depth += jnp.uint16(1)
            return edge, jnp.where(edge, depth, distance), depth

        return jax.lax.while_loop(pending, advance, (frontier, distances, jnp.uint16(0)))[1]

    def plan(self, state, holders, requested):
        """Avoid other battles if possible, otherwise route through reachable foes."""
        rows, columns = state.enemy_positions.T
        occupied = jnp.zeros_like(self.walkable).at[rows, columns].max(state.alive)
        zones = jnp.zeros_like(self.walkable).at[rows, columns].max(holders)
        cities = self.territory.positions
        refused = self.territory.city_attack_refused(state, cities)
        walkable = self.walkable.at[cities[:, 0], cities[:, 1]].min(~refused)
        row, column = state.position
        target = state.enemy_positions[self.guard]
        safe = walkable & ~occupied & (~_adjacent(zones) | self.forts)
        # The party may start in a zone after retreating. It can step out of it.
        safe = safe.at[row, column].set(walkable[row, column])
        distances = self._distances(safe, state.position, target, requested)
        fallback = requested & (distances[row, column] == UNREACHABLE)
        return jax.lax.cond(fallback, lambda: self._distances(walkable, state.position, target, fallback),
                            lambda: distances)

    def direction(self, state, destinations):
        row, column = state.position
        cells = jnp.clip(destinations, 0, self.territory.size-1)
        distance = state.guardian_distances[cells[:, 0], cells[:, 1]]
        closer = (distance < state.guardian_distances[row, column]) & self.territory.movement_mask(state)
        closer &= ~self.territory.city_attack_refused(state, destinations)
        return jnp.where(jnp.any(closer), jnp.argmax(closer), -1).astype(jnp.int32)
