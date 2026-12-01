"""Automatic route and temporary action lock for Default Capital 2."""
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_legacy import DIRECTIONS


class CapitalMarch:
    def __init__(self, env):
        self.delay = env.map_config['solo_capital_march_after']
        self.army_victories_only = env.map_config.get('army_victories_only', False)
        if type(self.delay) is not int or self.delay <= 0:
            raise ValueError('solo_capital_march_after must be a positive number of decisions')
        self.target = env.objective_enemy
        self.size = size = env.size
        target = tuple(env.map_config['opponent_positions'][self.target])
        cities = [tuple(p['position']) for p in env.territory.cities]
        blocked = set(env.territory.impassable_cells)
        if target in blocked:
            raise ValueError('Mizrael must be on an attackable entrance tile')
        self.unreachable = size*size+1
        distances = []
        # A dead leader may be refused entry into hostile cities. Their handful
        # of entrance tiles is the only changing passability on this map.
        for bits in range(1 << len(cities)):
            excluded = blocked | {p for i, p in enumerate(cities) if bits & (1 << i)}
            distance = np.full((size, size), self.unreachable, np.int32)
            distance[target] = 0
            queue = deque([target])
            while queue:
                row, col = queue.popleft()
                for dr, dc in DIRECTIONS:
                    tile = row+dr, col+dc
                    if (0 < tile[0] < size-1 and 0 < tile[1] < size-1 and tile not in excluded
                            and distance[tile] == self.unreachable):
                        distance[tile] = distance[row, col]+1
                        queue.append(tile)
            distances.append(distance)
        if distances[0][tuple(env.map_config['agent_position'])] == self.unreachable:
            raise ValueError('No route from the starting party to Mizrael')
        self.distances = jnp.asarray(np.stack(distances))
        self.city_bits = jnp.left_shift(jnp.int32(1), jnp.arange(len(cities), dtype=jnp.int32))

    def active(self, state):
        return (state.capital_march[0] >= self.delay) & ~state.done & ~self.at_guard(state)

    def at_guard(self, state):
        return (state.in_battle & (state.enemy == self.target) & ~state.summon_battle
                & ~state.garrison_battle & ~state.bot_autobattle)

    def advance(self, before, world, after, decision):
        cleared = jnp.any(before.alive & ~after.alive)
        if self.army_victories_only:
            cleared = (jnp.any(world.alive & ~after.alive) & world.in_battle & ~world.summon_battle
                       & ~world.garrison_battle & ~world.bot_autobattle)
        count = jnp.minimum(self.delay, before.capital_march[0] + decision.astype(jnp.int32))
        count = jnp.where(cleared & ~self.active(before), 0, count)
        guard = self.at_guard(before) | self.at_guard(world) | self.at_guard(after)
        return after.replace(capital_march=after.capital_march.at[0].set(jnp.where(guard | after.done, 0, count)))

    def _world_command(self, env, state, legal, rest):
        denied = ~state.city_owned & (env.territory.remaining_defenders(state) > 0)
        blocked = jnp.sum(jnp.where(denied & ~env.territory.leader_alive(state), self.city_bits, 0))
        cells = jnp.clip(state.position + env.directions, 0, self.size-1)
        distance = self.distances[blocked, cells[:, 0], cells[:, 1]]
        # Among equally short routes, prefer a free cell to an occupied one.
        enemy = env.territory.enemy_at(state, cells)
        extra = (enemy >= 0) & (enemy != self.target)
        moves = legal[:8] & (distance < self.unreachable)
        direction = jnp.argmin(jnp.where(moves, 2*distance + extra, 2*self.unreachable)).astype(jnp.int32)
        fallback = jnp.where(legal[rest], rest, jnp.argmax(legal)).astype(jnp.int32)
        return jnp.where(jnp.any(moves), direction, fallback)

    @staticmethod
    def _battle_command(env, state, legal, shoot, defend, wait, copy):
        # Reuse the exact target mask (including melee lines, abilities, skipped
        # turns and the mandatory retreat). Both players' original rules still apply.
        targets = legal[shoot:defend]
        support = env._actor_is_healer(state) | (state.post_victory > 0) | env._actor_is_patriarch(state)
        hp = jnp.where(support, state.hp[:6], state.hp[6:])
        traits = env._combat_traits(state)
        source = jnp.left_shift(jnp.uint32(1), jnp.maximum(traits[state.actor, 1], 1)-1)
        immune = ~support & ((traits[6:, 2] & source) != 0)
        score = jnp.where(targets, hp + 10000*immune, jnp.iinfo(jnp.int32).max)
        attack = shoot + jnp.argmin(score).astype(jnp.int32)
        copies = legal[copy:copy+6]
        fallback = jnp.where(legal[defend], defend, jnp.argmax(legal)).astype(jnp.int32)
        fallback = jnp.where((state.post_victory > 0) & legal[wait], wait, fallback)
        fallback = jnp.where(jnp.any(copies), copy+jnp.argmax(copies), fallback).astype(jnp.int32)
        return jnp.where(jnp.any(targets), attack, fallback)

    def mask(self, env, state, legal, rest, shoot, defend, wait, copy):
        def choose(_):
            action = jax.lax.cond(
                state.in_battle,
                lambda: self._battle_command(env, state, legal, shoot, defend, wait, copy),
                lambda: self._world_command(env, state, legal, rest))
            return jnp.bool_(False), action

        # A batched cond would execute the route and battle chooser even with
        # no march in the whole parallel rollout.
        locked = self.active(state)
        _, action = jax.lax.while_loop(lambda c: c[0], choose, (locked, jnp.int32(0)))
        return jnp.where(locked, jnp.arange(env.num_actions) == action, legal)
