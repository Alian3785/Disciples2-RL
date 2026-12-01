"""Small, reproducible forecasts of damage, survival and victory against the guardian."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_combat import ARMOR, INITIATIVE

ROUNDS = 32
SAMPLES = 16
FORECAST_ROLLS = np.random.default_rng(2911).random((ROUNDS, SAMPLES, 14), dtype=np.float32)


class Boss(NamedTuple):
    maximum: jax.Array
    health: jax.Array
    armor_factor: jax.Array
    damage: jax.Array
    accuracy: jax.Array
    initiative: jax.Array
    source: jax.Array
    immunity: jax.Array


class Forecast(NamedTuple):
    damage_fraction: jax.Array
    rounds: jax.Array
    win_rate: jax.Array

    def score(self):
        return .65*self.damage_fraction + .35*jnp.minimum(self.rounds/12., 1.) + .4*self.win_rate


def hit_probability(accuracy):
    """Probability of floor((first_d100 + second_d100)/2) <= accuracy."""
    limit = 2*jnp.floor(jnp.clip(accuracy, 0, 100))+2
    lower = limit*(limit+1)/2
    upper = 10000-(199-limit)*(200-limit)/2
    return jnp.clip(jnp.where(limit <= 100, lower, upper)/10000, 0., 1.)


def boss_forecast(boss, stats, health, damage, short, long, immunity, wards,
                  heroes, item_control, item_damage):
    """Simulate guardian activations and expiring control using shared random rolls."""
    fast = stats[:, INITIATIVE] > boss.initiative
    vulnerable = (immunity & boss.source) == 0
    warded = (wards & boss.source) != 0
    armor = jnp.clip(stats[:, ARMOR], 0., 90.)
    incoming = jnp.where(vulnerable, jnp.maximum(1., boss.damage * (1. - armor/100.)), 0.)
    rolls = jnp.asarray(FORECAST_ROLLS)

    def advance(i, carry):
        ours, theirs, shields, age, short_next, survived = carry
        roll = rolls[i]
        active = (theirs > 0) & jnp.any(ours > 0, axis=1)
        ready = active[:, None] & (ours > 0)
        can_control = i < 40
        long_hit = (roll[:, 6:12] < long) & can_control
        short_hit = (roll[:, 6:12] >= long) & (roll[:, 6:12] < long+short) & can_control
        early = ready & fast
        theirs = jnp.maximum(0., theirs-jnp.sum(early*damage, axis=1))
        age = jnp.where((age < 0) & jnp.any(early & long_hit, axis=1), 0, age)
        age = jnp.where(roll[:, 12] < .11+.1*age, -1, age)
        blocked = short_next | (age >= 0) | jnp.any(early & short_hit, axis=1)
        attacks = active & (theirs > 0) & ~blocked
        hits = attacks[:, None] & (roll[:, :6] < boss.accuracy)
        ours = jnp.maximum(0., ours-jnp.where(hits & ~shields, incoming, 0.))
        shields &= ~hits
        late = active[:, None] & (theirs[:, None] > 0) & (ours > 0) & ~fast
        theirs = jnp.maximum(0., theirs-jnp.sum(late*damage, axis=1))
        item = (i == 0) & active & (theirs > 0) & jnp.any((ours > 0) & heroes, axis=1)
        theirs = jnp.maximum(0., theirs-item*item_damage)
        late_long = jnp.any(late & long_hit, axis=1) | (item & (roll[:, 13] < item_control))
        age = jnp.where(age >= 0, age+1, jnp.where(late_long, 1, -1))
        survived += active & (theirs > 0) & jnp.any(ours > 0, axis=1)
        return ours, theirs, shields, age, jnp.any(late & short_hit, axis=1), survived

    _, remaining, _, _, _, rounds = jax.lax.fori_loop(0, ROUNDS, advance, (
        jnp.broadcast_to(health, (SAMPLES, health.size)), jnp.full(SAMPLES, boss.health),
        jnp.broadcast_to(warded, (SAMPLES, health.size)), jnp.full(SAMPLES, -1, jnp.int32),
        jnp.zeros(SAMPLES, bool), jnp.zeros(SAMPLES, jnp.float32)))
    fraction = (boss.health-jnp.mean(remaining))/jnp.maximum(1., boss.health)
    return Forecast(jnp.where(boss.health > 0, fraction, 1.), rounds.mean(), (remaining <= 0).mean())
