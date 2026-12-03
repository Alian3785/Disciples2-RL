"""Natively allocate the reserved supplies on a Default Capital 2 guardian entry."""
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_combat import ACCURACY, ARMOR, DAMAGE, HEALER, HP, INITIATIVE
from stoix.envs.number_grid_items import ARTIFACT
from stoix.envs.number_grid_limits import MAX_ARMOR, cap_stats
from stoix.envs.number_grid_potions import POTION_TARGETS, scenario_potion_totals


DAMAGE_POTION_CAP = 300.

# Damage, accuracy, initiative priorities for the unit lines in the guardian lab.
# Use game IDs so that the ordinary form and scenario aliases use the same weights.
PRIORITIES = {
    # Empire
    'g000uu0150': (0, 0, 2), 'g000uu0151': (0, 0, 3), 'g000uu0154': (3, 4, 3),
    'g000uu0152': (4, 3, 4), 'g000uu0153': (0, 0, 4), 'g000uu0155': (5, 4, 3),
    'g000uu0156': (4, 3, 1), 'g000uu0014': (4, 3, 3), 'g000uu0157': (3, 3, 2),
    'g000uu0018': (3, 2, 2),
    # Mountain Clans
    'g000uu0160': (0, 0, 2), 'g000uu0161': (0, 0, 2), 'g000uu0163': (4, 4, 5),
    'g000uu0159': (5, 5, 3), 'g000uu0158': (5, 3, 5), 'g000uu0165': (5, 3, 3),
    'g000uu0039': (4, 3, 4), 'g000uu0164': (3, 3, 3), 'g000uu0162': (3, 3, 3),
    'g000uu0028': (3, 3, 3), 'g000uu0043': (2, 2, 2),
    # Elven Alliance
    'g000uu8035': (0, 0, 3), 'g000uu8034': (0, 0, 3), 'g000uu8052': (5, 4, 3),
    'g000uu8023': (4, 4, 1), 'g000uu8024': (4, 4, 1), 'g000uu8020': (4, 3, 2),
    'g000uu8028': (3, 4, 5), 'g000uu8027': (4, 3, 4), 'g000uu8017': (5, 3, 4),
    'g000uu8015': (3, 2, 2), 'g000uu8030': (3, 3, 2),
    # Undead Hordes and Legions of the Damned
    'g000uu0174': (0, 6, 5), 'g000uu0079': (0, 6, 5), 'g000uu0179': (5, 5, 4),
    'g000uu0177': (4, 5, 3), 'g000uu0180': (4, 5, 4), 'g000uu0176': (5, 3, 4),
    'g000uu0181': (5, 3, 4), 'g000uu0175': (4, 3, 4), 'g000uu0178': (3, 3, 3),
    'g000uu0091': (3, 3, 2), 'g000uu0092': (2, 2, 2),
    'g000uu0070': (4, 0, 0), 'g000uu0166': (3, 2, 2), 'g000uu0065': (0, 6, 5),
}


def armor_plans(totals):
    """All legal distributions of the armor tiers stocked on this map."""
    masks = tuple(tuple(bool(bits & (1 << slot)) for slot in range(POTION_TARGETS))
                  for bits in range(1 << POTION_TARGETS))
    available = ([mask for mask in masks if sum(mask) <= totals.get(key, 0)]
                 for key in ('invulnerability', 'bark'))
    return jnp.asarray(list(product(*available)))


class GuardianPotions:
    def __init__(self, reward):
        self.reward = reward
        self.env = env = reward.env
        self.potions = potions = env.potion_rules
        totals = scenario_potion_totals(env.map_config)
        self.plans = armor_plans(totals)
        # A speed dose may let a fragile attacker act before the opening strike.
        order = (ARMOR, INITIATIVE, DAMAGE, ACCURACY)
        rows = [(i, p) for i, p in enumerate(potions.items)
                if p['duration'] == 'temporary' and p['stat'] in order
                and p['key'] not in ('invulnerability', 'bark')]
        rows.sort(key=lambda ip: (order.index(ip[1]['stat']), -ip[1]['amount']))
        self.temporary = jnp.asarray([i for i, p in rows
            for _ in range(min(POTION_TARGETS, totals[p['key']]))], jnp.int32)
        priorities = [PRIORITIES.get(row.get('game_id'), (0, 0, 0) if row.get('hero') else (1, 1, 1))
                      for row in env.progression.rows]
        self.priorities = jnp.zeros((len(priorities), 5)).at[:, jnp.array([DAMAGE, ACCURACY, INITIATIVE])].set(
            jnp.asarray(priorities))

    def stats(self, state, intrinsic, hero):
        if self.env.items_enabled:
            bonus = self.env.item_rules.numeric_bonus(state, intrinsic, hero)
            state = state.replace(equipment_bonus=bonus)
        return cap_stats(self.env._potion_stats(state, intrinsic[:, :5]))[:POTION_TARGETS]

    def defense_artifact(self, state):
        """One armor alternative to the second automatically equipped artifact."""
        items = self.env.item_rules
        owned = state.item_inventory
        armor = items.tables['armor'][owned + 1]
        category = items.tables['category'][owned + 1]
        first = state.equipped[0]
        copies = jnp.sum(owned == first)
        value = items.value(state, 'armor', 1)
        valid = (owned >= 0) & (category == ARTIFACT) & ((owned != first) | (copies > 1))
        improved = valid & (armor > value) & (state.equipped[1] >= 0)
        best = owned[jnp.argmax(jnp.where(improved, armor, -1.))]
        return state.equipped.at[1].set(jnp.where(jnp.any(improved), best, state.equipped[1]))

    @staticmethod
    def incoming(boss, armor):
        raw = boss.damage + 5.
        return raw - jnp.floor(raw * jnp.clip(armor, 0., MAX_ARMOR) / 100.)

    def score_armor(self, boss, stats, health, defenses, damage, healing, mass, heroes, control, support):
        hit = self.incoming(boss, stats[:, ARMOR] + defenses)
        turns = jnp.floor(jnp.maximum(health - 1., 0.) / jnp.maximum(hit, 1.))
        value = 5. + damage + 12.*heroes + 12.*support + 22.*control
        score = jnp.sum(jnp.minimum(turns, 24.)*value, axis=-1)
        score += 650.*jnp.max((turns > 0)*control, axis=-1)

        # A mass healer mends both units per round. A single-target healer must
        # keep both alive for two hits and heal them in alternation.
        cadence = jnp.where(mass, 1., 2.)
        pair_hit = hit[:, None, :] * cadence[None, :, None]
        rounds = jnp.minimum(self.env.max_rounds, jnp.ceil(boss.health/jnp.maximum(damage, 1.)) + 3.)
        depletion = jnp.maximum(pair_hit-healing[None, :, None], 0.)
        needed = pair_hit + depletion*(rounds[None, None, :]/cadence[None, :, None])
        heal_hit = hit[:, :, None]*cadence[None, :, None]
        heal_needed = heal_hit + jnp.maximum(heal_hit-healing[None, :, None], 0.)*(
            rounds[None, None, :]/cadence[None, :, None])
        pair = ((health[None, None, :] > needed) & (health[None, :, None] > heal_needed)
                & (healing[None, :, None] > 0)
                & (damage[None, None, :] > 0))
        pair_value = jnp.max(jnp.where(pair, 10000. + 200.*heroes + damage, 0.), axis=(1, 2))
        return score + pair_value

    def equip(self, state):
        env, potions, reward = self.env, self.potions, self.reward
        p = env.progression
        ids = state.unit_ids[:POTION_TARGETS]
        heroes = p.heroes[ids]
        hero = jnp.argmax(heroes)
        intrinsic = env._potion_intrinsic(state.unit_ids, state.unit_levels)
        boss = reward.boss(state)
        original_mods = state.spell_mods
        health = state.hp[:POTION_TARGETS].astype(jnp.float32)
        if env.spell_casting_enabled:
            state, spell_hp = env.casting.begin_battle(state, state.hp)
            health = spell_hp[:POTION_TARGETS].astype(jnp.float32)
        living = (health > 0) & (ids != 0)
        healer = p.traits[ids, 0] == HEALER
        healing = jnp.where(healer & living, intrinsic[:POTION_TARGETS, DAMAGE], 0.)
        support = (healing > 0) | p.alchemists[ids] | (p.power_factors[ids] > 0.)
        control = reward.control_against_guard[ids]
        direct = reward.direct_against_guard[ids] & ~healer
        dot = reward.dot_against_guard[ids] * intrinsic[:POTION_TARGETS, 5]
        if env.items_enabled and env.item_rules.capacity:
            equipment = jnp.stack((state.equipped, self.defense_artifact(state)))
        else:
            equipment = state.equipped[None, :]

        stock = jnp.pad(state.potions, (0, 1))[potions.guardian_armor]
        unused = (state.potion_active[:POTION_TARGETS] & potions.guardian_armor_bits[:, None]) == 0
        legal = (jnp.all(jnp.sum(self.plans, axis=2) <= stock, axis=1)
                 & ~jnp.any(self.plans & ~(unused & living), axis=(1, 2)))
        defenses = self.plans.astype(jnp.float32).swapaxes(1, 2) @ potions.guardian_armor_amounts.astype(jnp.float32)
        dose_cost = .01*jnp.sum(defenses, axis=1)

        def score(equipped):
            current = self.stats(state.replace(equipped=equipped), intrinsic, hero)
            damage = jnp.where(direct, current[:, DAMAGE]*(1. + p.double_strike[ids])*boss.armor_factor + dot, 0.)
            return self.score_armor(boss, current, health, defenses, damage, healing, p.mass_healers[ids],
                                    heroes, control, support) - dose_cost

        scores = jax.vmap(score)(equipment)
        chosen = jnp.argmax(jnp.where(legal, scores, -jnp.inf))
        gear, allocation = chosen // len(self.plans), chosen % len(self.plans)
        state = potions.apply_guardian_armor(state.replace(equipped=equipment[gear]), self.plans[allocation])
        if self.temporary.size:
            priority = self.priorities[ids]

            def apply(i, party):
                bottle = self.temporary[i]
                stat = potions.stats[bottle]
                current = self.stats(party, intrinsic, hero)
                active = party.potion_active | potions.bits[bottle]
                temporary = potions.temporary_bonus(intrinsic + party.potion_bonus, active)
                following = self.stats(party.replace(potion_temporary=temporary), intrinsic, hero)
                limit = p.stat_caps[ids, DAMAGE]
                old_damage = jnp.minimum(current[:, DAMAGE], limit)
                new_damage = jnp.minimum(following[:, DAMAGE], limit)
                gain = jnp.where(stat == DAMAGE, new_damage-old_damage, following[:, stat]-current[:, stat])
                eligible = living & (gain > 0) & (party.potions[bottle] > 0)
                eligible &= (party.potion_active[:POTION_TARGETS] & potions.bits[bottle]) == 0
                eligible &= (stat != DAMAGE) | (direct & (new_damage <= DAMAGE_POTION_CAP))
                eligible &= (stat != ACCURACY) | ((direct | control) & (current[:, ACCURACY] < 95.))
                eligible &= (stat != INITIATIVE) | direct | control | support | (priority[:, INITIATIVE] > 0)
                rank = priority[:, stat] + jnp.where((stat == ACCURACY) & control, 1., 0.)
                can_act = ((health > self.incoming(boss, following[:, ARMOR]))
                           | (following[:, INITIATIVE] + 9. >= boss.initiative))
                eligible &= (stat == ARMOR) | can_act
                tie = jnp.where(stat == DAMAGE, current[:, DAMAGE]+health*.00001,
                    jnp.where(stat == ACCURACY, current[:, ACCURACY] - 100.*(party.potion_temporary[:POTION_TARGETS, ARMOR] > 0),
                    jnp.where(stat == INITIATIVE, -current[:, INITIATIVE], gain + 30.*support)))
                score = 10000.*can_act + 1000.*rank + tie
                slot = jnp.argmax(jnp.where(eligible, score, -jnp.inf))
                return potions._consume(party, bottle, slot, eligible[slot],
                                        intrinsic[slot, HP].astype(party.hp.dtype), intrinsic[slot])

            state = jax.lax.fori_loop(0, self.temporary.size, apply, state)
        if env.items_enabled:
            state = state.replace(equipment_bonus=env.item_rules.numeric_bonus(state, intrinsic, hero))
        return state.replace(spell_mods=original_mods)
