"""Reward preparation for a single guardian using combat roles and actual party state."""
import math

from jax import lax
import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_combat import ARMOR, HP
from stoix.envs.number_grid_items import VALUABLE


# The first field is the existing ordinary promotion cap.
PROGRESS_SIZE = 6
SUPPLIES, QUALIFIED_ENTRY, PROTECTED_ENTRY = 2, 3, 4
PREPARED_FIGHTERS = 2
COLLECTION_CAP = 12
COLLECTION_REWARD = .025


class GuardianPreparation:
    def __init__(self, env, controls, deals_damage, boss_source, buildable, ancestors):
        p = env.progression
        trainable = np.asarray(p.base_levels) >= 2
        nonhero = ~np.asarray(p.heroes)
        support = np.asarray([r['role'] == 'healer' for r in p.rows])
        support |= np.asarray(p.power_factors > 0) | np.asarray(p.alchemists) | np.asarray(p.hermits)
        controls = np.asarray(controls)
        damage = trainable & np.asarray(deals_damage)
        support &= trainable
        options = {'control': controls, 'damage': damage, 'support': support,
                   'mixed': controls | damage | support}
        available_buildings = (np.asarray(p.building_bits) & buildable) != 0
        built_forms = np.asarray(p.targets)[available_buildings]
        recruitable = np.asarray(p.initial_ids[:6])
        if env.recruitment_enabled:
            recruitable = np.concatenate((recruitable, np.asarray(env.recruitment.ids)))
        config = env.map_config
        role = config.get('guardian_preparation_role', 'auto')
        if role == 'auto':
            available = np.concatenate((recruitable, built_forms))
            role = 'control' if np.any((controls & nonhero)[available]) else 'mixed'
        if not isinstance(role, str) or role not in options:
            raise ValueError('guardian_preparation_role must be auto, control, damage, support or mixed')
        self.role = role
        eligible = options[role] & nonhero
        eligible[0] = False
        self.eligible = jnp.asarray(eligible)

        # Reward prerequisites of the first qualifying form in each line. The
        # furthest stage across all paths sets a shared cap for the episode.
        bits = np.asarray(p.building_bits)
        unlocks = {int(bit) for target, bit in zip(built_forms, bits[available_buildings]) if eligible[target]}
        first_unlocks = [bit for bit in sorted(unlocks) if not any(
            other & ancestors[bit.bit_length()-1] for other in unlocks)]
        self.unlocks = jnp.asarray(first_unlocks, jnp.uint32)
        self.prerequisites = jnp.asarray([ancestors[b.bit_length()-1] for b in first_unlocks], jnp.uint32)

        armor = config.get('guardian_preparation_min_armor', 50)
        if type(armor) is not int or not 0 < armor <= 90:
            raise ValueError('guardian_preparation_min_armor must be an integer from 1 to 90')
        self.min_armor = armor
        self.boss_source = boss_source
        potions = self.potions = env.potion_rules
        armor_potion = (potions.stats == ARMOR) & (potions.amounts > 0)
        matching_ward = (potions.wards & boss_source) != 0
        self.protective_stock = (armor_potion & (potions.amounts >= armor)) | matching_ward
        self.pickup_rewards = jnp.where(self.protective_stock, .30, jnp.where(armor_potion, .15, 0.))
        self.application_rewards = self.pickup_rewards[env.capital_training.indices]
        self.reserve_supplies = env.reserve_guardian_supplies
        defense = armor_potion | (potions.wards != 0)
        health = potions.permanent & (potions.stats == HP)
        self.potion_categories = jnp.stack((defense, health, ~(defense | health)))
        self.useful_items = env.item_rules.tables['category'] != VALUABLE if env.items_enabled else None
        penalty = config.get('guardian_preparation_departure_penalty', 0.)
        if type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty < 0:
            raise ValueError('guardian_preparation_departure_penalty must be a finite nonnegative number')
        self.departure_penalty = penalty
        self.dismiss_range = (env.recruitment.dismiss_start, env.recruitment.end) if env.recruitment_enabled else (0, 0)
        self.store_range = (env.garrisons.store_start, env.garrisons.take_start) if env.garrisons.action_count else (0, 0)

    def living(self, state):
        return (self.eligible[state.unit_ids[:6]] & (state.hp[:6] > 0)
                & (state.summon_owner[:6] < 0) & ~state.copied[:6] & ~state.escaped[:6])

    def protected(self, state):
        armor = state.potion_bonus[:6, ARMOR] + state.potion_temporary[:6, ARMOR]
        ward = state.potion_wards[:6] & ~state.wards_used[:6] & self.boss_source
        return (armor >= self.min_armor) | (ward != 0)

    def building_progress(self, buildings):
        if not self.unlocks.size:
            return jnp.int32(0)
        ready = (buildings & self.unlocks) != 0
        prerequisites = jnp.minimum(2, lax.population_count(buildings & self.prerequisites))
        return jnp.max(jnp.where(ready, 3, prerequisites))

    def reset(self, state):
        return state.capital_boss_progress.at[SUPPLIES].set(jnp.minimum(
            PREPARED_FIGHTERS, jnp.sum(state.potions*self.protective_stock)))

    def voluntary_departure(self, before, world, action, valid):
        dismiss = (action >= self.dismiss_range[0]) & (action < self.dismiss_range[1])
        store = (action >= self.store_range[0]) & (action < self.store_range[1])
        return (valid & ~before.in_battle & (dismiss | store)
                & (jnp.sum(self.living(before)) >= PREPARED_FIGHTERS)
                & (jnp.sum(self.living(world)) < PREPARED_FIGHTERS))

    def acquired_doses(self, before, world, after, entered, auto_potions_spent=0):
        # A newly acquired dose can be drunk at the end of the same step.
        gained = after.potions - before.potions + auto_potions_spent
        if self.reserve_supplies:
            gained += jnp.where(entered, world.guardian_entry_spent, 0)
        elif self.potions.guardian_automatic:
            # A dose can be collected and automatically spent on the same decision.
            newly_active = world.potion_active[:6] & ~before.potion_active[:6]
            applied = (self.potions.guardian_armor_bits[:, None] & newly_active) != 0
            spent = jnp.sum(entered & applied, axis=1, dtype=jnp.int32)
            gained = gained.at[self.potions.guardian_armor].add(spent, mode='drop')
        return jnp.maximum(gained, 0)

    def collected_potions(self, before, world, after, entered, auto_potions_spent=0):
        acquired = self.acquired_doses(before, world, after, entered, auto_potions_spent)
        return jnp.sum(self.potion_categories * acquired, axis=1) * (
            (before.capital_entry_strength < 0) & ~before.done)

    def collection_credits(self, before, after, acquired):
        items = jnp.int32(0)
        if self.useful_items is not None:
            def useful(state):
                ids = state.item_inventory
                return jnp.sum((ids >= 0) & self.useful_items[ids + 1])

            items = jnp.maximum(useful(after) - useful(before), 0)
        return (jnp.sum(acquired) + 2*items) * ((before.capital_entry_strength < 0) & ~before.done)

    def entry_milestones(self, before, world, acquired, entered):
        supplies = before.capital_boss_progress[SUPPLIES]
        next_supplies = jnp.minimum(PREPARED_FIGHTERS, supplies + jnp.sum(acquired*self.protective_stock))
        entering_party = self.living(world)
        prepared = entered & (jnp.sum(entering_party) >= PREPARED_FIGHTERS)
        armored = entered & (jnp.sum(entering_party & self.protected(world)) >= PREPARED_FIGHTERS)
        return next_supplies, prepared, armored

    def rewards(self, before, world, after, upgrades, entered, action, valid, auto_potions_spent=0):
        promotions, evolved, supplies, joined, protected, collection = before.capital_boss_progress
        living = self.living(after)
        promoted = ((after.last_promoted >> jnp.arange(6, dtype=jnp.uint32)) & 1) != 0
        new_specialist = jnp.any(promoted & living & ~world.unit_type_locked[:6]
                                 & ~self.eligible[world.unit_ids[:6]])
        eligible_promotion = ((upgrades > 0) & new_specialist & world.in_battle
                              & ~world.summon_battle & ~world.garrison_battle & ~world.bot_autobattle)
        reached = jnp.where(eligible_promotion, jnp.minimum(PREPARED_FIGHTERS, jnp.sum(living)), 0)
        next_evolved = jnp.maximum(evolved, reached)
        evolution = 1.25*((evolved < 1) & (next_evolved >= 1)) + .15*((evolved < 2) & (next_evolved >= 2))

        acquired = self.acquired_doses(before, world, after, entered, auto_potions_spent)
        next_supplies, prepared, armored = self.entry_milestones(before, world, acquired, entered)
        second_supply = (supplies < PREPARED_FIGHTERS) & (next_supplies >= PREPARED_FIGHTERS)
        materials = jnp.array([0., .20, .55, 1.25], jnp.float32)
        construction = materials[self.building_progress(after.buildings)] - materials[self.building_progress(before.buildings)]
        # The guardian tracks the highest simultaneous count of living recipients per potion type.
        applied = after.capital_defense_peak - before.capital_defense_peak
        potion_reward = jnp.dot(acquired, self.pickup_rewards) + jnp.dot(applied, self.application_rewards)
        reward = (construction + evolution + potion_reward + .20*second_supply
                  + .30*(prepared & (joined == 0)) + .20*(armored & (protected == 0)))
        if self.reserve_supplies:
            next_collection = jnp.minimum(COLLECTION_CAP, collection + self.collection_credits(before, after, acquired))
            reward += COLLECTION_REWARD * (next_collection - collection)
            collection = next_collection
        if self.departure_penalty:
            reward -= self.departure_penalty*self.voluntary_departure(before, world, action, valid)
        following = jnp.array([promotions, next_evolved, next_supplies,
                               joined | prepared, protected | armored, collection], jnp.int32)
        return following, reward
