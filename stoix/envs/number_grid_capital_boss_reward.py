"""Cached, inexpensive guardian shaping for Default Capital 2."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from stoix.envs import number_grid_battle_items as battle_items
from stoix.envs.number_grid_boss_rollout import Boss, boss_forecast, hit_probability
from stoix.envs.number_grid_casting import DAMAGE as CAST_DAMAGE, SUMMON as CAST_SUMMON
from stoix.envs.number_grid_combat import ACCURACY, ARMOR, DAMAGE, HP, INITIATIVE
from stoix.envs.number_grid_effects import LONG, SHORT, attack_class, disable_mode
from stoix.envs.number_grid_guardian_preparation import GuardianPreparation
from stoix.envs.number_grid_items import BANNER
from stoix.envs.number_grid_limits import MAX_HP, MAX_LEVEL
from stoix.envs.number_grid_territory import CAPITAL_ARMOR

GAMMA, STEP_COST = .995, .01
FAILURE_COST = STEP_COST / (1. - GAMMA)
ARMY_CLEAR_REWARD, UPGRADE_REWARD, SPELL_COST = .10, .25, .04
UPGRADE_REWARD_LIMIT = 12
NOW_REFRESH, CEILING_REFRESH = 32, 256
HERO_PROJECTION_CAP = 5
GUARDIAN_ROUND_LIMIT = 12


def source_bit(source):
    source = jnp.asarray(source, jnp.uint32)
    return jnp.where(source > 0, jnp.uint32(1) << (jnp.maximum(source, 1) - 1), jnp.uint32(0))


def scheduled_estimate(due, previous, estimate):
    """A batched cond would run the estimator even when every lane is idle."""
    _, value = jax.lax.while_loop(lambda c: c[0], lambda _: (jnp.bool_(False), estimate()),
                                 (due, previous))
    return value


def construction_plans(construction):
    """Find maximal compatible building sets once from the faction's catalogue."""
    count = len(construction.rows)
    bits = [1 << i for i in range(count)]
    requires = [int(mask) for mask in np.asarray(construction.requires)[:count]]
    excludes = [int(mask) for mask in np.asarray(construction.blocks)[:count]]
    buildable = ((1 << count)-1) & ~int(construction.initial_blocked)
    ancestors = requires.copy()
    for index in range(count):
        pending = ancestors[index]
        while pending:
            bit = pending & -pending
            extra = requires[bit.bit_length()-1] & ~ancestors[index]
            ancestors[index] |= extra
            pending = (pending ^ bit) | extra
    descendants = [bit | sum(other for other, parents in zip(bits, ancestors) if bit & parents)
                   for bit in bits]

    @lru_cache(maxsize=None)
    def compatible(allowed):
        for index, bit in enumerate(bits):
            conflict = excludes[index] & allowed
            if (allowed & bit) and conflict:
                other = (conflict & -conflict).bit_length()-1
                return (compatible(allowed & ~descendants[index])
                        | compatible(allowed & ~descendants[other]))
        return {allowed}

    plans = []
    for allowed in sorted(compatible(buildable), key=lambda mask: (-mask.bit_count(), mask)):
        if not any((plan & allowed) == allowed for plan in plans):
            plans.append(allowed)
    return buildable, ancestors, [buildable & ~plan for plan in plans]


class CapitalBossReward:
    uses_battle_shaping = True

    def __init__(self, env):
        self.env = env
        self.progression = p = env.progression
        self.target = env.objective_enemy
        enemy_ids = np.asarray(p.enemy_ids)
        (self.guard_slot,) = np.flatnonzero(enemy_ids[self.target])
        guard_id = int(enemy_ids[self.target, self.guard_slot])
        guard = p.stats(guard_id, p.base_levels[guard_id])
        traits = p.traits[guard_id]
        self.guard_tile = jnp.asarray(env.map_config['opponent_positions'][self.target], jnp.int32)
        self.guard_armor = guard[ARMOR] + CAPITAL_ARMOR
        armor_factor = 1. - jnp.clip(self.guard_armor, 0., 90.) / 100.
        self.guard = Boss(guard[HP], guard[HP], armor_factor, guard[DAMAGE], hit_probability(guard[ACCURACY]),
                          guard[INITIATIVE], source_bit(traits[1]), traits[2])
        self.control = jnp.asarray([disable_mode(r) for r in p.rows])
        self.control_secondary = jnp.asarray([disable_mode(r, True) for r in p.rows])
        self.direct = jnp.asarray([attack_class(r) in (1, 5, 6) for r in p.rows])
        self.dot = jnp.asarray([attack_class(r, True) in (12, 13, 23) for r in p.rows])
        self.xp_by_enemy = jnp.asarray([[p.rows[i]['exp_kill'] for i in row] for row in enemy_ids],
                                       jnp.int32).sum(axis=1).at[self.target].set(0)
        # Capital 2's raiding parties can respawn. Ordinary map squads cannot.
        raids = env.map_config.get('bot_attack', {}).get('raids', {}).get('enemies', ())
        excluded = jnp.asarray([self.target, *raids], jnp.int32)
        self.progress_enemies = jnp.ones(len(enemy_ids), bool).at[excluded].set(False)
        buildable, ancestors, branches = construction_plans(env.construction)
        self.branch_blocks = jnp.asarray(branches, jnp.uint32)
        primary_ok = (source_bit(p.traits[:, 1]) & self.guard.immunity) == 0
        secondary_ok = (source_bit(p.secondary_sources) & self.guard.immunity) == 0
        controls = ((self.control > 0) & primary_ok) | ((self.control_secondary > 0) & secondary_ok)
        self.control_against_guard = controls
        self.direct_against_guard = self.direct & primary_ok
        self.dot_against_guard = self.dot & secondary_ok
        self.preparation = GuardianPreparation(env, controls, self.direct_against_guard | self.dot_against_guard,
                                               self.guard.source, buildable, ancestors)
        self.guardian_potions = None
        self.reserve_supplies = env.reserve_guardian_supplies
        potions = env.potion_rules
        manual_potions = np.asarray(potions.manual)
        matching_wards = (np.asarray(potions.wards) & int(self.guard.source)) != 0
        potion_ids = sorted((i for i, item in enumerate(potions.items)
                             if manual_potions[i]
                             and not (potions.auto_hero_permanent and item['duration'] == 'permanent')
                             and (item['stat'] >= 0
                                 or (self.reserve_supplies and matching_wards[i]))),
                            key=lambda i: -potions.items[i]['amount'])
        self.planned_potions = jnp.asarray(np.repeat(potion_ids, 2), jnp.int32)

        # Enumerate evolution paths once. The forecast filters them by all required
        # buildings, including ancestors and mutually exclusive construction branches.
        targets, bits, price = map(np.asarray, (p.targets, p.building_bits, p.required))

        def paths(current, cost=0, need=0):
            yield current, cost, need
            for target, bit in zip(targets[current], bits[current]):
                if target and int(bit) & buildable:
                    mask = int(bit)
                    requirement = need | mask | ancestors[mask.bit_length()-1]
                    yield from paths(int(target), cost+int(price[current]), requirement)

        chains = [list(paths(i)) for i in range(len(p.rows))]
        width = max(map(len, chains))
        padded = np.asarray([r+[(0, np.iinfo(np.int32).max, 0)]*(width-len(r))
                             for r in chains], np.int32)
        self.forms = jnp.asarray(padded[:, :, 0])
        self.costs = jnp.asarray(padded[:, :, 1])
        self.requirements = jnp.asarray(padded[:, :, 2], jnp.uint32)
        items = env.item_rules.items if env.items_enabled else ()
        self.artifact_control = jnp.asarray([0.] + [
            r.get('chance', 0.) if r.get('status') == 'paralysis'
            and not (int(source_bit(r.get('source', 0))) & int(self.guard.immunity)) else 0.
            for r in items], jnp.float32)
        self.banner = jnp.asarray([r['category'] == BANNER for r in items], bool)
        self.banner_armor = jnp.asarray([r.get('armor', 0.) for r in items], jnp.float32)
        self.banner_damage = jnp.asarray([r.get('damage', 1.) for r in items], jnp.float32)
        self.battle_items = env.battle_item_rules if env.battle_items_enabled and env.battle_item_rules.count else None
        if self.battle_items is not None:
            rules = self.battle_items
            self.usable_on_boss = ((source_bit(rules.source) & self.guard.immunity) == 0) & rules.enemy
            self.item_control = jnp.where((rules.kind == battle_items.PARALYSIS) | (rules.kind == battle_items.FEAR),
                                          hit_probability(rules.accuracy), 0.)
            self.item_damage = jnp.where((rules.kind == battle_items.STRIKE) | (rules.kind == battle_items.DRAIN),
                                         rules.amount * hit_probability(rules.accuracy), 0.)

    def in_guard_battle(self, s):
        return s.in_battle & (s.enemy == self.target) & ~s.garrison_battle & ~s.bot_autobattle

    def guard_health(self, s):
        outside = self.guard.maximum
        if self.env.spell_casting_enabled:
            outside -= s.enemy_wounds[self.target, self.guard_slot]
        hp = jnp.where(self.in_guard_battle(s), s.hp[6+self.guard_slot], outside)
        return jnp.where(s.alive[self.target], jnp.maximum(0., hp), 0.)

    def boss(self, s):
        boss = self.guard._replace(health=self.guard_health(s))
        if not self.env.spell_casting_enabled:
            return boss
        mods = self.env.casting.modifiers(s.enemy_spell_effects[self.target])
        armor = 1. - jnp.clip(self.guard_armor+mods[ARMOR], 0., 90.)/100.
        return boss._replace(
            armor_factor=armor, damage=jnp.floor(self.guard.damage*mods[DAMAGE]),
            initiative=jnp.floor(self.guard.initiative*mods[INITIATIVE]))

    def party_stats(self, s, ids, levels):
        stats = self.progression.stats(ids, levels)
        stats = stats + s.potion_bonus[:6, :5] + s.potion_temporary[:6, :5] + s.equipment_bonus[:6, :5]
        if self.env.spell_casting_enabled:
            spell = self.env.casting.modifiers(s.spell_effects, party=True)
            factors = jnp.array([1., spell[DAMAGE], spell[ACCURACY], 1., spell[INITIATIVE]])
            stats = (stats*factors).at[:, HP].add(spell[HP]).at[:, ARMOR].add(spell[ARMOR])
        return stats.at[:, ACCURACY].min(95.)

    def party_wards(self, s, ids):
        wards = self.progression.traits[ids, 3] | s.potion_wards[:6]
        if self.env.items_enabled:
            wards |= self.env._equipment_wards(s)[:6]
        if self.env.spell_casting_enabled:
            casts = self.env.casting
            wards |= jnp.bitwise_or.reduce(jnp.where(casts.effect_active(s.spell_effects, casts.bits),
                                                    casts.ward_bits, jnp.uint32(0)), initial=jnp.uint32(0))
        return wards

    def prepare(self, s, boss, ids, stats, health, wards, stock):
        slots = jnp.full(self.planned_potions.shape, -1, jnp.int32)
        if not self.planned_potions.size:
            return stats, health, wards, slots
        potions = self.env.potion_rules
        traits = self.progression.traits[ids]
        primary_ok = (source_bit(traits[:, 1]) & boss.immunity) == 0
        secondary_ok = (source_bit(self.progression.secondary_sources[ids]) & boss.immunity) == 0
        artifact = self.progression.heroes[ids] & jnp.any(self.artifact_control[s.equipped[:2] + 1] > 0)
        controllers = (((self.control[ids] > 0) & primary_ok)
                       | ((self.control_secondary[ids] > 0) & secondary_ok) | artifact)

        def apply(i, carry):
            stats, health, active, doses, stock, wards, slots = carry
            bottle = self.planned_potions[i]
            stat = potions.stats[bottle]
            amount = potions.amounts[bottle]
            permanent = potions.permanent[bottle]
            ward = potions.wards[bottle]
            unused = ((active & potions.bits[bottle]) == 0) & (~permanent | (doses[:, stat] == 0))
            eligible = (health > 0) & unused & (stock[bottle] > 0)
            armor_hit = boss.damage*(1.-jnp.clip(stats[:, ARMOR], 0., 90.)/100.)
            protected = ((wards | traits[:, 2]) & boss.source) != 0
            endangered = ~protected & (armor_hit >= health)
            survival = (stat == ARMOR) | (stat == HP) | (ward != 0)
            utility = jnp.where(stat == DAMAGE, stats[:, DAMAGE], stats[:, DAMAGE]+180.*controllers)
            utility += jnp.where(survival, 250.*(endangered & controllers)+35.*endangered, 0.)
            eligible &= ~(survival & protected)
            slot = jnp.argmax(jnp.where(eligible, utility, -1.))
            use = eligible[slot]
            old = stats[slot, stat]
            grown = jnp.where(stat == ARMOR, old+amount, jnp.rint(old*(1.+amount/100.)))
            delta = jnp.where(use, grown-old, 0.)
            return (stats.at[slot, stat].add(delta),
                    health.at[slot].add(jnp.where(stat == HP, delta, 0.)),
                    active.at[slot].set(active[slot] | jnp.where(use, potions.bits[bottle], jnp.uint32(0))),
                    doses.at[slot, stat].add(use & permanent), stock.at[bottle].add(-use.astype(jnp.int32)),
                    wards.at[slot].set(wards[slot] | jnp.where(use, ward, jnp.uint32(0))),
                    slots.at[i].set(jnp.where(use, slot, -1)))

        stats, health, _, _, _, wards, slots = jax.lax.fori_loop(
            0, self.planned_potions.size, apply,
            (stats, health, s.potion_active[:6], s.potion_doses[:6], stock, wards, slots))
        return stats, health, wards, slots

    def equip_guardian_buffs(self, state):
        if not self.planned_potions.size:
            return state
        ids, levels = state.unit_ids[:6], state.unit_levels[:6]
        _, _, _, slots = self.prepare(
            state, self.boss(state), ids, self.party_stats(state, ids, levels),
            state.hp[:6].astype(jnp.float32), self.party_wards(state, ids), state.potions)
        potions = self.env.potion_rules

        def apply(i, party):
            slot = jnp.maximum(slots[i], 0)
            intrinsic = self.env._potion_intrinsic(ids[slot], levels[slot])
            return potions._consume(party, self.planned_potions[i], slot, slots[i] >= 0,
                                    intrinsic[HP].astype(party.hp.dtype), intrinsic)

        return jax.lax.fori_loop(0, self.planned_potions.size, apply, state)

    def estimate(self, s, boss, ids, levels, stats, health, plan=False, future=False, stock=None):
        p = self.progression
        traits = p.traits[ids]
        primary_ok = (source_bit(traits[:, 1]) & boss.immunity) == 0
        secondary_ok = (source_bit(p.secondary_sources[ids]) & boss.immunity) == 0
        heroes = p.heroes[ids]
        potions = self.env.potion_rules
        stock = s.potions if stock is None else stock
        if potions.guardian_automatic:
            living = health > 0
            armor = potions.guardian_armor_doses(s.potion_active[:6], stock,
                                                 heroes & living, self.preparation.eligible[ids] & living)
            stats = stats.at[:, ARMOR].add(potions.guardian_armor_bonus(armor))
            if potions.hero_health is not None:
                eligible = heroes & living & (s.potion_doses[:6, HP] == 0)
                take_health = eligible & (jnp.cumsum(eligible) == 1) & (stock[potions.hero_health] > 0)
                grown = jnp.minimum(MAX_HP, jnp.maximum(stats[:, HP]+1., jnp.rint(stats[:, HP]*1.15)))
                stats = stats.at[:, HP].set(jnp.where(take_health, grown, stats[:, HP]))
                health = jnp.where(take_health, jnp.minimum(MAX_HP, jnp.rint(health*1.15)), health)
        wards = self.party_wards(s, ids)
        artifact = heroes * jnp.max(self.artifact_control[s.equipped[:2] + 1])
        if plan or self.reserve_supplies:
            stats, health, wards, _ = self.prepare(s, boss, ids, stats, health, wards, stock)
        accuracy = hit_probability(stats[:, ACCURACY])
        secondary = p.secondary_stats(ids, levels)
        secondary_hit = accuracy*hit_probability(secondary[:, 1])*secondary_ok
        primary_hit = accuracy*primary_ok
        short = jnp.where(self.control[ids] == SHORT, primary_hit, 0.)
        short += (1.-short)*jnp.where(self.control_secondary[ids] == SHORT, secondary_hit, 0.)
        long = jnp.where(self.control[ids] == LONG, primary_hit, 0.)
        long += (1.-long)*jnp.where(self.control_secondary[ids] == LONG, secondary_hit, 0.)
        long += (1.-long)*accuracy*artifact
        damage = jnp.where(self.direct[ids] & primary_ok,
                           stats[:, DAMAGE] * accuracy * (1. + p.double_strike[ids]) * boss.armor_factor, 0.)
        damage += jnp.where(self.dot[ids] & secondary_ok, secondary[:, 0]*secondary_hit, 0.)
        item_control = item_damage = jnp.float32(0.)
        rules = self.battle_items
        if rules is not None:
            if plan:
                available = (rules.stock(s) > 0) & (rules.access(self.env, s) | future)
            else:
                available = jnp.any((jnp.arange(rules.count)[:, None] == s.battle_items)
                                    & (s.battle_item_charges[None, :] > 0), axis=1)
            available &= self.usable_on_boss & jnp.any(heroes & (health > 0.))
            item_damage = self.item_damage*boss.armor_factor
            best = jnp.argmax(jnp.where(available, item_damage + 40.*self.item_control, -1.))
            item_control = jnp.where(available[best], self.item_control[best], 0.)
            item_damage = jnp.where(available[best], item_damage[best], 0.)
        return boss_forecast(boss, stats, health, damage, short*(1.-long), long, traits[:, 2], wards,
                             heroes, item_control, item_damage)

    def now(self, s, boss):
        if self.reserve_supplies and self.env.items_enabled:
            s = self.env._refresh_equipment(s, guardian_entry=True)
        ids, levels, health = s.unit_ids[:6], s.unit_levels[:6], s.hp[:6].astype(jnp.float32)
        stats = self.party_stats(s, ids, levels)
        planned = self.estimate(s, boss, ids, levels, stats, health, plan=True).score()
        equipped = self.estimate(s, boss, ids, levels, stats, health).score()
        near = jnp.max(jnp.abs(s.position - self.guard_tile)) <= 1
        return jnp.where(near, .7*planned + .3*equipped, planned)

    def project(self, s, profile):
        p = self.progression
        ids, current = s.unit_ids[:6], s.unit_levels[:6]
        heroes = p.heroes[ids]
        share = jnp.sum(jnp.where(s.alive, self.xp_by_enemy, 0)) // jnp.maximum(1, jnp.sum(ids > 0))
        budget = s.unit_xp[:6] + share
        blocked = s.blocked_buildings | self.branch_blocks[profile]
        allowed = ((self.requirements[ids] & blocked) == 0) & (self.costs[ids] <= budget[:, None])
        selected = jnp.argmax(jnp.where(allowed, self.costs[ids], -1), axis=1)
        form = self.forms[ids, selected]
        level = jnp.where(form == ids, current, p.base_levels[form])
        left = budget - self.costs[ids, selected]
        room = jnp.where(heroes, jnp.maximum(0, HERO_PROJECTION_CAP-level), MAX_LEVEL-level)
        increment = left // jnp.maximum(1, p.required_xp(form, level))
        level += jnp.where(p.dynamic[form] | p.scenario_dynamic[form], jnp.minimum(room, increment), 0)
        return form, level

    def ceiling_stock(self, s):
        stock = s.potions
        if self.env.chests_enabled:
            stock += jnp.sum(jnp.where(s.chest_alive[:, None], self.env.chest_rules.loot, 0), axis=0)
        if self.env.ruins_enabled:
            stock += jnp.sum(jnp.where(~s.ruin_looted[:, None], self.env.ruins.loot, 0), axis=0)
        return stock

    def ceiling_profile(self, s, boss, profile, stock):
        p = self.progression
        current_ids, current = s.unit_ids[:6], s.unit_levels[:6]
        heroes = p.heroes[current_ids]
        future = jnp.max(jnp.where(heroes, current, 0)) < HERO_PROJECTION_CAP
        form, level = self.project(s, profile)
        stats = self.party_stats(s, form, level)
        if self.banner.size:
            owned = jnp.any(s.item_inventory[:, None] == jnp.arange(self.banner.size), axis=0)
            possible = self.banner & owned & (s.equipped[2] < 0) & future & jnp.any(heroes)
            choice = jnp.argmax(jnp.where(possible, self.banner_armor + 100.*(self.banner_damage-1.), -1.))
            stats = stats.at[:, DAMAGE].multiply(jnp.where(possible[choice], self.banner_damage[choice], 1.))
            stats = stats.at[:, ARMOR].add(jnp.where(possible[choice], self.banner_armor[choice], 0.))
        health = jnp.where(form > 0, stats[:, HP], 0.)
        return self.estimate(s, boss, form, level, stats, health, plan=True, future=future, stock=stock)

    def ceiling(self, s, boss):
        if self.reserve_supplies and self.env.items_enabled:
            s = self.env._refresh_equipment(s, guardian_entry=True)
        stock = self.ceiling_stock(s)

        def check(profile, best):
            compatible = (s.buildings & self.branch_blocks[profile]) == 0
            return scheduled_estimate(compatible, best, lambda: jnp.maximum(
                best, self.ceiling_profile(s, boss, profile, stock).score()))

        return jax.lax.fori_loop(0, self.branch_blocks.size, check, jnp.float32(0.))

    def reset(self, s):
        boss = self.boss(s)
        return s.replace(capital_boss_potential=jnp.array([self.now(s, boss), self.ceiling(s, boss)], jnp.float32),
                         capital_boss_progress=self.preparation.reset(s))

    def battle(self, before, hp, max_hp):
        cells = self.progression.sizes[before.unit_ids[:6]]
        loss = jnp.sum(cells * (before.hp[:6] - hp[:6]) / jnp.maximum(1., max_hp[:6])) / jnp.maximum(1, cells.sum())
        slot = self.guard_slot + 6
        damage = (before.hp[slot] - hp[slot]) / jnp.maximum(1., max_hp[slot])
        return damage - .25*loss

    def finish(self, before, world, after, battle_reward, upgrades, action, valid, auto_potions_spent=0):
        # Always advance once per vectorized environment call. Keeping the clock
        # across resets makes refreshes fall on the same ticks for all PPO lanes.
        clock = (before.capital_boss_clock[0] + 1) % CEILING_REFRESH
        on_map = ~after.done & ~after.in_battle
        boss = self.boss(after)
        previous = before.capital_boss_potential
        now = scheduled_estimate(on_map & (clock % NOW_REFRESH == 0), previous[0], lambda: self.now(after, boss))
        ceiling = scheduled_estimate(on_map & (clock == 0), previous[1], lambda: self.ceiling(after, boss))
        values = jnp.where(after.done, 0., jnp.array([now, ceiling], jnp.float32))
        # This replaces the step cost at termination. A failure with no
        # progress has the same discounted base return at every episode length.
        damage_fraction = 1. - boss.health / jnp.maximum(1., boss.maximum)
        terminal = jnp.where(after.won, 10., -FAILURE_COST + 5.*damage_fraction)
        base = jnp.where(after.done, terminal, -STEP_COST)
        permanent_party = world.in_battle & ~world.summon_battle & ~world.garrison_battle & ~world.bot_autobattle
        cleared = jnp.sum(self.progress_enemies & world.alive & ~after.alive) * permanent_party
        previous_upgrades = before.capital_boss_progress[0]
        rewarded_upgrades = jnp.minimum(UPGRADE_REWARD_LIMIT-previous_upgrades, upgrades*permanent_party)
        entered = valid & ~before.in_battle & self.in_guard_battle(world) & ~world.summon_battle
        progress, preparation_reward = self.preparation.rewards(
            before, world, after, upgrades, entered, action, valid, auto_potions_spent)
        survived_rounds = (jnp.minimum(GUARDIAN_ROUND_LIMIT, after.capital_rounds_rewarded)
                           - jnp.minimum(GUARDIAN_ROUND_LIMIT, before.capital_rounds_rewarded))
        magic = jnp.bool_(False)
        if self.env.spell_casting_enabled and self.env.casting.kinds.size:
            cast = world.last_cast_spell
            kind = self.env.casting.kinds[jnp.maximum(0, cast)]
            magic = valid & ~before.in_battle & (cast >= 0) & ((kind == CAST_DAMAGE) | (kind == CAST_SUMMON))
        shaping = jnp.dot(jnp.array([1.4, 1.], jnp.float32), GAMMA*values - previous)
        reward = (base + shaping + battle_reward + ARMY_CLEAR_REWARD*cleared
                  + UPGRADE_REWARD*rewarded_upgrades - SPELL_COST*magic
                  + preparation_reward + .18*survived_rounds)
        return after.replace(capital_boss_potential=values, capital_boss_clock=clock[None],
                             capital_boss_progress=progress.at[0].add(rewarded_upgrades)), reward
