"""Reward map clearance and actual party progression for Default Capital 2."""

import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_capital_boss_reward import CapitalBossReward, FAILURE_COST, STEP_COST
from stoix.envs.number_grid_combat import ACCURACY, ARMOR, DAMAGE, INITIATIVE
from stoix.envs.number_grid_guardian_preparation import PROTECTED_ENTRY, QUALIFIED_ENTRY, SUPPLIES
from stoix.envs.number_grid_guardian_potions import GuardianPotions
from stoix.envs.number_grid_guardian_route import guardian_terrain_distances


PROMOTIONS, PAID_MILESTONES, CLEARED_SQUADS = 0, 1, 5
INCUBUS_BRANCH = (('warlock',), ('demonologist',), ('incubus',))
FACTION_REWARD_BRANCHES = {
    'empire': (('priest', 'cleric'), ('hierophant', 'abbess'), ('patriarch', 'prophetess')),
    'elves': (('reference_g000uu8032',), ('deva_roshi',), ('sundancer', 'sylfid')),
    'undead_hordes': (('spectre',), (), ('shadow',)),
    'mountain_clans': (('reference_g000uu0030',), ('reference_g000uu0032',), ('ismir_son',)),
}
FACTION_BRANCH_CHART_UNITS = {
    'empire': {'prophetess': 'Прорицательница', 'patriarch': 'Патриарх'},
    'elves': {'sundancer': 'Солнечная танцовщица', 'sylfid': 'Сильфида'},
    'undead_hordes': {'spectre': 'Призрак', 'shadow': 'Тень'},
    'mountain_clans': {'ismir_son': 'Сын Имира'},
}
BRANCH_EVOLUTION_FIELDS = {key: f'capital_{key}_evolved'
                           for units in FACTION_BRANCH_CHART_UNITS.values() for key in units}
BRANCH_BUILDINGS_FIELD = 'capital_branch_buildings'
GUARDIAN_APPROACH_DISTANCES = (20, 10, 3)
GUARDIAN_APPROACH_FIELDS = {distance: f'capital_guardian_approach_{distance}' for distance in GUARDIAN_APPROACH_DISTANCES}


class CapitalClearanceReward(CapitalBossReward):
    uses_battle_shaping = False

    def __init__(self, env):
        super().__init__(env)
        absent = jnp.asarray(env.map_config.get('absent_enemies', ()), jnp.int32)
        self.clearance_targets = self.progress_enemies.at[absent].set(False)
        target_count = int(self.clearance_targets.sum())
        self.clearance_thresholds = (target_count*jnp.arange(1, 5) + 3) // 4
        self.clearance_bonuses = jnp.asarray([.50, .75, 1., 1.50], jnp.float32)
        self.guardian_first_battle_reward = env.map_config.get('capital_guardian_first_battle_reward', 0.)
        clearance_pct = env.map_config.get('capital_guardian_first_battle_clearance_pct', 0)
        if (type(self.guardian_first_battle_reward) not in (int, float)
                or not np.isfinite(self.guardian_first_battle_reward) or self.guardian_first_battle_reward < 0):
            raise ValueError('capital_guardian_first_battle_reward must be finite and nonnegative')
        if type(clearance_pct) is not int or not 0 <= clearance_pct <= 100:
            raise ValueError('capital_guardian_first_battle_clearance_pct must be an integer from 0 to 100')
        self.guardian_first_battle_min_cleared = (target_count * clearance_pct + 99) // 100
        self.first_battle_observation_size = 2 if self.guardian_first_battle_reward else 0
        self.edwin_victory_reward = env.map_config.get('capital_edwin_victory_reward', 0.)
        self.edwin_enemy = env.bot_attack.enemy if env.bot_attack.enabled else -1

        p = self.progression
        faction = env.construction.faction
        faction_branch = (FACTION_REWARD_BRANCHES.get(faction)
                          if env.map_config.get('capital_faction_branch_rewards') else None)
        branches = faction_branch or INCUBUS_BRANCH
        forms = tuple(key for tier in branches for key in tier)
        form_ids = [p.ids.get(key, 0) for key in forms]
        self.branch_forms = jnp.asarray(form_ids, jnp.int32)
        self.final_forms = jnp.arange(len(forms) - len(branches[-1]), len(forms), dtype=jnp.int32)
        targets, buildings = np.asarray(p.targets), np.asarray(p.building_bits)
        self.branch_buildings = jnp.asarray([
            np.bitwise_or.reduce(buildings[targets == uid], initial=0) if uid else 0 for uid in form_ids
        ], jnp.uint32)
        # Guardian damage milestones occupy bits 4 and 5.
        first_bit = 6 if faction_branch else 0
        flags = tuple(1 << (first_bit + index) for index in range(len(forms) + len(branches[-1])))
        self.branch_flags = jnp.asarray(flags, jnp.int32)
        approach_rewards = env.map_config.get('capital_guardian_approach_rewards', ())
        self.approach_enabled = bool(approach_rewards)
        if self.approach_enabled:
            if (not self.guardian_first_battle_min_cleared or len(approach_rewards) != len(GUARDIAN_APPROACH_DISTANCES)
                    or any(type(reward) not in (int, float) or not np.isfinite(reward) or reward <= 0
                           for reward in approach_rewards)):
                raise ValueError('Guardian approach rewards require a clearance threshold and three positive bonuses')
            first_approach_bit = max(6, first_bit + len(flags))
            self.approach_flags = jnp.asarray(
                [1 << (first_approach_bit + index) for index in range(len(GUARDIAN_APPROACH_DISTANCES))], jnp.int32)
            self.approach_distances = jnp.asarray(GUARDIAN_APPROACH_DISTANCES, jnp.int32)
            self.approach_rewards = jnp.asarray(approach_rewards, jnp.float32)
            target = tuple(env.map_config['opponent_positions'][self.target])
            self.guardian_distances = jnp.asarray(
                guardian_terrain_distances(env.size, target, set(env.territory.impassable_cells)))
        self.branch_bonuses = jnp.asarray(
            [bonus for bonus, tier in zip((.15, .45, .90), branches) for _ in tier]
            + [.45] * len(branches[-1]), jnp.float32)
        self.building_bonuses = jnp.asarray(
            [bonus for bonus, tier in zip((.10, .15, .25), branches) for _ in tier], jnp.float32)
        chart_units = FACTION_BRANCH_CHART_UNITS.get(faction, {}) if faction_branch else {}
        self.branch_chart_flags = {BRANCH_EVOLUTION_FIELDS[key]: flags[index]
                                   for index, key in enumerate(forms) if key in chart_units}
        potions = env.potion_rules
        if self.reserve_supplies and potions.guardian_automatic:
            self.guardian_potions = GuardianPotions(self)
        armor = (potions.stats == ARMOR) & (potions.amounts > 0)
        stat_boost = (potions.stats == ACCURACY) | (potions.stats == INITIATIVE) | (potions.stats == DAMAGE)
        self.potion_pickup_bonuses = jnp.where(
            armor & self.preparation.protective_stock, .30, .15*(armor | stat_boost | potions.permanent))
        armor_pickup_rewards = env.map_config.get('capital_guardian_armor_pickup_rewards', {})
        for key, bonus in armor_pickup_rewards.items():
            if (key not in ('invulnerability', 'bark') or type(bonus) not in (int, float)
                    or not np.isfinite(bonus) or bonus < 0):
                raise ValueError('Guardian armor pickup rewards require armor potion keys and finite nonnegative bonuses')
            if key in potions.keys:
                self.potion_pickup_bonuses = self.potion_pickup_bonuses.at[potions.keys.index(key)].set(bonus)
        self.guardian_progress_rewards = env.map_config.get('capital_boss_reward_version', 10) >= 11
        if self.guardian_progress_rewards:
            per_round = .20 * .90**np.arange(env.max_rounds - 1)
            self.guardian_round_totals = jnp.asarray(np.r_[0., np.cumsum(per_round)], jnp.float32)
            self.guardian_damage_thresholds = jnp.ceil(self.guard.maximum / jnp.asarray([3., 2.]))
            self.guardian_damage_flags = jnp.asarray([1 << 4, 1 << 5], jnp.int32)
            self.guardian_damage_bonuses = jnp.asarray([1., 2.], jnp.float32)

    def reset(self, state):
        return state.replace(capital_boss_progress=self.preparation.reset(state))

    def first_battle_observation(self, state):
        cleared = state.capital_boss_progress[CLEARED_SQUADS]
        progress = jnp.minimum(cleared / max(self.guardian_first_battle_min_cleared, 1), 1.)
        return jnp.asarray([progress, state.capital_guardian_bonus_paid], jnp.float32)

    def new_branch_buildings(self, before, after):
        return ((after.buildings & ~before.buildings) & self.branch_buildings) != 0

    def branch_events(self, before, after):
        paid = after.capital_boss_progress[PAID_MILESTONES] & ~before.capital_boss_progress[PAID_MILESTONES]
        return {BRANCH_BUILDINGS_FIELD: jnp.sum(self.new_branch_buildings(before, after)),
                **{name: (paid & flag) != 0 for name, flag in self.branch_chart_flags.items()}}

    def approach_events(self, before, after):
        paid = after.capital_boss_progress[PAID_MILESTONES] & ~before.capital_boss_progress[PAID_MILESTONES]
        return {name: (paid & flag) != 0 for name, flag in zip(GUARDIAN_APPROACH_FIELDS.values(), self.approach_flags)}

    def finish(self, before, world, after, battle_reward, upgrades, action, valid, auto_potions_spent=0):
        progress = before.capital_boss_progress
        permanent_party = valid & world.in_battle & ~world.summon_battle & ~world.garrison_battle & ~world.bot_autobattle
        party_cleared = permanent_party*jnp.sum(self.clearance_targets & world.alive & ~after.alive)
        previous_cleared = progress[CLEARED_SQUADS]
        cleared = previous_cleared + party_cleared
        reached = ((previous_cleared < self.clearance_thresholds)
                   & (cleared >= self.clearance_thresholds))
        clearance = .40*party_cleared + jnp.sum(self.clearance_bonuses*reached)

        promoted_count = upgrades * permanent_party
        rewarded_upgrades = jnp.minimum(20 - progress[PROMOTIONS], promoted_count)
        rewardable = self.progression.rewardable_promotions(world, after.last_promoted)
        promoted = ((rewardable >> jnp.arange(6, dtype=jnp.uint32)) & 1) != 0
        forms = after.unit_ids[:6]
        living = (forms != 0) & (after.hp[:6] > 0)
        evolved = (promoted_count > 0) & promoted & living & (forms != world.unit_ids[:6])
        matching = (self.branch_forms[:, None] == forms) & living
        new_forms = jnp.any(matching & evolved, axis=1)
        second_final = new_forms[self.final_forms] & (jnp.sum(matching[self.final_forms], axis=1) >= 2)
        stages = jnp.concatenate((new_forms, second_final))
        paid = progress[PAID_MILESTONES]
        new_stages = stages & ((paid & self.branch_flags) == 0)
        branch = jnp.sum(self.branch_bonuses*new_stages)
        paid |= jnp.sum(self.branch_flags*stages)
        construction = jnp.sum(self.building_bonuses*self.new_branch_buildings(before, after))

        guardian_battle = permanent_party & self.in_guard_battle(world)
        entered = ~before.in_battle & guardian_battle
        acquired = self.preparation.acquired_doses(before, world, after, entered, auto_potions_spent)
        supplies, prepared, armored = self.preparation.entry_milestones(before, world, acquired, entered)
        base = jnp.where(after.done, jnp.where(after.won, 10., -FAILURE_COST), -STEP_COST)
        reward = base + clearance + .20*rewarded_upgrades + branch + construction
        if self.approach_enabled:
            old_distance = self.guardian_distances[before.position[0], before.position[1]]
            new_distance = self.guardian_distances[world.position[0], world.position[1]]
            crossings = (old_distance > self.approach_distances) & (new_distance <= self.approach_distances)
            earned = (valid & ~before.in_battle & (previous_cleared >= self.guardian_first_battle_min_cleared)
                      & crossings & ((paid & self.approach_flags) == 0))
            reward += jnp.sum(self.approach_rewards * earned)
            paid |= jnp.sum(self.approach_flags * earned)
        if self.guardian_first_battle_reward:
            eligible_entry = (entered & (before.capital_entry_strength < 0) & (world.capital_entry_strength >= 0)
                              & (previous_cleared >= self.guardian_first_battle_min_cleared))
            reward += self.guardian_first_battle_reward * eligible_entry
            after = after.replace(capital_guardian_bonus_paid=after.capital_guardian_bonus_paid | eligible_entry)
        if self.edwin_victory_reward:
            edwin_won = (permanent_party & (world.enemy == self.edwin_enemy)
                         & (after.bot_hero_victories > before.bot_hero_victories))
            reward += self.edwin_victory_reward * edwin_won
        reward += jnp.sum(acquired*self.potion_pickup_bonuses)
        if self.guardian_progress_rewards:
            # The round counter tracks the best completed round in this episode.
            round_gain = (self.guardian_round_totals[after.capital_rounds_rewarded]
                          - self.guardian_round_totals[before.capital_rounds_rewarded])
            damage = self.guard.maximum - self.guard_health(after)
            reached_damage = guardian_battle & (damage >= self.guardian_damage_thresholds)
            new_damage = reached_damage & ((paid & self.guardian_damage_flags) == 0)
            reward += round_gain + jnp.sum(self.guardian_damage_bonuses*new_damage)
            paid |= jnp.sum(self.guardian_damage_flags*reached_damage)
        progress = (progress.at[PROMOTIONS].add(rewarded_upgrades)
                    .at[PAID_MILESTONES].set(paid)
                    .at[CLEARED_SQUADS].set(cleared)
                    .at[SUPPLIES].set(supplies)
                    .at[QUALIFIED_ENTRY].set(progress[QUALIFIED_ENTRY] | prepared)
                    .at[PROTECTED_ENTRY].set(progress[PROTECTED_ENTRY] | armored))
        return after.replace(capital_boss_progress=progress), reward
