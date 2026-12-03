"""Reward map clearance and actual party progression for Default Capital 2."""

import jax.numpy as jnp
import numpy as np

from stoix.envs.number_grid_capital_boss_reward import CapitalBossReward, FAILURE_COST, STEP_COST
from stoix.envs.number_grid_combat import ACCURACY, ARMOR, DAMAGE, INITIATIVE
from stoix.envs.number_grid_guardian_preparation import PROTECTED_ENTRY, QUALIFIED_ENTRY, SUPPLIES
from stoix.envs.number_grid_guardian_potions import GuardianPotions


PROMOTIONS, PAID_MILESTONES, CLEARED_SQUADS = 0, 1, 5


class CapitalClearanceReward(CapitalBossReward):
    uses_battle_shaping = False

    def __init__(self, env):
        super().__init__(env)
        absent = jnp.asarray(env.map_config.get('absent_enemies', ()), jnp.int32)
        self.clearance_targets = self.progress_enemies.at[absent].set(False)
        target_count = int(self.clearance_targets.sum())
        self.clearance_thresholds = (target_count*jnp.arange(1, 5) + 3) // 4
        self.clearance_bonuses = jnp.asarray([.50, .75, 1., 1.50], jnp.float32)

        p = self.progression
        stages = [p.ids.get(name, 0) for name in ('warlock', 'demonologist', 'incubus')]
        self.branch_forms = jnp.asarray(stages, jnp.int32)
        targets, buildings = np.asarray(p.targets), np.asarray(p.building_bits)
        self.branch_buildings = jnp.asarray([
            np.bitwise_or.reduce(buildings[targets == uid], initial=0) if uid else 0 for uid in stages
        ], jnp.uint32)
        self.branch_flags = jnp.left_shift(jnp.int32(1), jnp.arange(4, dtype=jnp.int32))
        self.branch_bonuses = jnp.asarray([.15, .45, .90, .45], jnp.float32)
        self.building_bonuses = jnp.asarray([.10, .15, .25], jnp.float32)
        potions = env.potion_rules
        if self.reserve_supplies and potions.guardian_automatic:
            self.guardian_potions = GuardianPotions(self)
        armor = (potions.stats == ARMOR) & (potions.amounts > 0)
        stat_boost = (potions.stats == ACCURACY) | (potions.stats == INITIATIVE) | (potions.stats == DAMAGE)
        self.potion_pickup_bonuses = jnp.where(
            armor & self.preparation.protective_stock, .30, .15*(armor | stat_boost | potions.permanent))
        self.guardian_progress_rewards = env.map_config.get('capital_boss_reward_version', 10) >= 11
        if self.guardian_progress_rewards:
            per_round = .20 * .90**np.arange(env.max_rounds - 1)
            self.guardian_round_totals = jnp.asarray(np.r_[0., np.cumsum(per_round)], jnp.float32)
            self.guardian_damage_thresholds = jnp.ceil(self.guard.maximum / jnp.asarray([3., 2.]))
            self.guardian_damage_flags = jnp.asarray([1 << 4, 1 << 5], jnp.int32)
            self.guardian_damage_bonuses = jnp.asarray([1., 2.], jnp.float32)

    def reset(self, state):
        return state.replace(capital_boss_progress=self.preparation.reset(state))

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
        promoted = ((after.last_promoted >> jnp.arange(6, dtype=jnp.uint32)) & 1) != 0
        forms = after.unit_ids[:6]
        living = (forms != 0) & (after.hp[:6] > 0)
        evolved = (promoted_count > 0) & promoted & living & (forms != world.unit_ids[:6])
        new_forms = jnp.any((self.branch_forms[:, None] == forms) & evolved, axis=1)
        second_incubus = new_forms[2] & (jnp.sum(living & (forms == self.branch_forms[2])) >= 2)
        stages = jnp.concatenate((new_forms, second_incubus[None]))
        paid = progress[PAID_MILESTONES]
        new_stages = stages & ((paid & self.branch_flags) == 0)
        branch = jnp.sum(self.branch_bonuses*new_stages)
        paid |= jnp.sum(self.branch_flags*stages)
        built = (after.buildings & ~before.buildings) & self.branch_buildings
        construction = jnp.sum(self.building_bonuses*(built != 0))

        guardian_battle = permanent_party & self.in_guard_battle(world)
        entered = ~before.in_battle & guardian_battle
        acquired = self.preparation.acquired_doses(before, world, after, entered, auto_potions_spent)
        supplies, prepared, armored = self.preparation.entry_milestones(before, world, acquired, entered)
        base = jnp.where(after.done, jnp.where(after.won, 10., -FAILURE_COST), -STEP_COST)
        reward = base + clearance + .20*rewarded_upgrades + branch + construction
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
