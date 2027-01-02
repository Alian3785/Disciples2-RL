"""Cross-system JAX regressions using the actual world and battle transitions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stoix.envs.number_grid import CONTINUE, DEFEAT, DEFEND, SHOOT, WITHDRAW, NumberGrid, load_map
from stoix.envs.number_grid_combat import ARMOR, DAMAGE, INITIATIVE
from stoix.envs.number_grid_summoning import COPY_ALLY
from stoix.tests.number_grid_fixtures import compiled_method


def game(name, **options):
    env = NumberGrid(map_config={**load_map(name), **options})
    state, _ = compiled_method(env, 'reset')(jax.random.PRNGKey(42))
    return env, state


def cast(env, state, spell):
    rules = env.casting
    index = next(i for i, row in enumerate(rules.rows) if row['id'] == spell)
    s = state.replace(learned_spells=state.learned_spells | rules.book_bits[index],
                      mana=jnp.full_like(state.mana, 999))
    action = jnp.int32(rules.start + index)
    hp, cap = env.max_hp(s), env.movement_cap(s)
    assert rules.valid(s, action, hp, cap)
    return rules.apply(s, action, hp, cap)[0]


def hit(env, state, action):
    assert compiled_method(env, 'action_mask')(state)[action]
    return compiled_method(env, '_battle_step')(state, jnp.int32(action), state.battle_key,
                                                 jnp.zeros(env.random_size))[0]


@pytest.fixture(scope='module')
def elves():
    return game('current', faction='elves', battle_items=True, hero_skills=True,
                hero_roster=['doppelganger', 'g000uu8009', 'elementalist', None, None, None])


@pytest.fixture(scope='module')
def small():
    return game('small', initial_items={'orb_of_rage': 1})


def test_swarm_debuffs_only_the_visible_enemy(elves):
    env, s = elves
    casted = cast(env, s, 'g000ss0101')
    assert casted.last_spell_target == 0 and casted.mana[4] == 899
    battle = compiled_method(env, '_begin_battle')(casted.replace(enemy=jnp.int32(0)))
    assert battle.spell_mods[1, ARMOR] == 0 and battle.spell_mods[6, DAMAGE] == jnp.float32(.9)


def test_copied_leader_cannot_use_the_real_leaders_items(elves):
    env, s = elves
    rules = env.battle_item_rules
    s = rules.equip(env, s, jnp.int32(rules.equip_start + rules.keys.index('healing')))
    battle = compiled_method(env, '_begin_battle')(s.replace(enemy=jnp.int32(0), hp=s.hp.at[1].add(-10)))
    copied = hit(env, battle, COPY_ALLY+1)
    assert copied.copied[0] and env._equipment_hero(copied) == 1
    mask = compiled_method(env, 'action_mask')
    assert not mask(copied.replace(actor=jnp.int32(0)))[rules.use_start+1]
    assert mask(copied.replace(actor=jnp.int32(1)))[rules.use_start+1]


def test_galean_expiry_resolves_defeat_after_promotions(elves):
    env, s = elves
    alone = s.replace(hp=s.hp.at[0].set(0).at[2].set(0))
    blessed = cast(env, alone, 'g000ss0116')
    b = compiled_method(env, '_begin_battle')(blessed.replace(enemy=jnp.int32(0)))
    assert b.actor == 1 and b.hp[1] == 185
    step = compiled_method(env, 'step')
    for hp, promoted, expected in ((15, False, 0), (50, False, 0), (51, False, 1), (15, True, 1)):
        z = b.replace(hp=b.hp.at[1].set(hp).at[6].set(1))
        if promoted:
            needed = env.progression.required_xp(z.unit_ids, z.unit_levels)
            z = z.replace(unit_xp=z.unit_xp.at[1].set(needed[1]-1))
        for seed in range(10):
            after, ts = step(z.replace(battle_key=jax.random.PRNGKey(seed)), jnp.int32(SHOOT))
            if not after.alive[0]:
                break
        assert not after.alive[0] and not after.won and not after.in_battle
        assert bool(after.last_promoted & 2) == promoted
        if not expected:
            assert after.done and after.lost and after.last_event == DEFEAT
            assert not jnp.any(after.hp[:6]) and ts.reward < 0 and after.number == z.number
            assert not jnp.any(compiled_method(env, 'action_mask')(after)[:8])
        else:
            assert not after.done and not after.lost
            assert after.hp[1] == (env.max_hp(after)[1] if promoted else expected)


def test_galean_expiry_on_withdrawal_keeps_the_enemy_alive(elves):
    env, s = elves
    blessed = cast(env, s.replace(hp=s.hp.at[0].set(0).at[2].set(0)), 'g000ss0116')
    battle = compiled_method(env, '_begin_battle')(blessed.replace(enemy=jnp.int32(0)))
    for hp, event in ((50, DEFEAT), (51, WITHDRAW)):
        fleeing = battle.replace(retreating=battle.retreating.at[1].set(True),
                                 hp=battle.hp.at[1].set(hp))
        after, _ = compiled_method(env, 'step')(fleeing, jnp.int32(CONTINUE))
        assert after.alive[0] and not after.in_battle and not after.won
        assert after.hp[1] == hp-50 and after.last_event == event
        assert bool(after.lost) == bool(after.done) == (hp == 50)


def test_elf_terrain_and_special_guardian_preparation():
    env, s = game('default-capital-2-elves')
    leader = int(env._equipment_hero(s))
    for key in ('g000uu8009', 'g000uu8011'):
        party = s.replace(unit_ids=s.unit_ids.at[leader].set(env.progression.ids[key]))
        np.testing.assert_array_equal(env.travel_costs(party), [2, 2, 2, 6])
        dead = party.replace(hp=s.hp.at[leader].set(0))
        np.testing.assert_array_equal(env.travel_costs(dead), [4, 4, 8, 12])
    step = compiled_method(env, 'step')
    a, _ = step(s, jnp.int32(3))
    b, _ = step(a, jnp.int32(2))
    np.testing.assert_array_equal(b.position, [29, 8])
    assert env.move_cost(a, b.position) == 2 and b.movement_points == 21
    ready = s.replace(mana=jnp.full_like(s.mana, 999))
    begin = compiled_method(env, '_begin_battle')
    guard = begin(ready.replace(enemy=jnp.int32(env.objective_enemy)))
    assert guard.mana[4] == 699 and guard.spell_mods[leader, ARMOR] == 10
    assert jnp.all(guard.spell_mods[6:, DAMAGE] == 1)
    blessed = cast(env, s, 'g000ss0116')
    alone = blessed.replace(hp=jnp.where(env.slots == leader, blessed.hp, 0))
    wolf = begin(alone.replace(enemy=jnp.int32(0)))
    last = wolf.replace(actor=jnp.int32(leader), hp=wolf.hp.at[leader].set(15).at[7].set(1),
                        activation_done=env.slots == leader)
    after = hit(env, last, SHOOT+1)
    assert after.lost and after.done and not after.won and not after.alive[0]


def test_scroll_needs_an_enemy_and_hymn_follows_python_rounding():
    env, s = game('scroll_train')
    rules = env.casting
    def action(key):
        return rules.item_start + next(i for i, row in enumerate(rules.items) if row['key'] == key)

    mask = compiled_method(env, 'action_mask')(s)
    swarm, hymn = action('swarm_scroll'), action('hymn_of_the_clans_scroll')
    assert not mask[swarm] and mask[hymn]
    step = compiled_method(env, 'step')
    invalid, _ = step(s, jnp.int32(swarm))
    np.testing.assert_array_equal(invalid.item_inventory, s.item_inventory)
    casted, _ = step(s, jnp.int32(hymn))
    battle = compiled_method(env, '_begin_battle')(casted.replace(enemy=jnp.int32(0)))
    assert compiled_method(env, '_combat_stats')(battle)[0, INITIATIVE] == round(50 * 1.15) == 57


def test_single_spell_rounding_across_integer_stats():
    rules = NumberGrid(map_config=load_map('scroll_train')).casting
    scale = jax.jit(rules.scaled, static_argnums=2)
    for name, column, cap in (('damage', DAMAGE, 400), ('initiative', INITIATIVE, 100)):
        factors = sorted({row['cast']['multiplier'] for row in rules.rows
                          if row['cast'].get('stat') == name and 'multiplier' in row['cast']})
        assert 1.1 in factors
        values = jnp.arange(cap+1, dtype=jnp.float32)[:, None]
        actual = scale(values, jnp.array(factors, jnp.float32), column)
        expected = [[round(n*f) for f in factors] for n in range(cap+1)]
        np.testing.assert_array_equal(actual, expected)


def test_percentage_equipment_scales_spell_adjusted_stats(small):
    env, s = small
    hero = env._equipment_hero(s)
    ring = env.item_rules.keys.index('ring_of_ages')
    equipped = env._refresh_equipment(s.replace(item_inventory=s.item_inventory.at[0].set(ring)))
    assert equipped.equipped[0] == ring
    for spell, column, expected in (('g000ss0003', DAMAGE, 77), ('g000ss0002', INITIATIVE, 69)):
        buffed = cast(env, equipped, spell)
        battle = compiled_method(env, '_begin_battle')(buffed.replace(enemy=jnp.int32(0)))
        assert compiled_method(env, '_combat_stats')(battle)[hero, column] == expected


def test_orb_of_life_truncates_half_health(small):
    env, s = small
    rules, p = env.battle_item_rules, env.progression
    uid = p.ids['imperial_assassin']
    orb = env.item_rules.keys.index('orb_of_life')
    eq = rules.equip_start + rules.keys.index('orb_of_life')
    s = s.replace(unit_ids=s.unit_ids.at[0].set(uid), hp=s.hp.at[0].set(0),
                  unit_levels=s.unit_levels.at[0].set(p.base_levels[uid]).at[1].set(10),
                  item_inventory=s.item_inventory.at[0].set(orb))
    s = rules.equip(env, s, jnp.int32(eq))
    b = compiled_method(env, '_begin_battle')(s.replace(enemy=jnp.int32(0)))
    b = b.replace(actor=jnp.int32(1), activation_done=env.slots == 1)
    assert env.max_hp(b)[0] == 135 and hit(env, b, rules.use_start).hp[0] == 67


@pytest.mark.parametrize('target', [0, 1])
def test_rage_grants_immediate_turn_without_replacing_wait_or_repeating_self(small, target):
    env, s = small
    rules = env.battle_item_rules
    s = s.replace(unit_levels=s.unit_levels.at[1].set(10))
    eq = jnp.int32(rules.equip_start + rules.keys.index('orb_of_rage'))
    assert compiled_method(env, 'action_mask')(s)[eq]
    b = compiled_method(env, '_begin_battle')(rules.equip(env, s, eq).replace(enemy=jnp.int32(0)))
    # Hero 1 uses the orb. Unit 0 is waiting, and the enemy has an unspent turn.
    b = b.replace(actor=jnp.int32(1), waited=b.waited.at[0].set(1),
                  turn_phase=jnp.full(12, 2, jnp.int32).at[0].set(1).at[1].set(0).at[7].set(0),
                  priority=b.priority.at[0].set(-1.).at[7].set(1000.))
    grant = hit(env, b, rules.use_start+target)
    assert grant.actor == target and grant.bonus_activation and grant.battle_items[0] < 0
    after = hit(env, grant, DEFEND)
    assert after.actor == 7 and not after.bonus_activation
    assert after.turn_phase[0] == 1 and after.priority[0] == -1. and after.turn_phase[1] == 2


def test_city_armor_is_used_without_inventory_magic_or_potion_buffs():
    config = load_map('current')
    for key in ('target_rewards', 'initial_items', 'ruins', 'merchant', 'spell_casting',
                'equipment_requires_skills', 'equipment_auto_equip'):
        config.pop(key, None)
    config['chests'] = [dict(position=[5, 4], potions={'healing': 1})]
    env = NumberGrid(map_config=config)
    s, _ = compiled_method(env, 'reset')(jax.random.PRNGKey(42))
    assert env.territory_enabled and not (env.has_spell_mods or env.items_enabled or env.has_potion_buffs)
    for enemy, armor, damage in ((0, 0, 25), (41, 10, 23), (44, 20, 20)):
        b = compiled_method(env, '_begin_battle')(s.replace(enemy=jnp.int32(enemy), alive=s.alive.at[43].set(False)))
        b = b.replace(actor=jnp.int32(0), activation_done=env.slots == 0)
        assert compiled_method(env, '_combat_stats')(b)[6, ARMOR] == armor
        assert b.hp[6]-hit(env, b, SHOOT).hp[6] == damage
