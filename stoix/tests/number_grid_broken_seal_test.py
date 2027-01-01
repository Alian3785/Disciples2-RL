"""Regression checks for the shared S100 scenario and its JAX campaign events."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from stoix.envs.number_grid import DEFEND, REST, SHOOT, NumberGrid, load_map
from stoix.envs.number_grid_metrics import CAMPAIGN_FIELDS
from stoix.tests.number_grid_fixtures import compiled_method


@pytest.fixture(scope='module')
def seal():
    env = NumberGrid(map_config=load_map('the_broken_seal'))
    state, _ = compiled_method(env, 'reset')(jax.random.PRNGKey(42))
    return env, state


def test_source_and_saved_map(tmp_path):
    path = Path(__file__).resolve().parents[2] / 'maps/the_broken_seal.json'
    source = json.loads(path.read_bytes())
    game = load_map('the_broken_seal')
    assert load_map(path) == game
    saved = tmp_path / 'map.json'
    saved.write_text(json.dumps(game), encoding='utf-8')
    assert load_map(saved) == game
    assert game['opponent_positions'][:-1] == source['opponent_positions']
    assert game['enemy_rosters'][:-1] == source['enemy_rosters']
    assert game['enemy_initial_levels'][:-1] == source['enemy_initial_levels']
    assert game['reference_enemy_ids'][game['objective_enemy']] == 'S100KC0002'
    assert game['enemy_capitals'][0]['guards'] == [0, 46]
    assert [len(game[k]) for k in ('cities', 'ruins', 'chests', 'mines')] == [3, 4, 15, 10]
    assert game['chests'][6]['items'] == {'pestilence_scroll': 1}
    assert game['chests'][8]['items'] == {'summon_i_roc_scroll': 1}
    assert game['ruins'][2]['items'] == {'celerity_scroll': 1}
    assert [spell['price'] for spell in game['spell_shops'][0]['spells']] == [200, 200]


def test_start_and_reserves(seal):
    env, state = seal
    assert state.position.tolist() == [10, 41] and int(state.day) == 1
    assert state.hp[:6].tolist() == [0, 150, 0, 0, 0, 0]
    assert state.garrison_hp[-1].tolist() == [120, 0, 170, 45, 900, 0]
    assert int(state.gold) == 450 and state.mana.tolist() == [25, 0, 0, 0, 0]
    assert int(state.potions[env.potion_rules.keys.index('restoration')]) == 2
    assert int(state.potions[env.potion_rules.keys.index('life')]) == 1
    assert env.max_steps == 3000 and env.progression.max_hero_level == 3
    assert not env.bot.enabled and not env.rods.enabled and not env.leader_hire.enabled
    assert int(state.alive.sum()) == 51 and not state.scenario_spawned[-1]
    assert env.casting.enemy_max_hp(state)[1].tolist() == [0, 310, 0, 65, 0, 115]
    take, step = env.garrisons.take_start, compiled_method(env, 'step')
    mask = compiled_method(env, 'action_mask')
    assert mask(state)[take:take+6].tolist() == [True, False, True, True, False, False]
    for slot in (2, 0):
        state, _ = step(state, jnp.int32(take+slot))
    assert state.hp[:6].tolist() == [120, 150, 170, 0, 0, 0]
    assert state.garrison_hp[-1].tolist() == [0, 0, 0, 45, 900, 0]
    assert not mask(state)[take+3] and state.gold == 450


def test_order_ritual_and_deadline(seal):
    env, state = seal
    step = compiled_method(env, 'step')
    state = state.replace(day=jnp.int32(28))
    for day in range(29, 86):
        state, ts = step(state, jnp.int32(REST))
        assert int(state.day) == day
        assert bool(state.campaign_fired[0]) == (day >= 30)
        if day <= 30:
            assert state.enemy_positions[1].tolist() == [16, 8]
        if day == 38:
            assert state.enemy_positions[1].tolist() == [11, 25]
            assert state.enemy_wounds[1].tolist() == [0, 30, 0, 30, 0, 30]
            assert state.campaign_enabled[-1] and state.hp[1] == 150
        assert bool(state.done) == (day == 85)
    assert ts.last() and state.lost and not state.won


def test_target_victory_in_combat(seal):
    env, start = seal
    goal = env.objective_enemy
    # Capturing all cities or defeating all other stacks cannot win.
    check = compiled_method(env, '_campaign_won')
    assert not check(start.replace(city_owned=jnp.ones_like(start.city_owned),
                                   alive=jnp.arange(start.alive.size) == goal))
    assert check(start.replace(alive=start.alive.at[goal].set(False)))
    # Enter the real combat with a wounded enemy front and deliver the finishing blow.
    wounds = env.casting.enemy_max_hp(start)[goal].at[1].add(-1)
    state = start.replace(position=jnp.array([16, 9], jnp.int32),
                          enemy_wounds=start.enemy_wounds.at[goal].set(wounds))
    step = compiled_method(env, 'step')
    state, ts = step(state, jnp.int32(6))
    assert ts.extras['campaign_events'][CAMPAIGN_FIELDS.index('tracked_enemy_battles')] == 1
    for _ in range(20):
        if state.done:
            break
        assert state.in_battle and int(state.enemy) == goal
        mask = ts.extras['action_mask']
        action = next(i for i in range(SHOOT, DEFEND+1) if mask[i])
        state, ts = step(state, jnp.int32(action))
    assert ts.last() and state.won and not state.lost and not state.alive[goal]


def test_traps_and_summon_expiration(seal):
    env, start = seal
    process = jax.jit(env.campaign_events.process)
    def enter(state, position):
        return process(state.replace(position=jnp.array(position, jnp.int32), origin=start.position), False)

    snow = enter(start, [28, 17])
    assert snow.hp[1] == 135 and not snow.campaign_enabled[2]
    assert not enter(snow, [28, 24]).alive[-1]
    reopened = process(snow.replace(day=jnp.int32(30)), True)
    assert reopened.campaign_enabled[2] and enter(reopened, [28, 17]).hp[1] == 135
    summoned = enter(reopened, [28, 24])
    assert summoned.alive[-1] and summoned.scenario_spawned[-1]
    assert summoned.enemy_positions[-1].tolist() != [28, 24]
    expired, ts = compiled_method(env, 'step')(summoned, jnp.int32(REST))
    assert not expired.alive[-1] and not expired.scenario_spawned[-1]
    assert ts.extras['campaign_events'][CAMPAIGN_FIELDS.index('enemy_squads_defeated')] == 0
    ambush = enter(start, [39, 37])
    assert int(jnp.max(jnp.abs(ambush.enemy_positions[39]-ambush.position))) == 1
    assert int(ambush.alive.sum()) == 51
    dead = start.replace(alive=start.alive.at[39].set(False))
    assert not enter(dead, [39, 37]).alive[39]
