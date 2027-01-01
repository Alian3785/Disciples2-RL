"""JAX campaign view of the shared S100 map export. No CUDA runtime or AI required."""

from stoix.envs.number_grid_combat import UNITS
from stoix.envs.number_grid_garrisons import GUARDIAN_SLOT
from stoix.envs.number_grid_spell_items import SPELL_ITEMS
from stoix.envs.number_grid_spells import SPELL_BY_ID


def _events(source, gymner, valkyrie):
    """Compile the mission orders, two linked traps, ambush and ritual into JAX events."""
    events = source['events']
    locations = source['locations']
    ids = source['reference_enemy_ids']
    codes = ('04', '07', '08', '0c', '13', '16')

    def army(code):
        return ids.index(events[code]['stacks'][0])

    def zone(code):
        return locations[events[code]['locations'][0]]

    def alive(code):
        return dict(kind='STACK_ALIVE', enemy=army(code), alive=True)

    def toggle(code, enabled):
        return [dict(kind='ENABLE_EVENT', event=codes.index(target[-2:]), enable=enabled)
                for target in events[code]['affects']]

    def event(code, name, conditions, effects):
        return dict(id='S100EV00'+code, name=name, enabled=events[code]['enabled'], once=True,
                    chance=100, conditions=conditions, effects=effects)

    march = locations[events['04']['destination']]['position']
    return dict(
        armies=[dict(enemy=gymner, moves=source['armies'][gymner]['move']),
                dict(enemy=valkyrie, moves=1)],
        events=[
            event('04', 'Поход Гимнера к печати',
                  [dict(kind='FREQUENCY', days=events['04']['day']), alive('04')],
                  [dict(kind='CHANGE_ORDER', enemy=gymner, target=march), *toggle('04', True)]),
            event('07', 'Буран', [dict(kind='HERO_IN_ZONE', **zone('07')), alive('07')],
                  [dict(kind='CAST_SPELL', spell=events['07']['spell'].lower()), *toggle('07', False)]),
            event('08', 'Призыв Валькирии', [dict(kind='HERO_IN_ZONE', **zone('08')), alive('08')],
                  [dict(kind='CREATE_STACK', enemy=valkyrie, **zone('08'), until_rest=True),
                   *toggle('08', False)]),
            event('0c', 'Ритуал у печати', [dict(kind='STACK_IN_ZONE', enemy=gymner, **zone('0c'))],
                  [dict(kind='CAST_SPELL', spell=events['0c']['spell'].lower(), enemy=gymner),
                   *toggle('0c', True)]),
            event('13', 'Южная засада', [dict(kind='HERO_IN_ZONE', **zone('13')), alive('13')],
                  [dict(kind='MOVE_STACK', enemy=army('13'), **zone('13'))]),
            event('16', 'Завершение ритуала',
                  [dict(kind='DAY_AT_LEAST', day=events['16']['day']), alive('04')],
                  [dict(kind='LOSE')]),
        ])


def broken_seal(source):
    """Adapt only fields with a JAX interpretation. The source remains reusable by CUDA."""
    ids = source['reference_enemy_ids']
    gymner = ids.index('S100KC0002')
    valkyrie = len(ids)
    summon = SPELL_BY_ID[source['events']['08']['spell'].lower()]['cast']['unit']
    stacks = source['enemy_rosters'] + [[None, summon, None, None, None, None]]
    spawn = source['locations'][source['events']['08']['locations'][0]]['position']
    capitals = [dict(site, guards=[i for i, p in enumerate(source['opponent_positions'])
                                   if p == site['position']]) for site in source['enemy_capitals']]
    # A JAX guardian always occupies the centre of the back row. The three
    # movable reserves keep their original cells and are not in the field party.
    reserve = source['garrison']
    guardian = reserve['roster'].index(source['capital_defender']['unit'])
    if guardian != GUARDIAN_SLOT and reserve['roster'][GUARDIAN_SLOT] is not None:
        raise ValueError('Occupied rear centre in S100 capital')
    reserves = [dict(slot=i, unit=key, level=reserve['levels'][i], hp=reserve['hp'][i])
                for i, key in enumerate(reserve['roster']) if key and i != guardian]

    scrolls = {item['spell']: item['key'] for item in SPELL_ITEMS if item['category'] == 'scroll'}

    def loot(site):
        items = dict(site['items'])
        for spell in site['scrolls']:
            key = scrolls[spell]
            items[key] = items.get(key, 0) + 1
        return {**{k: v for k, v in site.items() if k != 'scrolls'}, 'items': items}

    keys = ('size', 'scenario_id', 'faction', 'lord_type', 'max_steps', 'max_hero_level',
            'max_building_level', 'max_spell_level', 'max_city_level', 'starting_gold', 'starting_mana',
            'capital_position', 'capital_footprint', 'capital_defender', 'hero_roster',
            'hero_initial_levels', 'hero_initial_hp', 'initial_potions', 'starting_land', 'foreign_land',
            'land_blocked', 'obstacles', 'terrain', 'mines')
    return dict(
        **{key: source[key] for key in keys},
        name='NumberGrid-50x50-the_broken_seal', display_name='Разбитая печать',
        reference_source='S100SC0000, maps/the_broken_seal.json', source_sha256=source['source_sha256'],
        agent_position=source['capital_position'], agent_number=1, map_seed=42, mask_walls=True,
        reward_profile='python_reference', step_cost=0., exploration_bonus=.08, building_reward=0.,
        rest_penalty_per_point=.001, battle_mode=True, battle_max_rounds=75, battle_automatic_turn_limit=16,
        battle_observation_version=45, combat_rules_version=2, battle_items=True, hero_skills=True,
        unit_progression=True, capital_services=True, equipment_auto_equip='price', equipment_requires_skills=True,
        faction_recruitment=True, territory=True, spell_research=True, spell_casting=True, unit_swaps=True,
        hero_units=1, hero_hp=max(source['hero_initial_hp']), hero_combat_stats=[{}], hero_leadership_capacity=3,
        initial_capital_reserves=reserves, initial_items=source['capital']['items'], starting_built_buildings=[],
        blocked_buildings=[], starting_hero_abilities=[], allow_water_objects=True,
        campaign_objective='target_enemy', objective_enemy=gymner, tracked_enemy=gymner,
        objective_label='Победить Гимнера Хранителя Облаков',
        cities=[dict(loot(c), objective=False) for c in source['cities']], enemy_capitals=capitals,
        enemy_territory_sources=[dict(position=c['position'], footprint=c['footprint']) for c in capitals],
        chests=[loot(c) for c in source['chests']], ruins=[loot(r) for r in source['ruins']],
        merchants=[loot(m) for m in source['merchants']],
        spell_shops=[dict(shop, spells=[dict(spell=p['spell'], stock=1, price=p['gold'])
                                       for p in shop['spells']]) for shop in source['spell_shops']],
        opponent_positions=source['opponent_positions'] + [spawn], opponent_numbers=[1]*len(stacks),
        reference_enemy_ids=ids + ['S100EV0008'], enemy_rosters=stacks,
        enemy_combat_stats=source['enemy_combat_stats'] + [[{}]],
        enemy_initial_levels=source['enemy_initial_levels'] + [[0, UNITS[summon]['level'], 0, 0, 0, 0]],
        enemy_units=[sum(key is not None for key in row) for row in stacks],
        enemy_hp=[max(UNITS[key]['max_hp'] for key in row if key) for row in stacks],
        scheduled_enemies=[], scenario_event_enemies=[valkyrie], campaign_events=_events(source, gymner, valkyrie))
