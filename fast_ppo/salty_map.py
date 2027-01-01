"""S103 for CUDA March. Compile the existing campaign JSON, without importing JAX.

Enemy indices deliberately stay identical to the reference, including guards
which share a tile. The only change to the starting formation is the empty
third column. Terrain and event coordinates are already in [y, x] order.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import march_equipment as gear
import march_land as land
import march_roster as roster
import march_skills as skills
import march_terrain as paths
import campaign_map as campaign
from campaign_map import number
from march_map import (POTIONS, TONICS, WARES, COSTS, POTION_BY_KEY, potion_factors,
                       tonic_mask, pack, terrain, GAME, _data, MAX_HOUSES)

MAP = "the_salty_dungeon"
SOURCE = Path(__file__).resolve().parents[1] / "maps" / (MAP + ".json")
raw = SOURCE.read_bytes()
SOURCE_HASH = hashlib.sha256(raw).hexdigest()
SCENARIO = json.loads(raw)
MAP_NAMES = {MAP: SCENARIO["display_name"]}
FACTION, TERRAIN = SCENARIO["faction"], "mixed"
WIDTH = HEIGHT = SCENARIO["size"]
N = WIDTH * HEIGHT
HOME = tuple(SCENARIO["capital_position"])
MOVES = tuple((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x)
APPROACH = ((1, 3), (2, 3), (3, 1), (3, 2), (3, 3))
MAX_HERO = SCENARIO["max_hero_level"]
MAX_BUILD = SCENARIO["max_building_level"]
VETERAN_LEVEL = 3
CAPITAL = frozenset(map(tuple, SCENARIO["capital_footprint"]))
HOSTILE = SCENARIO["enemy_capitals"][0]
EMPIRE = frozenset(map(tuple, HOSTILE["footprint"]))
EMPIRE_ARMOR = 50
# The common combat engine takes the guardian index and ID under these names.
MIZRAEL = HOSTILE["guard"]
GUARDIAN_KEY = "g000uu3002"
DEFENDER = SCENARIO["capital_defender"]["unit"]
IDS = tuple(SCENARIO["reference_enemy_ids"])
PLACES = tuple(map(tuple, SCENARIO["opponent_positions"]))
SQUADS = tuple(map(tuple, SCENARIO["enemy_rosters"]))
CAMPS = tuple((*p, q) for p, q in zip(PLACES, SQUADS, strict=True))
DRAGONS = SCENARIO["tracked_enemy"]
MASTER = DRAGONS + 1
PRISONER = IDS.index("S103KC002C")
RUINS = tuple(SCENARIO["ruins"])
RUIN_GATE = tuple(tuple(r["entrance"]) for r in RUINS)
RUIN_FIRST = IDS.index(RUINS[0]["source_id"])
KEY_RUIN = next(i for i, r in enumerate(RUINS) if r["items"].get(SCENARIO["objective_item"]))
KEY_GUARD = RUIN_FIRST + KEY_RUIN
GATE = tuple(SCENARIO["objective_position"])
MINES = tuple(SCENARIO["mines"])
MARKETS = tuple(SCENARIO["merchants"])
SHOPS = (*MARKETS, *SCENARIO["spell_shops"])
CHESTS = tuple(tuple(c["position"]) for c in SCENARIO["chests"])
EVENTS = tuple(SCENARIO["scenario_events"])
ORDERS = tuple(SCENARIO["scenario_order_armies"])
MOBILE = tuple(e["enemy"] for e in ORDERS)
SIEGE = tuple(a["enemy"] for e in EVENTS for a in e["effects"] if a.get("order") == 6)
AMBUSH = next(a["enemy"] for e in EVENTS for a in e["effects"] if a["kind"] == "BATTLE")


class City(NamedTuple):
    gate: tuple
    level: int
    name: str


CITIES = tuple(City(tuple(c["position"]), c["level"], c["name"]) for c in SCENARIO["cities"])
FORTS = (*[c.gate for c in CITIES], tuple(HOSTILE["position"]))
GUARDS = tuple(tuple(i for i, p in enumerate(PLACES) if p == f) for f in FORTS)
FORT = tuple(FORTS.index(p) if p in FORTS else -1 for p in PLACES)
ACADEMY = roster.Academy(FACTION, SCENARIO["lord_type"], "duke")
ACADEMY.skills.initial |= skills.bit("pathfinding") | skills.bit("leadership")
TRANSITIONS = ACADEMY.transitions
START_KEYS = tuple(k if i != 2 else None for i,k in enumerate(SCENARIO["hero_roster"]))
LEVELS = tuple(v if k else 0 for k,v in zip(START_KEYS, SCENARIO["hero_initial_levels"], strict=True))
HP = tuple(v if k else 0 for k,v in zip(START_KEYS, SCENARIO["hero_initial_hp"], strict=True))


def cell(pos):
    return int(pos[0]) * WIDTH + int(pos[1])


UNITS, ID, ENEMIES, NEXT_RANK, LOWER, _ = campaign.units(SCENARIO)
NUM = {number(k): i for k, i in ID.items()}
TRAINING_PRICES = tuple(v.price for v in UNITS)
ACADEMY.line.extend([0] * (len(UNITS)-len(ACADEMY.line)))
SUMMONS = {n: tuple(ID[k] for k in _data[key]["summon_pool"])
           for n,key in GAME.items() if n in NUM and _data[key]["attack_class"] == 17}
START_IDS = tuple((roster.LEVELS[number(k), l] if l != _data[k]["level"] else ID[k]) if k else 0
                  for k,l in zip(START_KEYS, LEVELS, strict=True))
START_GOLD = SCENARIO["starting_gold"]
START_MANA = tuple(SCENARIO["starting_mana"].get(k, 0) for k in land.MANA_KINDS)
INITIAL = tuple(SCENARIO["initial_potions"].get(k, 0) for k in POTIONS)
LOOT = tuple(tuple(c["potions"].get(k, 0) for k in POTIONS) for c in SCENARIO["chests"])
STOCK = tuple(sum(s["potions"].get(k, 0) for s in MARKETS) for k in WARES)


def city_prices():
    return land.CITY_COST


def start_metadata():
    meta = ACADEMY.skills.metadata()
    meta["last_level"] = MAX_HERO
    meta["choices"] = [s for s in meta["choices"] if s["level"] <= MAX_HERO]
    return dict(name=UNITS[START_IDS[1]].name, choice="duke", key="duke", game_id=_data["duke"]["game_id"],
                slot=1, level=LEVELS[1], hp=HP[1], movement=ACADEMY.movement, flying=ACADEMY.flying,
                at_yx=HOME, formation=START_KEYS, levels=LEVELS, health=HP, gold=START_GOLD, mana=START_MANA,
                skills=meta, garrison=dict(name=UNITS[ID[DEFENDER]].name, key=DEFENDER, slot=4,
                                          hp=UNITS[ID[DEFENDER]].hp, armor_bonus=50))


def target_metadata():
    return dict(item=SCENARIO["objective_item"], ruin=RUINS[KEY_RUIN]["name"], entrance_yx=RUIN_GATE[KEY_RUIN],
                position_yx=GATE, radius=SCENARIO["objective_radius"], tracked_enemy=IDS[DRAGONS],
                description=SCENARIO["objective_label"], source_sha256=SOURCE_HASH)


def terrain_metadata():
    return dict(size=WIDTH, terrain={k:len(v) for k,v in SCENARIO["terrain"].items()},
                enemies=len(SQUADS), cities=len(CITIES), ruins=len(RUINS), merchants=len(MARKETS),
                towers=len(SHOPS)-len(MARKETS), chests=len(CHESTS))


def territory_metadata():
    return {k:SCENARIO[k] for k in ("starting_land","foreign_land","mines","cities","enemy_capitals")}


def in_area(point, center, radius):
    return max(abs(a-b) for a,b in zip(point,center)) <= radius



# Only active item sources consume a kit bit. The quest item has its own flag
# (never sold or worn). Scrolls and staves have no action in March.
QUEST_ITEM = SCENARIO["objective_item"]
SITES = (*SCENARIO["chests"], *RUINS, *MARKETS)
ALL_LOOT = tuple(tuple(d["potions"].get(k, 0) for k in POTIONS)
                 for d in (*SCENARIO["chests"], *RUINS))
SOURCES = []
TOKENS = []
for site in SITES:
    contents = {k:n for k,n in site["items"].items() if k != QUEST_ITEM and k in gear.ITEMS}
    TOKENS.append(len(SOURCES) if contents else -1)
    if contents:
        SOURCES.append(contents)
if len(SOURCES)>16:
    raise ValueError("Too many S103 item sources")
TOWER = SCENARIO["spell_shops"][0]["spells"]
SPELLS = tuple(e["spell"] for e in TOWER)
MARKET_GOODS = tuple(tuple((POTIONS.index(k), s["prices"][k], n) for k,n in s["potions"].items())
                     for s in MARKETS)
MINERAL = tuple(tuple(m["position"]) for m in MINES)
BARRIERS = (frozenset(map(tuple,SCENARIO["obstacles"])) | frozenset(MINERAL)
            | {(s["position"][0]+i, s["position"][1]+j) for s in (*RUINS,*SHOPS)
               for i in range(3) for j in range(3)})
LAND_START = len(SCENARIO["starting_land"])
FOREIGN_START = len(SCENARIO["foreign_land"])


def walkable(y,x):
    return 0<y<HEIGHT-1 and 0<x<WIDTH-1 and (y,x) not in BARRIERS


def approaches(s):
    y,x=s["position"]
    gate = s.get("entrance",[y+2,x+2])
    if gate == [y+2,x+2]:
        points = ((y+i,x+j) for i,j in APPROACH)
    else:
        points = ((y+3,gate[1]+j) for j in (-1,0,1))
    return tuple(p for p in points if walkable(*p))


def region(center,radius):
    return tuple((y,x) for y in range(center[0]-radius,center[0]+radius+1)
                 for x in range(center[1]-radius,center[1]+radius+1) if walkable(y,x))


def site_owner(army):
    return next((j for j,(k,s) in enumerate(army) if _data[UNITS[k].key]["hero"]),-1)


def mover_profile(i):
    army = ENEMIES[i]
    hero = site_owner(army)
    return 0 if hero!=-1 and _data[UNITS[army[hero][0]].key]["game_id"] in roster.FLYING_HERO_IDS else 1


def mask(indices):
    return sum(1<<j for j in indices)


def movers(es):
    return mask(MOBILE.index(e) for e in es)


def event_rows():
    for event in EVENTS:
        condition, = event["conditions"]
        if condition["kind"] not in ("FREQUENCY","LOCATION","KILL_STACK"):
            raise ValueError(f"Unknown S103 condition {condition}")
        actors,forced = [],[]
        for eff in event["effects"]:
            if eff["kind"]=="BATTLE":
                forced.append(eff["enemy"])
            elif eff["kind"]=="CHANGE_ORDER" and eff["order"] in (4,6):
                actors.append(eff["enemy"])
            else:
                raise ValueError(f"Unknown S103 effect {eff}")
        yield (condition.get("day",0),condition.get("enemy",-1),movers(actors),movers(forced))


@lru_cache(maxsize=1)
def geography():
    return campaign.geography(SCENARIO, SHOPS, finish=region(GATE,SCENARIO["objective_radius"]), triggers=EVENTS)


@lru_cache(maxsize=1)
def territory():
    return campaign.territory(SCENARIO)


def buffers():
    return dict(**geography(), **territory())


def equipment_metadata(obj):
    return dict(require_skills=True, items=obj.keys, sources=obj.sources, chests=len(CHESTS),
                merchant_stock=MARKET_GOODS, tower=TOWER,
                excluded=sorted({k for d in SITES for k in d["items"] if k not in gear.ITEMS}))


def scenario_config():
    return dict(source=MAP,sha256=SOURCE_HASH,events=list(EVENTS),armies=list(ORDERS))



COUNTERS = (
    "salt_start","key_acquired","key_battles","key_days","dragon_beaten","dragon_days","hired_places",
    "return_distance","outbound_distance","duke_at_gate","finish_no_key","won_days","key_delivered",
    "capital_wave","siege_arrivals","siege_kills","siege_cleared","party_defenses","party_defense_wins",
    "garrison_battles","garrison_decisions","garrison_wins","capital_losses","guardian_hp",
    "guardian_dead","reserve_hires","reserve_revivals","reserve_heals","reserve_transfers",
    "town_captures","town_upgrades","ruins_cleared","bags_opened","enemy_capital",
    "ambush_fights","pursuit_fights","army_steps","siege_steps","order6_starts","party_battle_xp",
    "zone_stops","blocked_zones","route_steps","tower_visits","tower_buys","talisman_bought",
    "day_limit","gold_start","gold_income","gold_ruins","party_promotions","key_loss","lost_to_dragon",
    "lost_to_ymir","capital_retained","held_without_duke","defender_damage","first_siege_day",
    "loss_day","approach_key","reached_dragon","chest_episodes","city_episodes",
    *(f"trigger_{i}" for i in range(len(EVENTS))),
    *(f"goal_{i}" for i in range(9)),
    *(f"defeat_{i}" for i in range(len(ENEMIES))),
    *(f"loss_{i}" for i in range(len(ENEMIES))),
)


def constants():
    return dict(SALT_SIZE=WIDTH,SALT_KEY=KEY_GUARD,SALT_PRISONER=PRISONER,
                SALT_GUARD=ID[DEFENDER],SALT_SLOT=4,SALT_GOLD=START_GOLD,
                SALT_START_LEVEL=LEVELS[1],SALT_KEY_REWARD=int(SCENARIO["item_pickup_rewards"][QUEST_ITEM]),
                SALT_DRAGON_REWARD=int(SCENARIO["tracked_enemy_defeat_reward"]),
                SALT_WIN_REWARD=int(SCENARIO["objective_position_reward"]),
                SALT_MOVERS=len(MOBILE),SALT_EVENTS=len(EVENTS),SALT_SIEGE=movers(SIEGE),
                SALT_AMBUSH=AMBUSH,SALT_RUINS=len(RUINS),SALT_SHOPS=len(SHOPS),
                SALT_MINES=len(MINES),SALT_GATE=len(RUINS)+len(SHOPS),SALT_TALISMAN=TOKENS[-1],
                SALT_TALISMAN_COST=MARKETS[-1]["prices"]["talisman_of_icefall"],
                SALT_BUILD=mask(i for i,b in enumerate(ACADEMY.buildings) if b["level"]<=MAX_BUILD),
                START_MINES=mask(i for i,p in enumerate(MINERAL) if territory()["salt_owner"][cell(p)]==1),
                START_FOREIGN_LAND=FOREIGN_START,START_LAND=LAND_START,START_BAGS=0,START_STOCK=0)


def tables(lut,book):
    lut("region_end",[len(PLACES)])
    lut("salt_start",START_IDS)
    lut("salt_hp",HP)
    lut("salt_mana",START_MANA)
    lut("salt_origin",map(cell,PLACES))
    lut("salt_fort_of",FORT)
    own = _data["duke"]["game_data"].get("SUBRACE")
    lut("salt_kin",(own not in (None,"0","5") and all(_data[k]["game_data"].get("SUBRACE")==own
                    for k in row if k) for row in SQUADS))
    lut("salt_armor",(0 if i<0 else EMPIRE_ARMOR if i==len(CITIES) else land.CITY_BONUS[CITIES[i].level]
                      for i in FORT))
    lut("fear_protected",(f>=0 or g>=RUIN_FIRST for g,f in enumerate(FORT)))
    lut("salt_mover",MOBILE)
    lut("salt_mobile_index",(MOBILE.index(i) if i in MOBILE else -1 for i in range(len(PLACES))))
    lut("salt_hero_index",(site_owner(ENEMIES[i]) for i in MOBILE))
    lut("salt_profile",map(mover_profile,MOBILE))
    lut("salt_points",(v["moves"] for v in ORDERS))
    lut("salt_effect",(v for row in event_rows() for v in row))
    lut("salt_mine_group",(mask(i for i,m in enumerate(MINES) if m["kind"]==k) for k in land.RESOURCE_KINDS))
    lut("salt_chest",map(cell,CHESTS))
    for j in range(2):
        lut(f"salt_chest_guard{j}",((c.get("guards",[])+[-1,-1])[j] for c in SCENARIO["chests"]))
    lut("salt_source",TOKENS)
    lut("salt_bottles",(n for row in ALL_LOOT for n in row),"unsigned char")
    lut("ruin_gold",(r["gold"] for r in RUINS))
    lut("salt_goods",(item for shop in MARKET_GOODS for item,price,n in shop))
    lut("salt_price",(price for shop in MARKET_GOODS for item,price,n in shop))
    lut("salt_stock",[pack([n for shop in MARKET_GOODS for item,price,n in shop],4)],"unsigned int")
    ids = [row["id"] for row in book.rows]
    lut("yolan_id",map(ids.index,SPELLS))
    lut("yolan_price",(r["price"] for r in TOWER))
    return f"#define SALTY_DUNGEON 1\nconstexpr int YOLAN_MASK={book.trade};\n"


inputs = campaign.route_inputs


def metrics(a,n,book):
    learned={s.key:a["learned_"+s.key] for s in skills.SKILLS}
    if not (a["skill_picks"]==sum(learned.values()) and max(learned.values())<=n and
            a["skill_picks"]+a["skill_pending"]==a["hero_levels"]-LEVELS[1]*n and
            a["hero_levels"]<=MAX_HERO*n):
        raise RuntimeError("The Duke's levels and skill choices disagree")
    if not (a["gold_start"]+a["gold_income"]+a["gold_ruins"]+a["gear_sale"]==
            a["final_gold"]+a["spent"]+a["gold_overflow"] and
            a["walks"]==sum(a["walk_"+k] for k in terrain.KINDS) and not a["gear_failures"]):
        raise RuntimeError("S103 gold, travel or inventory accounting failed")
    if not (a["salt_start"]==n and a["key_delivered"]==a["wins"]<=a["key_acquired"]<=n
            and a["key_acquired"]==a[f"defeat_{KEY_GUARD}"]
            and a["dragon_beaten"]==a[f"defeat_{DRAGONS}"]<=n
            and a["defeated"]==sum(a[f"defeat_{i}"] for i in range(len(ENEMIES)))
            and a["capital_losses"]<=a["lost"]
            and a["garrison_wins"]<=a["garrison_battles"]<=a["siege_arrivals"]
            and a["party_defense_wins"]<=a["party_defenses"]
            and a["hired_places"]<=min(3*n,2*a["hires"])
            and a["party_battle_xp"]<=a["xp"] and a["party_promotions"]<=a["upgrades"]
            and a["map"]+a["battle"]<=n*SCENARIO["max_steps"]
            and a["order6_starts"]==len(SIEGE)*n and a["illegal_service"]==0):
        raise RuntimeError(f"Inconsistent S103 counters: {a}")
    return dict(key_rate=a["key_acquired"]/n,beat_dragon=a["dragon_beaten"]/n,
                key_attempt_rate=a["approach_key"]/n,dragon_contact_rate=a["reached_dragon"]/n,
                wins_with_key=a["wins"]/max(1,a["key_acquired"]),
                days_to_win=a["won_days"]/max(1,a["wins"]),days_to_key=a["key_days"]/max(1,a["key_acquired"]),
                siege_rate=a["capital_wave"]/n,defenses=a["garrison_battles"]/n,
                garrison_win_rate=a["garrison_wins"]/max(1,a["garrison_battles"]),
                capital_loss_rate=a["capital_losses"]/n,hero_level=a["hero_levels"]/n,
                skills=dict(picks=a["skill_picks"]/n,pending=a["skill_pending"]/n,
                            learned={k:v/n for k,v in learned.items()},master_xp=a["master_xp"]/n,
                            critical_damage=a["skill_critical_damage"]/n,ward_blocks=a["skill_ward_blocks"]/n,
                            healing=a["skill_healing"]/n,revealed=a["skill_reveals"]/n,thief_blocks=a["skill_thief_blocks"]/n),
                upgrades=a["upgrades"]/n,houses=a["houses"]/n,
                hires=a["hires"]/n,hire_expansion=a["hired_places"]/n,
                party_xp=a["party_battle_xp"]/n,party_promotions=a["party_promotions"]/n,
                ruins=a["ruins_cleared"]/n,cities=a["town_captures"]/n,
                chests=a["bags_opened"]/n,army_movement=a["army_steps"]/n,
                events=dict(triggers={e["id"]:a[f"trigger_{i}"]/n for i,e in enumerate(EVENTS)}),
                travel=dict(tiles={k:a["walk_"+k]/n for k in terrain.KINDS},flight=a["walk_flying"]/n,
                            spent=a["walk_mp"]/n,level_gain=a["rank_mp"]/n),
                territory=dict(tiles=a["land_tiles"]/n,foreign_tiles=a["foreign_tiles"]/n,
                               gold=a["final_gold"]/n,mine_gold=a["mine_gold"]/n,
                               owned={k:a["owned_"+k]/n for k in land.RESOURCE_KINDS},
                               mana={k:a["mana_"+k]/n for k in land.MANA_KINDS}),
                settlements=dict(temple_rate=a["temple_built"]/n,upgrades=a["town_upgrades"]/n,
                                 upgrade_gold=a["town_cost"]/n,heal=a["temple_heal"]/n,revive=a["temple_revive"]/n),
                sales=dict(count=a["sale_count"]/n,gold=a["sale_gold"]/n),
                equipment=dict(found=a["gear_found"]/n,auto_equips=a["gear_equips"]/n,
                               orbs=a["gear_orbs"]/n,talismans=a["gear_talisman"]/n),
                enemy_ai=dict(attacks=a["ai_attacks"]/n,defends=a["ai_guards"]/n,copies=a["ai_copies"]/n),
                fear=dict(routes=a["fear_routes"]/n,escapes=a["fear_escapes"]/n,protected_stuns=a["fear_stuns"]/n,
                          party_routes=a["fear_party"]/n,party_escapes=a["fear_party_exits"]/n),
                magic=book.metrics(a,n))
