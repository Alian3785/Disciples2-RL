"""S143, Дикие горы. Compile the full Legions-side JSON into CUDA tables.

The host does not play moves. It compiles immutable data, including reachable
spawn candidates, original event conditions and the masked PPO menus.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import campaign_map as campaign
from campaign_map import MOVES, number
import march_equipment as gear
import march_land as land
import march_magic
import march_roster as roster
import march_skills as skills
import march_terrain as paths
from march_map import (POTIONS, TONICS, WARES, COSTS, POTION_BY_KEY, potion_factors,
                       pack, terrain, GAME, _data, MAX_HOUSES)

MAP = "wild_mountains"
SOURCE = Path(__file__).resolve().parents[1] / "maps" / (MAP + ".json")
raw = SOURCE.read_bytes()
SOURCE_HASH = hashlib.sha256(raw).hexdigest()
SCENARIO = json.loads(raw)
MAP_NAMES = {MAP: SCENARIO["display_name"]}
FACTION, TERRAIN = SCENARIO["faction"], "mixed"
WIDTH = HEIGHT = SCENARIO["size"]
N = WIDTH * HEIGHT
HOME = tuple(SCENARIO["capital_position"])
MAX_HERO = SCENARIO["max_hero_level"]
MAX_BUILD = SCENARIO["max_building_level"]
VETERAN_LEVEL = 3
HOSTILE = SCENARIO["enemy_capitals"][0]
EMPIRE_ARMOR = 50
MIZRAEL = HOSTILE["guard"]
GUARDIAN_KEY = "g000uu3004"
DEFENDER = SCENARIO["capital_defender"]["unit"]
IDS = tuple(SCENARIO["reference_enemy_ids"])
PLACES = tuple(map(tuple,SCENARIO["opponent_positions"]))
SQUADS = tuple(map(tuple,SCENARIO["enemy_rosters"]))
CAMPS = tuple((*p, q) for p,q in zip(PLACES,SQUADS,strict=True))
RUINS = tuple(SCENARIO["ruins"])
RUIN_GATE = tuple(tuple(r["entrance"]) for r in RUINS)
RUIN_FIRST = IDS.index(RUINS[0]["source_id"])
DORMANT = tuple(SCENARIO["scenario_event_enemies"])
MINES = tuple(SCENARIO["mines"])
MARKETS = tuple(SCENARIO["merchants"])
TOWERS = tuple(SCENARIO["spell_shops"])
SHOPS = (*MARKETS, *TOWERS, *SCENARIO["mercenaries"], *SCENARIO["trainers"])
CHESTS = tuple(tuple(c["position"]) for c in SCENARIO["chests"])
EVENTS = tuple(SCENARIO["campaign_events"]["events"])
ORDERS = tuple(SCENARIO["campaign_events"]["armies"])
MOBILE = tuple(e["enemy"] for e in ORDERS)
# First entry with a living Duke. Values are in the same units as the
# 16 points for a first city and 120 for capturing Shornhelm, before scaling.
APPROACH = ((21, 4), (20, 6), (15, 9), (10, 12), (5, 16))
# Completed days without a neutral victory. Units are pre-scale PPO points.
NEUTRAL_GRACE = 5
NEUTRAL_DAILY_CAP = 3
# The original city/ruin guards belong to the neutrals. Exclude both
# defenders of Sentinel and all event slots, even before a wave gets orders.
NEUTRAL_IDS = frozenset(range(DORMANT[0])).difference(HOSTILE["guards"])
RODS, THIEF = SCENARIO["rod_planter"], SCENARIO["thief_poison"]
WIN, = [i for i,e in enumerate(EVENTS) if any(a["kind"]=="WIN" for a in e["effects"])]
OBJECTIVE, ALLEMON, GUMTIK = (c["city"] if "city" in c else c["enemy"]
                              for c in EVENTS[WIN]["conditions"])
# S143 has no fixed dragon gate. The generic combat counters must not
# mistake an unrelated stack for that mission's boss.
DRAGONS = MASTER = len(CAMPS)


class City(NamedTuple):
    gate: tuple
    level: int
    name: str


CITIES = tuple(City(tuple(c["position"]), c["level"], c["name"]) for c in SCENARIO["cities"])
FORTS = (*[c.gate for c in CITIES], tuple(HOSTILE["position"]))
GUARDS = tuple(tuple(i for i,p in enumerate(PLACES[:RUIN_FIRST]) if p==f) for f in FORTS)
FORT = tuple(FORTS.index(p) if p in FORTS and i<RUIN_FIRST else -1 for i,p in enumerate(PLACES))
ACADEMY = roster.Academy(FACTION,SCENARIO["lord_type"],"duke")
TRANSITIONS = ACADEMY.transitions
START_KEYS = tuple(SCENARIO["hero_roster"])
LEVELS = tuple(SCENARIO["hero_initial_levels"])
HP = tuple(SCENARIO["hero_initial_hp"])
MERCENARIES = tuple(s["unit"] for s in SHOPS[4]["roster"])
UNITS, ID, ENEMIES, NEXT_RANK, LOWER, WARD_OVERRIDES = campaign.units(
    SCENARIO, overrides=True, mercenaries=MERCENARIES)
NUM = {number(k): i for k,i in ID.items()}
TRAINING_PRICES = tuple(v.price for v in UNITS)
ACADEMY.line.extend([0]*(len(UNITS)-len(ACADEMY.line)))
SUMMONS = {n: tuple(ID[k] for k in _data[key]["summon_pool"])
           for n,key in GAME.items() if n in NUM and _data[key]["attack_class"] == 17}
START_IDS = tuple(ID[k] if k else 0 for k in START_KEYS)
START_GOLD = SCENARIO["starting_gold"]
START_MANA = tuple(SCENARIO["starting_mana"].get(k,0) for k in land.MANA_KINDS)
INITIAL = tuple(SCENARIO["initial_potions"].get(k,0) for k in POTIONS)
LOOT = tuple(tuple(d["potions"].get(k,0) for k in POTIONS) for d in SCENARIO["chests"])
STOCK = tuple(sum(s["potions"].get(k,0) for s in MARKETS) for k in WARES)
SITES = (*SCENARIO["chests"], *RUINS, *SCENARIO["cities"], *MARKETS)
ALL_LOOT = tuple(tuple(d["potions"].get(k,0) for k in POTIONS) for d in SITES)
SOURCES, TOKENS = [], []
for site in SITES:
    contents = {k:n for k,n in site["items"].items() if k in gear.ITEMS}
    TOKENS.append(len(SOURCES) if contents else -1)
    if contents:
        SOURCES.append(contents)
SPELLS = tuple(e["spell"] for t in TOWERS for e in t["spells"])
MARKET_GOODS = tuple(tuple((POTIONS.index(k), s["prices"][k], n) for k,n in s["potions"].items())
                     for s in MARKETS)
for j,key in enumerate(POTIONS):
    total=INITIAL[j]+sum(row[j] for row in ALL_LOOT)+sum(d["potions"].get(key,0) for d in MARKETS)
    if total > (255 if j<4 else 15):
        raise ValueError(f"S143 inventory overflow for {key}")
if (len(MOBILE)>64 or len(EVENTS)>64 or len(SOURCES)>128 or len(CHESTS)>96 or
        tuple(range(RUIN_FIRST+len(RUINS),len(PLACES)))!=DORMANT or
        len(CITIES)!=8 or len(MINES)>31 or len(PLACES)>192 or len(MARKETS)!=2 or
        any(len(s)!=4 for s in MARKET_GOODS) or len(TOWERS)!=2 or len(MERCENARIES)!=3 or
        any(s["stock"]!=1 for s in SHOPS[4]["roster"]) or ACADEMY.capacity!=SCENARIO["hero_leadership_capacity"]):
    raise ValueError("S143 layout exceeds the configured campaign format")


def cell(pos):
    return int(pos[0])*WIDTH+int(pos[1])


def mask(indices):
    return sum(1<<j for j in indices)


def city_prices():
    return land.CITY_COST


def start_metadata():
    return dict(name=UNITS[START_IDS[1]].name, choice="duke",key="duke",game_id=_data["duke"]["game_id"],
                slot=1,level=LEVELS[1],hp=HP[1],movement=ACADEMY.movement,flying=ACADEMY.flying,
                at_yx=HOME,formation=START_KEYS,levels=LEVELS,health=HP,gold=START_GOLD,mana=START_MANA,
                skills=ACADEMY.skills.metadata(),garrison=dict(name=UNITS[ID[DEFENDER]].name,key=DEFENDER,
                slot=4,hp=UNITS[ID[DEFENDER]].hp,armor_bonus=50))


def target_metadata():
    return dict(description="Hold Shornhelm, defeat Sir Allemon and remove Gumtik. Keep Wayrest.",
                city=OBJECTIVE,position_yx=CITIES[OBJECTIVE].gate,guards=GUARDS[OBJECTIVE],
                event=EVENTS[WIN]["id"],allemon=ALLEMON,gumtik=GUMTIK,source_sha256=SOURCE_HASH)


def terrain_metadata():
    return dict(size=WIDTH, terrain={k:len(v) for k,v in SCENARIO["terrain"].items()},
                enemies=len(SQUADS),initial_enemies=DORMANT[0],cities=len(CITIES),ruins=len(RUINS),
                merchants=len(MARKETS),towers=len(TOWERS),chests=len(CHESTS),
                trainers=len(SCENARIO["trainers"]),mercenaries=MERCENARIES)


def territory_metadata():
    return {k:SCENARIO[k] for k in ("starting_land","foreign_land","mines","cities","enemy_capitals",
                                     "capital_defender","rod_planter","thief_poison","attacker_spells")}


def equipment_metadata(obj):
    return dict(require_skills=True, items=obj.keys, sources=obj.sources, chests=len(CHESTS),
                merchant_stock=MARKET_GOODS,towers=TOWERS,
                excluded=sorted({k for d in SITES for k in d["items"] if k not in gear.ITEMS}))


def scenario_config():
    return dict(source=MAP,sha256=SOURCE_HASH,events=list(EVENTS),armies=list(ORDERS))


@lru_cache(maxsize=1)
def geography():
    geo=campaign.geography(SCENARIO,SHOPS)
    geo["shop_access"] = np.isin(geo["salt_shop"],(1,2)).astype(np.uint8)
    geo["trainer_access"] = (geo["salt_shop"]==6).astype(np.uint8)
    walk=np.flatnonzero(geo["salt_hops"][cell(HOME)]<255)
    if len(walk)>3072:
        raise ValueError("S143 movement features exceed the walkable tile bank")
    geo["wild_tile"]=np.full(N,3072,np.uint16)
    geo["wild_tile"][walk]=np.arange(len(walk))
    # Turion has his own roster and permanent stocks, not the default goblin.
    return geo


@lru_cache(maxsize=1)
def route_buffers():
    """Shortest paths with castle entrances as endpoints, never intermediate tiles.

    hop_distances expands FROM the destination. Remove incoming edges to forts
    so a revived party need not be assumed halfway through an evacuation.
    """
    from types import SimpleNamespace
    geo=geography()
    tiles=np.arange(N)
    offsets=np.array([dy*WIDTH+dx for dy,dx in MOVES],np.int32)
    open_edges=(geo["salt_movable"][:,None] & (1<<np.arange(8)))!=0
    near=np.where(open_edges,tiles[:,None]+offsets,N).astype(np.int32)
    forts=np.array([cell(p) for p in FORTS])
    graph=near.copy()
    graph[np.isin(graph,forts)]=N
    dist=campaign.hop_distances(graph,SimpleNamespace(cell=cell,RUIN_GATE=RUIN_GATE))
    # A party can also depart from a friendly city. Keep all other forts
    # blocked while selecting its first step from that cell.
    route=campaign.route_directions(near,dist,(),WIDTH,MOVES)
    for f in forts:
        adj=near[f]
        valid=adj<N
        closest=dist[:,adj[valid]].min(axis=1)
        dist[:,f]=np.minimum(closest.astype(np.int32)+1,255)
        dist[f,f]=0
        route[:,f]=np.where(closest==255,8,np.flatnonzero(valid)[dist[:,adj[valid]].argmin(axis=1)])
        route[f,f]=9
    # Static contact and adjacent hostile control, in the same order used
    # by campaign_world. Eliminated and moving stacks are filtered at runtime.
    guards=np.zeros((N,10),np.uint8)
    for pos in np.flatnonzero(geo["salt_movable"]):
        pair=int(geo["salt_at"][pos])
        ids=[j-1 for j in (pair&255,pair>>8) if j]
        if not geo["salt_fort"][pos] or pos==cell(HOME):
            for d,offset in enumerate(offsets):
                if int(geo["salt_zones"][pos])&(1<<d):
                    pair=int(geo["salt_at"][pos+offset])
                    for j in (pair&255,pair>>8):
                        if j and all(_data[k]["game_data"].get("SUBRACE")!=_data["duke"]["game_data"].get("SUBRACE")
                                     or _data["duke"]["game_data"].get("SUBRACE") in (None,"0","5") for k in SQUADS[j-1] if k):
                            ids.append(j-1)
        guards[pos,:len(ids)]=[g+1 for g in ids]
    strength=np.array([min(255,sum(UNITS[k].level*UNITS[k].size for k,_ in group))
                       for group in ENEMIES],np.uint8)
    # Rank static sites once. The actor sees the nearest *remaining* site.
    chest=geo["salt_hops"][[cell(p) for p in CHESTS]].T
    rank=np.where(chest>0,chest,255).argsort(axis=1,kind="stable").astype(np.uint8)
    return dict(nav_safe_next=route,nav_safe_dist=dist,nav_guards=guards,nav_levels=strength,
                nav_nearest_chest=rank)


@lru_cache(maxsize=1)
def territory():
    return campaign.territory(SCENARIO)


def mover_profile(enemy):
    for k,_ in ENEMIES[enemy]:
        row=_data[UNITS[k].key]
        if row["hero"]:
            return int(row["game_id"] not in roster.FLYING_HERO_IDS)
    return 1


@lru_cache(maxsize=1)
def defense_buffers():
    """Uninterrupted travel time along a currently ordered route to a fort.

    The last step of a turn may use the remaining movement points. Day
    counts therefore follow the engine's turn boundaries, not cost / MP.
    No spawn dates or future orders enter the observation.
    """
    geo=geography()
    profiles=[(mover_profile(g),order["moves"]) for g,order in zip(MOBILE,ORDERS,strict=True)]
    speeds=sorted(set(profiles))
    ids=np.array([speeds.index(p) for p in profiles],np.uint8)
    offsets=np.array([dy*WIDTH+dx for dy,dx in MOVES],np.int32)
    eta=np.full((len(CITIES)+1,len(speeds),N),255,np.uint8)
    for site,gate in enumerate((*[c.gate for c in CITIES],HOME)):
        goal=cell(gate)
        hop=geo["salt_hops"][goal]
        direction=geo["salt_next"][goal]
        starts=np.flatnonzero(hop<255)
        for part,(profile,mp) in enumerate(speeds):
            costs=np.asarray(paths.PROFILES[profile],np.int32)[geo["travel_terrain"]]
            remaining=np.zeros(len(starts),np.int32)
            here=starts.copy()
            turns=np.zeros_like(remaining)
            for _ in range(int(hop[starts].max())):
                active=np.flatnonzero(here!=goal)
                refill=active[remaining[active]<=0]
                remaining[refill]=mp
                turns[refill]+=1
                here[active]+=offsets[direction[here[active]]]
                remaining[active]-=costs[here[active]]
            if not np.all(here==goal) or turns.max()>=255:
                raise ValueError("Invalid S143 approach to a garrison")
            eta[site,part,starts]=turns
    return dict(wild_eta=eta,wild_speed=ids)


def program():
    """Compile the supported event language. Conditions are evaluated on a
    snapshot. Effects run in JAX order, with stable ties by scenario index.
    """
    walk=np.flatnonzero(geography()["salt_hops"][cell(HOME)]<255)
    def radius(centre):
        y,x = centre
        return np.maximum(abs(walk//WIDTH-y),abs(walk%WIDTH-x))
    def target(pos):
        return -1 if pos is None else int(walk[np.argmin(radius(pos))])
    from march import element
    spells={r["id"]:r["cast"] for group in march_magic.CATALOG["factions"].values() for r in group}
    kinds=("FREQUENCY","CITY_OWNED","STACK_KILLED","STACK_ALIVE","RUIN_LOOTED","LAND_PERCENT",
           "HERO_IN_ZONE","STACK_IN_ZONE")
    conditions, effects, spawn = [], [], []
    indices=[]
    for i,e in enumerate(EVENTS):
        indices.append((len(conditions),len(effects),e["chance"]))
        for c in e["conditions"]:
            kind=kinds.index(c["kind"])
            a,b,d=0,0,0
            if kind==0: a=c["days"]
            elif kind==1: a=c["city"]
            elif kind==2: a=c["enemy"]
            elif kind==3: a,b=c["enemy"],int(c["alive"])
            elif kind==4: a=RUIN_FIRST+c["ruin"]
            elif kind==5: a=((WIDTH-2)**2*c["percent"]+99)//100
            elif kind>=6: a,b,d=cell(c["position"]),c["radius"],c.get("enemy",-1)
            conditions.append((kind,a,b,d))
        for eff in e["effects"]:
            op=("ENABLE_EVENT","CREATE_STACK","CHANGE_ORDER","CAST_SPELL","WIN").index(eff["kind"])
            a,b,c,d=0,0,0,0
            if op==0:
                a,b=eff["event"],int(eff["enable"])
            elif op in (1,2):
                a,b=MOBILE.index(eff["enemy"]),target(eff["target"])
                if op==1:
                    rings=radius(eff["position"])
                    candidates=walk[np.argsort(rings,kind="stable")[:int((rings<=eff["radius"]).sum())]]
                    if not len(candidates):
                        raise ValueError(f"No reachable spawn position in {e['id']}")
                    c,d=len(spawn),len(candidates)
                    spawn.extend(candidates)
            elif op==3:
                damage=spells[eff["spell"]]
                if damage["kind"]!="damage": raise ValueError("Unsupported S143 map spell")
                a,b=damage["amount"],element(damage["element"])
            effects.append((op,a,b,c,d))
    indices.append((len(conditions),len(effects),0))
    return dict(wild_event=np.array(indices,np.int32),wild_cond=np.array(conditions,np.int32),
                wild_effect=np.array(effects,np.int32),wild_spawn=np.array(spawn,np.uint16))


@lru_cache(maxsize=1)
def buffers():
    return dict(**geography(),**territory(),**program())


COUNTERS = (
    "wild_start","shornhelm","shornhelm_day","shornhelm_contact","shornhelm_falls","holding",
    "allemon_seen","gumtik_seen","allemon_killed","gumtik_killed","won_days","loss_day","day_limit",
    "capital_wave","siege_arrivals","siege_kills","party_defenses","party_defense_wins",
    "garrison_battles","garrison_decisions","garrison_wins","capital_losses","guardian_hp",
    "guardian_dead","reserve_hires","reserve_revivals","reserve_heals","reserve_transfers",
    "town_captures","town_upgrades","ruins_cleared","bags_opened","enemy_capital",
    "army_steps","party_battle_xp","party_promotions","zone_stops","blocked_zones","route_steps",
    "tower_visits","tower_buys","gold_start","gold_income","gold_ruins","hired_places",
    "baroness","rod_count","rod_income","rod_cost","thief_recruits","thief_uses","thief_success",
    "thief_harm","thief_gold","thief_free","thief_episodes","attacker_casts","attacker_kills",
    "merc_hires","orb_purchases","capital_hires","city_reserves","fort_swaps","town_falls",
    "city_defenses","city_wins","capital_defenses","capital_wins","capital_revives","capital_heals",
    "city_transfers","to_guard","to_party","capital_stores","first_siege_day","survived_25",
    "survived_50","survived_80","held_without_duke","guard_damage","field_wins",
    "spawned","map_spell_hits","map_spell_damage","map_spell_losses","objective_progress",
    "city_episodes","rod_episodes","town_count","peak_party","guard_load","peak_strength",
    "army_contacts","city_recaptures","hero_experience","unlocked_mines","fort_visits","defeated_both",
    "level_at_25","promotions_20","promotions_50","promotions_80","progress_20","progress_50","progress_80",
    *(f"army_level_{v}" for v in (8,12,16,20,24)),
    *(f"hero_level_{v}" for v in (3,4,5,6,7,8)),
    *(f"trigger_{i}" for i in range(len(EVENTS))),
    *(f"goal_{i}" for i in range(9)),
    *(f"taken_{i}" for i in range(len(CITIES))),
    *(f"rod_{i}" for i in range(len(RODS["sources"]))),
    *(f"defeat_{i}" for i in range(len(ENEMIES))),
    *(f"loss_{i}" for i in range(len(ENEMIES))),
)


def constants():
    return dict(SALT_SIZE=WIDTH,SALT_GUARD=ID[DEFENDER],SALT_SLOT=4,SALT_GOLD=START_GOLD,
                SALT_START_LEVEL=LEVELS[1],SALT_MOVERS=len(MOBILE),SALT_EVENTS=len(EVENTS),
                SALT_RUINS=len(RUINS),SALT_SHOPS=len(SHOPS),SALT_MINES=len(MINES),
                SALT_BUILD=mask(i for i,b in enumerate(ACADEMY.buildings) if b["level"]<=MAX_BUILD),
                START_MINES=mask(i for i,m in enumerate(MINES) if territory()["salt_owner"][cell(m["position"])]==1),
                START_FOREIGN_LAND=len(SCENARIO["foreign_land"]),START_LAND=len(SCENARIO["starting_land"]),
                START_BAGS=0,START_STOCK=0,WILD_FIRST=DORMANT[0],SHORNHELM=OBJECTIVE,
                WILD_WIN=WIN,ALLEMON=ALLEMON,GUMTIK=GUMTIK,BARONESS_COST=RODS["cost"],
                ROD_COST=RODS["rod_cost"],ROD_COUNT=len(RODS["sources"]),THIEF_COST=THIEF["cost"],
                THIEF_CHANCE=THIEF["chance"],THIEF_PERCENT=THIEF["percent"])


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
    lut("fear_protected",(f>=0 or RUIN_FIRST<=g<DORMANT[0] for g,f in enumerate(FORT)))
    lut("salt_mover",MOBILE)
    lut("salt_mobile_index",(MOBILE.index(i) if i in MOBILE else -1 for i in range(len(PLACES))))
    lut("salt_profile",map(mover_profile,MOBILE))
    lut("salt_points",(v["moves"] for v in ORDERS))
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
    lut("wild_orb_price",(s["prices"][next(iter(s["items"]))] for s in MARKETS))
    lut("wild_merc",(ID[k] for k in MERCENARIES))
    lut("wild_merc_price",(int(_data[k]["recruit_cost"][1:5]) for k in MERCENARIES))
    ids = [row["id"] for row in book.rows]
    lut("wild_spell",map(ids.index,SPELLS))
    lut("wild_price",(r["price"] for s in TOWERS for r in s["spells"]))
    lut("wild_shelves",np.cumsum([0,*[len(t["spells"]) for t in TOWERS]]))
    lut("wild_source",RODS["sources"])
    lut("wild_guard",RODS["guards"])
    # Sold valuables are handled at acquisition and cleared at the merchant.
    # No 16-source mask is needed for the 68 separate sources here.
    flags = dict(WILD_ENABLED=mask(i for i,e in enumerate(EVENTS) if e["enabled"]),
                 WILD_ONCE=mask(i for i,e in enumerate(EVENTS) if e["once"]))
    for label,conditions in (("WILD_CALENDAR",{"FREQUENCY"}), ("WILD_ENTRY",{"HERO_IN_ZONE"}),
                             ("WILD_ARMY",{"STACK_IN_ZONE"}),("WILD_LAND",{"LAND_PERCENT"}),
                             ("WILD_CITY",{"CITY_OWNED"}),("WILD_KILL",{"STACK_KILLED","RUIN_LOOTED"})):
        flags[label]=mask(i for i,e in enumerate(EVENTS) if i!=WIN and
                          any(c["kind"] in conditions for c in e["conditions"]))
    return ("#define WILD_MOUNTAINS 1\n"+f"constexpr unsigned YOLAN_MASK={book.trade}u;\n"+
            "".join(f"constexpr unsigned long long {k}={v}ull;\n" for k,v in flags.items()))


def inputs(x,legal,goal,landmark):
    """Navigation, fortress management and remote services are distinct PPO
    distributions. No action gets an initial probability bonus or a guide."""
    def rows(start,size):
        f=x[start:start+size]
        f.fill(0.)
        f[:,0]=1.
        return f,np.arange(size),legal[start:start+size]

    def flags(f,col,values,n):
        f[:,col:col+n]=(values[:,None]>>np.arange(n))&1

    # Per-tile walking features. When a ruin entrance or a fallen leader
    # changes the move mask, use the separate 256-row dynamic bank.
    geo=geography()
    walk=np.flatnonzero(geo["wild_tile"]<3072)
    f,q,m=rows(0,3072)
    m[:]=256
    m[:len(walk)]=geo["salt_movable"][walk]
    m[m==0]=256
    flags(f,1,m,8)
    ix=np.arange(len(walk))
    y,xpos=divmod(walk,WIDTH)
    f[ix,9+y//10]=1.
    f[ix,17+xpos//10]=1.
    f[ix,25]=y/WIDTH
    f[ix,26]=xpos/WIDTH
    f[ix,27]=geo["salt_hops"][cell(HOME),walk]/100.
    f[ix,28]=geo["salt_hops"][cell(CITIES[OBJECTIVE].gate),walk]/100.
    f[ix,29]=geo["salt_shop"][walk]!=0
    f[ix,30]=geo["salt_fort"][walk]!=0
    f[ix,31]=geo["travel_terrain"][walk]/3.
    f,q,m=rows(3072,256)
    m[:]=np.where(q&255,q&255,256)
    flags(f,1,q,8)
    f,q,m=rows(3328,256)
    m[:]=1+2*q
    flags(f,1,q,8)
    f,q,m=rows(3584,512)
    m[:]=np.maximum(q,1)
    flags(f,1,q,9)
    # Five rods plus hiring, or two defensive choices (poison and spell).
    f,q,m=rows(4096,1024)
    m[:]=1+2*(q&63)
    flags(f,1,q,6)
    flags(f,7,q>>6,4)
    f,q,m=rows(5120,1024)
    m[:]=1+2*(q&3)
    flags(f,1,q,10)
    # One head per band of living army levels. Common route masks use 26
    # geographic sectors, casualties, empty leadership, time since progress
    # and readiness to cast. The last 256 rows in each head encode all
    # exceptional masks exactly, including a fallen Duke or depleted sites.
    f,q,m=rows(goal,8192)
    code=q%2048
    ordinary=code<1792
    sector=code//64
    routes=np.where(ordinary,239+16*(code&1),128+(code&127))
    m[:]=1+2*routes
    f[q,1+code//2%4]=1
    flags(f,5,code>>3,3)
    f[q,8+sector//5]=1
    f[q,14+sector%5]=1
    f[:,19]=sector==25
    f[:,20]=sector==26
    f[:,21]=sector==27
    f[~ordinary,1:22]=0
    f[:,22]=~ordinary & ((code&128)!=0)
    flags(f,23,routes,7)
    f[:,30]=(sector%5+sector//5)/8.*ordinary
    f[:,31]=ordinary
    # Siege decisions cannot order retreat.
    f,q,m=rows(landmark,2048)
    m[:]=(q&63)|64|(128*(1-((q>>6)&1)))
    flags(f,1,q,6)
    flags(f,7,q>>6,5)
    f[:,12]=(m&63)!=0
    f[:,13]=(m&63)==0
    # Hire, heal/revive, leave, take, rearrange, select a different fort.
    f,q,m=rows(landmark+2048,2048)
    m[:]=1+2*(q&63)
    flags(f,1,q,6)
    flags(f,7,q>>6,5)
    f[:,12:18]=f[:,1:7]*f[:,7:8]
    f[:,18:24]=f[:,1:7]*f[:,9:10]
    f,q,m=rows(landmark+4096,2048)
    m[:]=1+2*(q&63)
    flags(f,1,q,6)
    flags(f,7,q>>6,5)
    f[q,12+(q>>6)%8]=1
    # Stock, shop pages and selecting a settlement.
    f,q,m=rows(landmark+6144,2048)
    bits=q&255
    submenu=(q//256==5)&(bits>=64)
    bits[submenu]&=63
    m[:]=1+2*bits
    flags(f,1,bits,8)
    f[q,9+q//256]=1.
    f[:,17]=submenu&(q%256<128)
    f[:,18]=submenu&(q%256>=128)


def metrics(a,n,book,decision_limit):
    """Check conservation and the real S143 win condition on every rollout."""
    if "neutral_wins" in a:
        days=a["neutral_penalty_days"]
        duke=a["defeated"]-a["garrison_wins"]-a["summon_wins"]-a["spell_kills"]
        if not (0<=a["neutral_wins_20"]<=a["neutral_wins"]<=duke and
                a["neutral_wins_20"]<=a["duke_wins_20"]<=duke and
                0<=a["neutral_gap_episodes"]<=min(n,a["neutral_gaps"]) and
                a["neutral_gaps"]<=days<=a["nights"] and
                days<=a["neutral_penalty"]<=NEUTRAL_DAILY_CAP*days and
                a["longest_neutral_gap"]<=a["nights"]):
            raise RuntimeError("Invalid S143 neutral wins or inactivity penalty")
    if "nav_choices" in a and (a["return_blocked"] or not 0<=a["nav_choices"]<=a["map"]):
        raise RuntimeError("Invalid S143 evacuation path or route decision count")
    if "fort_choices" in a:
        if not (0<=a["fort_early_alerts"]<=a["fort_alerts"]<=a["fort_choices"]<=a["map"]-a["nav_choices"]):
            raise RuntimeError("Invalid S143 garrison context count")
        prev=n
        for radius,_ in APPROACH:
            count=a[f"approach_{radius}"]
            if not 0<=count<=prev:
                raise RuntimeError("Invalid S143 approach thresholds")
            prev=count
    learned={s.key:a["learned_"+s.key] for s in skills.SKILLS}
    if not (a["wild_start"]==n and a["skill_picks"]==sum(learned.values()) and
            a["skill_picks"]+a["skill_pending"]<=a["hero_levels"]-n and
            a["hero_levels"]<=MAX_HERO*n and a["map"]+a["battle"]<=n*decision_limit):
        raise RuntimeError("Invalid S143 start, hero progression or episode length")
    if not (a["gold_start"]+a["gold_income"]+a["gold_ruins"]+a["gear_sale"]==
            a["final_gold"]+a["spent"]+a["gold_overflow"] and
            a["walks"]==sum(a["walk_"+k] for k in terrain.KINDS) and not a["gear_failures"] and
            not a["illegal_service"] and a["tower_buys"]==sum(a[f"event_learned_{j}"] for j in range(len(book.rows)))):
        raise RuntimeError("S143 gold, movement, learned spells or inventory disagrees")
    if not (a["wins"]<=a["holding"]<=a["shornhelm"]<=n and
            a["wins"]<=a["allemon_killed"]<=a["allemon_seen"]<=a["shornhelm"] and
            a["gumtik_killed"]<=a["gumtik_seen"]<=a["shornhelm"] and
            a["shornhelm"]==a[f"taken_{OBJECTIVE}"] and a["defeated"]==sum(a[f"defeat_{i}"] for i in range(len(ENEMIES))) and
            a["capital_losses"]<=a["lost"] and a["capital_wins"]<=a["capital_defenses"] and
            a["city_wins"]<=a["city_defenses"] and a["garrison_wins"]==a["city_wins"]+a["capital_wins"] and
            a["reserve_transfers"]==a["to_guard"]+a["to_party"] and
            a["reserve_hires"]==a["city_reserves"]+a["capital_hires"] and
            a["garrison_battles"]==a["city_defenses"]+a["capital_defenses"] and
            a["party_defense_wins"]<=a["party_defenses"]):
        raise RuntimeError("Invalid S143 victory, transfers or siege accounting")
    if not (a["rod_count"]==sum(a[f"rod_{i}"] for i in range(len(RODS["sources"])))<=len(RODS["sources"])*a["baroness"]
            and a["rod_cost"]==a["baroness"]*RODS["cost"]+a["rod_count"]*RODS["rod_cost"]
            and a["thief_success"]<=a["thief_uses"]==a["thief_free"]+a["thief_recruits"]
            and a["thief_gold"]==a["thief_recruits"]*THIEF["cost"]):
        raise RuntimeError("Invalid S143 rod or thief accounting")
    pace=({k:a[k]/n for k in ("neutral_wins","neutral_wins_20","duke_wins_20","neutral_gaps",
                               "neutral_gap_episodes","neutral_penalty_days","neutral_penalty",
                               "longest_neutral_gap")} if "neutral_wins" in a else {})
    return dict(**pace,shornhelm_rate=a["shornhelm"]/n, contact_rate=a["shornhelm_contact"]/n,
                holding_rate=a["holding"]/n,allemon_rate=a["allemon_killed"]/n,gumtik_rate=a["gumtik_killed"]/n,
                days_to_win=a["won_days"]/max(1,a["wins"]),days_to_capture=a["shornhelm_day"]/max(1,a["shornhelm"]),
                siege_rate=a["capital_wave"]/n,defenses=a["garrison_battles"]/n,
                garrison_win_rate=a["garrison_wins"]/max(1,a["garrison_battles"]),
                capital_loss_rate=a["capital_losses"]/n,party_loss_rate=(a["lost"]-a["capital_losses"])/n,
                hero_level=a["hero_levels"]/n,
                skills=dict(picks=a["skill_picks"]/n,pending=a["skill_pending"]/n, learned={k:v/n for k,v in learned.items()}),
                upgrades=a["upgrades"]/n,houses=a["houses"]/n,hires=a["hires"]/n,
                party_xp=a["party_battle_xp"]/n,party_promotions=a["party_promotions"]/n,
                development=dict(peak=a["peak_strength"]/n,personal_xp=a["hero_experience"]/n,
                    levels={v:a[f"hero_level_{v}"]/n for v in range(3,9)},
                    army={v:a[f"army_level_{v}"]/n for v in range(8,25,4)},
                    field_wins=a["field_wins"]/n,progress=a["objective_progress"]/n),
                ruins=a["ruins_cleared"]/n,cities=a["town_captures"]/n,chests=a["bags_opened"]/n,
                army_movement=a["army_steps"]/n,
                survival={str(d):a[f"survived_{d}"]/n for d in (25,50,80)},
                forts={k:a[k]/n for k in ("capital_defenses","capital_wins","city_defenses","city_wins",
                        "town_falls","city_recaptures","capital_hires","city_reserves","fort_swaps","reserve_transfers",
                        "reserve_heals","reserve_revivals","to_party","to_guard","city_transfers","party_defenses")},
                rods=dict(baroness=a["baroness"]/n,rate=a["rod_episodes"]/n,planted=a["rod_count"]/n,
                          mana=a["rod_income"]/n,gold=a["rod_cost"]/n,unlocked=a["unlocked_mines"]/n),
                thieves=dict(rate=a["thief_episodes"]/n,uses=a["thief_uses"]/n,successes=a["thief_success"]/n,
                             free=a["thief_free"]/n,hired=a["thief_recruits"]/n,gold=a["thief_gold"]/n,
                             damage=a["thief_harm"]/n),
                events=dict(triggers={e["id"]:a[f"trigger_{i}"]/n for i,e in enumerate(EVENTS) if i!=WIN}),
                territory=dict(tiles=a["land_tiles"]/n,foreign_tiles=a["foreign_tiles"]/n,gold=a["final_gold"]/n,
                               owned={k:a["owned_"+k]/n for k in land.RESOURCE_KINDS},
                               mana={k:a["mana_"+k]/n for k in land.MANA_KINDS}),
                settlements=dict(temple_rate=a["temple_built"]/n,upgrades=a["town_upgrades"]/n),
                sales=dict(count=a["sale_count"]/n,gold=a["sale_gold"]/n),
                equipment=dict(found=a["gear_found"]/n,auto_equips=a["gear_equips"]/n,
                               orbs=a["gear_orbs"]/n,talismans=a["gear_talisman"]/n),
                magic=dict(book.metrics(a,n),attacker_casts=a["attacker_casts"]/n,
                           attacker_kills=a["attacker_kills"]/n,tower_buys=a["tower_buys"]/n))
