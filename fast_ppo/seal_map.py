"""S100, the first Legions mission. All geometry is in padded [row, column] order."""
from functools import lru_cache
import hashlib
import heapq
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import campaign_map as campaign
import march_equipment as gear
import march_land as land
import march_magic
import march_roster as roster
import march_terrain as paths
from rod_land import ROD_GROWTH, fort_tables, rod_tables
from stoix.envs.number_grid_land import fort_center
from march_map import (POTIONS, TONICS, WARES, COSTS, POTION_BY_KEY, potion_factors,
                       tonic_mask, pack, terrain, GAME, _data, MAX_HOUSES)

MAP = "the_broken_seal"
SOURCE = Path(__file__).resolve().parents[1] / "maps" / (MAP + ".json")
raw = SOURCE.read_bytes()
SOURCE_HASH = hashlib.sha256(raw).hexdigest()
SCENARIO = json.loads(raw)
MAP_NAMES = {MAP: SCENARIO["display_name"]}
FACTION, TERRAIN = SCENARIO["faction"], "mixed"
WIDTH = HEIGHT = SCENARIO["size"]
N = WIDTH * HEIGHT
HOME = tuple(SCENARIO["capital_position"])
MOVES = campaign.MOVES
MAX_HERO = SCENARIO["max_hero_level"]
MAX_BUILD = SCENARIO["max_building_level"]
MAX_SPELL = SCENARIO["max_spell_level"]
MAX_CITY = SCENARIO["max_city_level"]
VETERAN_LEVEL = MAX_HERO
CAPITAL = frozenset(map(tuple, SCENARIO["capital_footprint"]))
HOSTILE = SCENARIO["enemy_capitals"][0]
EMPIRE = frozenset(map(tuple, HOSTILE["footprint"]))
EMPIRE_ARMOR = 50
MIZRAEL = HOSTILE["guard"]
GUARDIAN_KEY = GAME[3002]
DEFENDER = SCENARIO["capital_defender"]["unit"]
EVENTS, LOCATIONS = SCENARIO["events"], SCENARIO["locations"]
AI = SCENARIO["ai"]
VISION = SCENARIO["vision"]
ORDERS = SCENARIO["armies"]
ORIGINAL = len(ORDERS)
RUINS = tuple(SCENARIO["ruins"])
RUIN_GATE = tuple(tuple(r["entrance"]) for r in RUINS)
MINES = tuple(SCENARIO["mines"])
MARKETS = tuple(SCENARIO["merchants"])
SHOPS = (*MARKETS, *SCENARIO["spell_shops"])
CHESTS = tuple(tuple(c["position"]) for c in SCENARIO["chests"])
MINERAL = tuple(tuple(m["position"]) for m in MINES)
ACADEMY = roster.Academy(FACTION, SCENARIO["lord_type"], "duke")
TRANSITIONS = ACADEMY.transitions
START_KEYS = tuple(SCENARIO["hero_roster"])
LEVELS = tuple(SCENARIO["hero_initial_levels"])
HP = tuple(SCENARIO["hero_initial_hp"])
START_GOLD = SCENARIO["starting_gold"]
START_MANA = tuple(SCENARIO["starting_mana"].get(k, 0) for k in land.MANA_KINDS)
# On S100 initial_potions is a copy of the capital's stock, not a second bag.
INITIAL = tuple(SCENARIO["capital"]["potions"].get(k, 0) for k in POTIONS)
SITES = (*SCENARIO["chests"], *RUINS, HOSTILE, *SCENARIO["cities"], SCENARIO["capital"])
ALL_LOOT = tuple(tuple(c["potions"].get(k, 0) for k in POTIONS) for c in SITES)
SOURCES = []
TOKENS = []
for site in SITES:
    contents = site["items"]
    if contents.keys() - gear.ITEMS.keys():
        raise ValueError(f"Unknown gear {contents}")
    TOKENS.append(len(SOURCES) if contents else -1)
    if contents:
        SOURCES.append(contents)
TOWER = SCENARIO["spell_shops"][0]["spells"]
SPELLS = tuple(e["spell"] for e in TOWER)
SCROLLS = tuple(k for s in SITES for k in s["scrolls"])
MARKET_GOODS = tuple((POTIONS.index(k), s["prices"][k], n) for s in MARKETS for k,n in s["potions"].items())
LOOT = ALL_LOOT[:len(CHESTS)]
STOCK = tuple(sum(s["potions"].get(k,0) for s in MARKETS) for k in WARES)


class City(NamedTuple):
    gate: tuple
    level: int
    name: str


def cell(p):
    return int(p[0])*WIDTH + int(p[1])


def mask(indices):
    return sum(1 << i for i in indices)


def loc(key):
    return tuple(LOCATIONS[key]["position"])


CITIES = tuple(City(tuple(c["position"]), c["level"], c["name"]) for c in SCENARIO["cities"])
FORTS = (*[c.gate for c in CITIES], tuple(HOSTILE["position"]))
SITES_AT = (*RUIN_GATE, *((s["position"][0]+2,s["position"][1]+2) for s in SHOPS))
# In the player's notebook: bags, sources, fort gates and the entrances of
# ruins / trading posts. No inventory or current occupier is stored here.
LANDMARKS = (*CHESTS, *MINERAL, *FORTS, *SITES_AT)
INTHURIC = next(i for i,c in enumerate(SCENARIO["cities"]) if not c["neutral"])
GROUPS = AI["groups"]
HIRES = tuple(k for k in GROUPS if k not in SCENARIO["reference_enemy_ids"])
# Dormant slots never appear in the initial occupation map or victory count.
# A spell-created Valkyrie is exempt from the player's research cap.
IDS = (*SCENARIO["reference_enemy_ids"], *HIRES, "S100EV0008","G000SS0025")
ROD, THIEF, ENGINEER, VALKYRIE, RUKH = range(ORIGINAL, len(IDS))
ALDERIC, GYMNER, MESSENGER, GIANT1, GIANT2, SOUTH, ESCORT1, ESCORT2 = (
    IDS.index("S100KC" + i) for i in ("0001","0002","002e","002f","0030","0031","0012","002c"))
DRAGONS, MASTER = GYMNER, MESSENGER
RUIN_FIRST = IDS.index(RUINS[0]["source_id"])
CITY_GUARD = IDS.index(SCENARIO["cities"][INTHURIC]["source_id"])
PLACES = (*map(tuple, SCENARIO["opponent_positions"]), CITIES[INTHURIC].gate, FORTS[-1], FORTS[-1],
          loc(EVENTS["08"]["locations"][0]), FORTS[-1])
FORT = tuple(FORTS.index(p) if p in FORTS and i<RUIN_FIRST else -1 for i,p in enumerate(PLACES))
EXTRA = [GROUPS[k]["roster"] for k in HIRES] + [[None, GAME[n], None, None, None, None] for n in (50,49)]
SQUADS = (*map(tuple, SCENARIO["enemy_rosters"]), *map(tuple, EXTRA))
CAMPS = tuple((*p, q) for p,q in zip(PLACES, SQUADS, strict=True))
MOBILE = (ALDERIC, ROD, THIEF, ENGINEER, GYMNER, ESCORT1, ESCORT2, MESSENGER, GIANT1, GIANT2,
          SOUTH, VALKYRIE, RUKH, *(i for i,a in enumerate(ORDERS) if a["order"] == 3 and i not in (GIANT1, GIANT2)))
CLAN = mask(i for i in range(len(IDS)) if i>=ORIGINAL or ORDERS[i]["clan"])
# Static stock and formations are shared. Dynamic formations use the same
# compact ID range, including the two possible fighter promotions.
_compiled = dict(SCENARIO, reference_enemy_ids=IDS, enemy_rosters=SQUADS,
                 enemy_initial_levels=SCENARIO["enemy_initial_levels"] + [[int(bool(k)) for k in row] for row in EXTRA],
                 enemy_combat_stats=SCENARIO["enemy_combat_stats"] + [[{} for k in row if k] for row in EXTRA])
FIELD_LEVELS = [(i,lv) for i in (44,45,47,48) for lv in range(2,MAX_HERO+1)]
UNITS, ID, ENEMIES, NEXT_RANK, LOWER, _ = campaign.units(_compiled, field_levels=FIELD_LEVELS)
NUM = {campaign.number(k): v for k,v in ID.items()}
TRAINING_PRICES = tuple(v.price for v in UNITS)
ACADEMY.line.extend([0]*(len(UNITS)-len(ACADEMY.line)))
SUMMONS = {n: tuple(ID[k] for k in _data[key]["summon_pool"])
           for n,key in GAME.items() if n in NUM and _data[key]["attack_class"] == 17}
START_IDS = tuple(ID[k] if k else 0 for k in START_KEYS)
NEXT_RANK = tuple(n if n and UNITS[n].level <= (MAX_HERO if u.number==70 else MAX_BUILD) else 0
                  for u,n in zip(UNITS, NEXT_RANK, strict=True))
BUILD = mask(i for i,b in enumerate(ACADEMY.buildings) if b["level"] <= MAX_BUILD)
BARONESS = _data[GAME[73]]
BARONESS_COST = int(BARONESS["recruit_cost"][1:5])
ROD_COST = 150


def inputs(x,legal,goal,landmark):
    campaign.route_inputs(x,legal,goal,landmark)
    # STEP needs 16*256 rows. Reserve a separate binary head after it,
    # so hiring the Baroness never replaces a move or a construction.
    rows=x[4096:4352]
    q=np.arange(256)
    rows.fill(0.)
    rows[:,0]=1.
    rows[:,1:9]=(q[:,None]>>np.arange(8))&1
    rows[q,9+q%4]=1.
    rows[q,13+q//4%4]=1.
    legal[4096:4352]=3
    # Independent visibility bits. In particular QUEST no longer shares a
    # bit with TRADE. STEP is available even when no objective is known.
    q=np.arange(landmark-goal)
    rows=x[goal:landmark]
    rows.fill(0.)
    rows[:,0]=rows[:,8]=1.
    rows[:,1:8]=(q[:,None]>>np.arange(7))&1
    rows[q,9+q//128%4]=1.
    rows[:,13:17]=(q[:,None]>>np.arange(9,13))&1
    rows[:,20:27]=1-rows[:,1:8]
    legal[goal:landmark]=257 | ((q&127)<<1)
    q=np.arange(4096)
    legal[:4096] |= np.where(q&1024,256,0).astype(legal.dtype)
    # Visible enemies / known shops, then a choice of frontier sectors.
    for base in (4352,4608,4864):
        q=np.arange(256)
        rows=x[base:base+256]
        rows.fill(0.)
        rows[:,0]=1.
        rows[:,1:9]=(q[:,None]>>np.arange(8))&1
        legal[base:base+256]=(q|256) if base==4864 else (1+2*q)
    # Town enlistment and withdrawal are separate from regular field hires.
    # Both menus have an explicit exit in column zero.
    q=np.arange(512)
    for base,bits in ((5120,5),(5632,6)):
        rows=x[base:base+512]
        rows.fill(0.)
        rows[:,0]=1.
        rows[:,1:10]=(q[:,None]>>np.arange(9))&1
        rows[:,14]=float(bits==6)
        legal[base:base+512]=1+2*(q&((1<<bits)-1))


def city_prices():
    return land.CITY_COST


def start_metadata():
    meta = ACADEMY.skills.metadata()
    meta["last_level"] = MAX_HERO
    meta["choices"] = [s for s in meta["choices"] if s["level"] <= MAX_HERO]
    return dict(name=UNITS[ID["duke"]].name, choice="duke", key="duke", game_id=_data["duke"]["game_id"],
                slot=1, level=LEVELS[1], hp=HP[1], movement=ACADEMY.movement, flying=ACADEMY.flying,
                at_yx=HOME, formation=START_KEYS, levels=LEVELS, health=HP, gold=START_GOLD, mana=START_MANA,
                skills=meta, baroness=dict(cost=BARONESS_COST, rod=ROD_COST, rod_growth=ROD_GROWTH,
                                          mp=BARONESS["movement"],
                                          hp=BARONESS["max_hp"], hire_row=4096),
                garrison=dict(name=UNITS[ID[DEFENDER]].name,key=DEFENDER,slot=1,hp=900,
                                          armor_bonus=50,formation=SCENARIO["garrison"]["roster"]))


def target_metadata():
    return dict(description="Победить Гимнера Хранителя Облаков до завершения ритуала",
                tracked_enemy=IDS[GYMNER], position_yx=PLACES[GYMNER], gate_yx=loc(EVENTS["04"]["destination"]),
                march_day=EVENTS["04"]["day"], ritual_deadline=EVENTS["16"]["day"],
                max_hero=MAX_HERO,max_unit=MAX_BUILD,max_city=MAX_CITY,max_spell=MAX_SPELL,
                source_sha256=SOURCE_HASH)


def terrain_metadata():
    return dict(size=WIDTH,terrain={k:len(v) for k,v in SCENARIO["terrain"].items()},
                enemies=ORIGINAL,cities=len(CITIES),ruins=len(RUINS),merchants=len(MARKETS),
                towers=len(SHOPS)-len(MARKETS),chests=len(CHESTS),vision=VISION)


def territory_metadata():
    return {k:SCENARIO[k] for k in ("starting_land","foreign_land","mines","cities","enemy_capitals")}


def equipment_metadata(obj):
    return dict(require_skills=True, items=obj.keys, sources=obj.sources, chests=len(CHESTS),
                merchant_stock=MARKET_GOODS, tower=TOWER, scrolls=SCROLLS)


def scenario_config():
    return dict(source=MAP,sha256=SOURCE_HASH,events=EVENTS,profile=AI["profile"]["CATEGORY"])


@lru_cache(maxsize=1)
def territory():
    geo = campaign.territory(SCENARIO)
    # Keep the common starting colours and mine chains. A single fixed
    # fort order cannot represent a passage closed by a newly planted rod.
    del geo["salt_order"],geo["salt_cursor"]
    water=set(map(tuple,SCENARIO["terrain"]["water"]))
    cliffs=set(map(tuple,SCENARIO["land_blocked"]))
    cities=SCENARIO["cities"]
    sites=[CAPITAL,*(set(map(tuple,c["footprint"])) for c in cities),EMPIRE]
    forts=CAPITAL | EMPIRE | {tuple(p) for c in cities if not c["neutral"] for p in c["footprint"]}
    blocked=water | cliffs | set(MINERAL) | forts
    geo.update(fort_tables(WIDTH,MINERAL,[fort_center(f) for f in sites],[blocked-f for f in sites]))
    geo.update(rod_tables(WIDTH,MINERAL,cliffs,water,forts))
    return geo


def weighted_paths(geo):
    """Walking troop routes. Charge the tile entered, even on a diagonal."""
    dist = np.full((N,N),65535,np.uint16)
    cost = np.asarray(paths.PROFILES[1])[geo["travel_terrain"]].tolist()
    arcs = {i: [i+dy*WIDTH+dx for j,(dy,dx) in enumerate(MOVES) if int(m)&(1<<j)]
            for i,m in enumerate(geo["salt_movable"]) if m}
    for target in arcs:
        # Reverse Dijkstra. Queue by distance *including* the cost of
        # entering this cell. Then the first neighbour popped is optimal
        # for every unvisited predecessor, even at a water/land boundary.
        q, row = [(cost[target],target)], [65535]*N
        row[target]=0
        while q:
            d, at = heapq.heappop(q)
            for other in arcs[at]:
                if row[other]==65535:
                    row[other]=d
                    heapq.heappush(q,(d+cost[other],other))
        dist[target]=row
    return dist


def order_corridors(geo):
    """Prefer open approaches on long MoveToZone / DefendLocation orders.

    The penalty is a planning cost only. A stack can still force its way
    through a choke point, encounter a new blocker or be intercepted.
    """
    risk=np.zeros(N,np.int32)
    for i,point in enumerate(PLACES[:RUIN_FIRST]):
        if i in (GYMNER,MESSENGER,ALDERIC):
            continue
        at=cell(point)
        risk[at]+=12
        if not ORDERS[i]["clan"] and FORT[i]<0:
            danger=sum(UNITS[k].hp+3*UNITS[k].damage for k,_ in ENEMIES[i])
            for dy,dx in MOVES:
                risk[at+dy*WIDTH+dx]+=3+danger//150
    cost=(np.asarray(paths.PROFILES[1])[geo["travel_terrain"]]+risk).tolist()
    steps=np.full((2,N),8,np.uint8)
    for j,key in enumerate((EVENTS["0e"]["locations"][0],EVENTS["04"]["destination"])):
        goal=cell(loc(key))
        q=[(cost[goal],goal)]
        steps[j,goal]=9
        while q:
            d,at=heapq.heappop(q)
            for idx,(dy,dx) in enumerate(MOVES):
                if not int(geo["salt_movable"][at]) & (1<<idx):
                    continue
                to=at+dy*WIDTH+dx
                if steps[j,to]!=8:
                    continue
                steps[j,to]=7-idx
                heapq.heappush(q,(d+cost[to],to))
    return steps


def sight_rows(points,radius):
    """SCOUT around the footprint, with only the four outer corners cut."""
    ys,xs=zip(*points)
    left,right=min(xs)-radius,max(xs)+radius
    top,bottom=min(ys)-radius,max(ys)+radius
    rows=[0]*HEIGHT
    for y in range(max(1,top),min(HEIGHT-2,bottom)+1):
        cut=int(y==top or y==bottom)
        lo,hi=max(1,left+cut),min(WIDTH-2,right-cut)
        if lo<=hi:
            rows[y]=((1<<(hi-lo+1))-1)<<lo
    return rows


def survey(geo):
    """Precompute viewing footprints only. Discovery and memory are per lane."""
    if not (WIDTH<=64 and len(LANDMARKS)<=64 and len(PLACES)<=64 and
            VISION["duke"]==VISION["baroness"] and VISION["cities"]==[5,5,5,6,6]):
        raise ValueError("Unexpected S100 visibility layout")
    views=[sight_rows([divmod(i,WIDTH)],VISION["duke"]) for i in range(N)]
    views.append(sight_rows(CAPITAL,VISION["capital"]))
    for radius in sorted(set(VISION["cities"])):
        views.extend(sight_rows(c["footprint"],radius) for c in SCENARIO["cities"])
    posts=np.zeros(N,np.uint8)
    for j,rows in enumerate(views[N:]):
        for y,bits in enumerate(rows):
            for x in range(1,WIDTH-1):
                if bits>>x&1:
                    posts[y*WIDTH+x] |= 1<<j
    def flags(positions):
        return np.array([mask(i for i,(y,x) in enumerate(positions) if rows[y]>>x&1)
                         for rows in views],np.uint64)
    walk=np.array([mask(x for x in range(1,WIDTH-1) if geo["salt_movable"][y*WIDTH+x])
                   for y in range(HEIGHT)],np.uint64)
    return dict(seal_vision=np.array(views,np.uint64),seal_post=posts,seal_walk=walk,
                seal_v_objects=flags(LANDMARKS),seal_v_groups=flags(PLACES))


@lru_cache(maxsize=1)
def geography():
    sites = [LOCATIONS[EVENTS[k]["locations"][0]] for k in ("07","08","13","0c","0e")]
    triggers = [dict(conditions=[dict(z,kind="LOCATION")]) for z in sites]
    geo = campaign.geography(SCENARIO,SHOPS,triggers=triggers)
    dist = weighted_paths(geo)
    geo["clan_cost"] = dist
    step = np.full((N,N),8,np.uint8)
    cost = np.asarray(paths.PROFILES[1], np.uint32)[geo["travel_terrain"]]
    for j in reversed(range(8)):
        dy,dx = MOVES[j]
        at = np.flatnonzero(geo["salt_movable"] & (1<<j))
        to = at+dy*WIDTH+dx
        step[:,at] = np.where(dist[:,at]==dist[:,to]+cost[to],j,step[:,at])
    step[dist==0] = 9
    geo["clan_next"] = step
    geo["clan_order_path"] = order_corridors(geo)
    # A mine or ruin is impassable. Approach its boundary, then plant a rod
    # or interact from an entrance. Resolve ties by the scenario's cell order.
    home = cell(FORTS[-1])
    targets = []
    for i in range(len(RUINS)+len(SHOPS)):
        targets.append(np.flatnonzero(geo["salt_routes"][i]==0))
    plantable = (territory()["rod_base"] >= 0) & (geo["salt_movable"] != 0)
    for pos in MINERAL:
        targets.append(np.array([cell(pos)+dy*WIDTH+dx for dy,dx in MOVES
                                 if plantable[cell(pos)+dy*WIDTH+dx]]))
    for z in sites:
        targets.append(np.flatnonzero(geo["salt_trigger"] & (1<<sites.index(z))))
    access = []
    for cells in targets:
        if not len(cells) or dist[cells,home].min()==65535:
            raise ValueError(f"Unreachable S100 target {cells}")
        access.append(cells[dist[cells].argmin(axis=0)])
    geo["clan_access"]=np.stack(access).astype(np.uint16)
    # Original Clans fog is in raw (x,y) order. Only the opponent's data
    # are used, so neither visibility cheat from the observation run leaks.
    visible = np.zeros(N,np.uint8)
    for y,row in enumerate(AI["visible_rows"]):
        for x in range(WIDTH-2):
            visible[cell((y+1,x+1))]=(row>>x)&1
    geo["clan_view"]=visible
    # Compile visible objects by scout radius rather than scanning the map in
    # every lane. The Duke is mobile and checked separately each Clans turn.
    y,x = np.divmod(np.arange(N),WIDTH)
    objectives = (*PLACES[:ORIGINAL], *CHESTS, *MINERAL, *(z["position"] for z in SHOPS))
    for radius in (4,5,6):
        hits = np.zeros((N,3),np.uint32)
        for i,(r,c) in enumerate(objectives):
            # A visible edge of a mine's surrounding patch also reveals
            # the resource a planter can reach there.
            ring = int(ORIGINAL+len(CHESTS)<=i<ORIGINAL+len(CHESTS)+len(MINES))
            sight = np.maximum(0,abs(y-r)-ring)**2 + np.maximum(0,abs(x-c)-ring)**2 <= radius*(radius+1)
            hits[:,i//32] |= sight.astype(np.uint32) << (i%32)
        geo[f"clan_reveal{radius}"] = hits
    geo.update(survey(geo))
    return geo


def buffers():
    return dict(**geography(), **territory())


COUNTERS = (
    "nav_choices","explored","scout_orders","gymner_seen","gymner_first_day","quest_offers",
    "quest_episodes","quest_win_episodes","quest_win_orders","quest_errors","plan_errors",
    "seal_start","gymner_contact","gymner_battles","won_days","ritual_fail","ritual_started","ritual_day","ritual_kill",
    "march_order","messenger_arrived","messenger_day","messenger_killed","giants_released",
    "blizzard","valkyrie","ambush","stone_rain","clans_wins","clans_rods","clans_hires","clans_losses",
    "clans_spells","clans_study","clans_build","clans_cities","clans_levels","clans_treasury",
    "clans_assists","clans_heals","clans_bags","clans_ruins","clans_attacks","clans_retreats",
    "clans_stolen_mines","clans_xp","rods_removed","neutral_wins","duke_wins","hired_places",
    "party_defenses","party_defense_wins","garrison_battles","garrison_decisions","garrison_wins",
    "capital_losses","guardian_hp","guardian_dead","reserve_hires","reserve_revivals","reserve_heals",
    "reserve_transfers","town_transfers","town_hires","town_defenses","town_losses",
    "town_captures","town_upgrades","ruins_cleared","bags_opened","enemy_capital",
    "army_steps","party_battle_xp","party_promotions","zone_stops","blocked_zones","route_steps",
    "tower_visits","tower_buys","day_limit","gold_start","gold_income","gold_ruins","scrolls_found",
    "scroll_sales","defender_damage","first_party","first_party_load","low_tier_errors",
    "baroness","baroness_offers","baroness_episodes","baroness_dead","baroness_blocks","baroness_wait_gold",
    "baroness_mp","baroness_steps","baroness_fights","baroness_survived","rod_count","rod_replaced",
    "rod_cost","rod_income","rod_episodes","rod_held","rod_lost",
    *(f"rod_{i}" for i in range(len(MINES))),
    *(f"goal_{i}" for i in range(9)),
    *(f"defeat_{i}" for i in range(len(ENEMIES))),
    *(f"loss_{i}" for i in range(len(ENEMIES))),
)


def constants():
    cfg = dict(SALT_SIZE=WIDTH,SALT_GUARD=ID[DEFENDER],SALT_SLOT=1,SALT_GOLD=START_GOLD,
               SALT_START_LEVEL=LEVELS[1],SALT_MOVERS=len(MOBILE),SALT_RUINS=len(RUINS),
               SALT_MINES=len(MINES),SALT_GATE=len(RUINS)+len(SHOPS),SALT_BUILD=BUILD,
               SEAL_FIRST=ORIGINAL,SEAL_BUILD=MAX_BUILD,SEAL_HERO=MAX_HERO,SEAL_CITY=MAX_CITY,
               SEAL_GYMNER=GYMNER,SEAL_MESSENGER=MESSENGER,SEAL_GIANT1=GIANT1,SEAL_GIANT2=GIANT2,
               SEAL_ESCORT1=ESCORT1,SEAL_ESCORT2=ESCORT2,SEAL_SOUTH=SOUTH,SEAL_VALKYRIE=VALKYRIE,
               SEAL_ALDERIC=ALDERIC,SEAL_ROD=ROD,SEAL_THIEF=THIEF,SEAL_ENGINEER=ENGINEER,
               SEAL_CITY_GUARD=CITY_GUARD,SEAL_INTHURIC=INTHURIC,
               SEAL_SNOW=IDS.index(EVENTS["07"]["stacks"][0]),SEAL_CALL=IDS.index(EVENTS["08"]["stacks"][0]),
               SEAL_MARCH=EVENTS["04"]["day"],SEAL_FREE=EVENTS["15"]["day"],SEAL_END=EVENTS["16"]["day"],
               SEAL_RITUAL=cell(loc(EVENTS["04"]["destination"])),SEAL_CLAN_GOLD=AI["gold"],
               SEAL_COURIER_DEST=cell(loc(EVENTS["0e"]["locations"][0])),
               SEAL_TELEPORT=cell(loc(EVENTS["13"]["locations"][0])),
               SEAL_SHOP=len(MARKET_GOODS),SEAL_BOOK=len(TOWER),SEAL_RUKH=NUM[49],SEAL_BIRD=RUKH,
               BARONESS_COST=BARONESS_COST,ROD_COST=ROD_COST,ROD_GROWTH=ROD_GROWTH,BARONESS_MP=BARONESS["movement"],
               U_BARONESS=NUM[73],BARONESS_ID=4096,
               SEAL_SIGHT=VISION["duke"],SEAL_INTERIOR=(WIDTH-2)**2,
               START_FOREIGN_LAND=len(SCENARIO["foreign_land"]),START_LAND=len(SCENARIO["starting_land"]),
               START_BAGS=0,START_STOCK=0)
    for k,side in (("START_MINES",1),("CLAN_MINES",2)):
        cfg[k]=mask(i for i,p in enumerate(MINERAL) if territory()["salt_owner"][cell(p)]==side)
    for key in ("I_STACKS_N","I_STACKS_P","I_CITIES_N","I_CITIES_P","I_P_ROD","I_BAGS","I_RUINS",
                "I_TOWERS","I_MERCHANT","I_HEAL","HP_STAYMIN","HP_HEALMIN","CSTCHNCE","CSTCHNCE_2",
                "L_MAX","R_MAX","T_MAX","D_AVG_M","D_AVG_XP"):
        cfg["GAI_"+key]=AI["profile"][key]
    return cfg


def tables(lut,book):
    lut("region_end",[len(PLACES)])
    lut("salt_start",START_IDS)
    lut("salt_hp",HP)
    lut("salt_mana",START_MANA)
    lut("seal_reserve",(ID[k] if k else 0 for k in SCENARIO["garrison"]["roster"]))
    lut("salt_origin",map(cell,PLACES))
    lut("salt_fort_of",FORT)
    own = _data["duke"]["game_data"].get("SUBRACE")
    lut("salt_kin",(own not in (None,"0","5") and all(_data[k]["game_data"].get("SUBRACE")==own
                    for k in row if k) for row in SQUADS))
    lut("salt_armor",(0 if i<0 else EMPIRE_ARMOR if i==len(CITIES) else land.CITY_BONUS[CITIES[i].level]
                      for i in FORT))
    lut("fear_protected",(f>=0 or RUIN_FIRST<=g<ORIGINAL for g,f in enumerate(FORT)))
    lut("salt_mover",MOBILE)
    lut("salt_mobile_index",(MOBILE.index(i) if i in MOBILE else -1 for i in range(len(PLACES))))
    actors = [GROUPS[IDS[g]] if IDS[g] in GROUPS else ORDERS[g] if g<ORIGINAL else
              dict(leader=1,order=3,move=20,scout=4) for g in MOBILE]
    for key in ("order","move","scout"):
        lut("clan_"+key, (a[key] for a in actors))
    lut("clan_leader",(0 if g==ALDERIC else next(j for j,(_,slot) in enumerate(ENEMIES[g]) if slot==a["leader"])
                       for g,a in zip(MOBILE,actors,strict=True)))
    lut("salt_mine_group",(mask(i for i,m in enumerate(MINES) if m["kind"]==k) for k in land.RESOURCE_KINDS))
    lut("seal_mine_pos",map(cell,MINERAL))
    lut("seal_site_pos",map(cell,SITES_AT))
    lut("salt_chest",map(cell,CHESTS))
    lut("salt_source",TOKENS)
    lut("salt_bottles",(n for row in ALL_LOOT for n in row),"unsigned char")
    lut("seal_scroll",(mask(SCROLLS.index(k) for k in s["scrolls"]) for s in SITES))
    lut("ruin_gold",(r["gold"] for r in RUINS))
    lut("salt_goods",(item for item,price,n in MARKET_GOODS))
    lut("salt_price",(price for item,price,n in MARKET_GOODS))
    lut("seal_ware",(WARES.index(POTIONS[item]) for item,price,n in MARKET_GOODS))
    lut("salt_stock",[pack([n for item,price,n in MARKET_GOODS],4)],"unsigned int")
    ids = [row["id"] for row in book.rows]
    lut("yolan_id",map(ids.index,SPELLS))
    lut("yolan_price",(r["gold"] for r in TOWER))
    # Actual formations used by the local AI, with the leaders at native slots.
    templates = [[(ID[key],j) for j,key in enumerate(GROUPS[IDS[g]]["roster"]) if key] for g in MOBILE[:4]]
    for name,rows,bits,kind in (("clan_tpl",[[k for k,j in a] for a in templates],10,"unsigned long long"),
                                ("clan_slot",[[j for k,j in a] for a in templates],4,"int")):
        lut(name,(pack(row,bits) for row in rows),kind)
    lut("clan_lanes",(next(i for i,(k,j) in enumerate(a) if j==actors[t]["leader"])
                      for t,a in enumerate(templates)))
    lut("clan_tariff",(AI["hire"].get(GAME.get(i),0) for i in range(50)))
    lut("clan_id",(NUM.get(i,0) for i in range(51)))
    variants = {(u.number,u.level):i for i,u in reversed(list(enumerate(UNITS[:1024])))}
    lut("clan_rank",(variants.get((i,level),0) for i in range(44,49) for level in range(1,MAX_HERO+1)))
    buildings = roster.ACADEMIES["mountain_clans"].buildings
    branches = (27,37,34,30)
    lut("clan_cost_build",(next(b["gold"] for b in buildings if b["unit"]==UNITS[NUM[i]].name
                                and b["level"]<=MAX_BUILD) for i in branches))
    lut("clan_evolution",branches)
    lut("clan_objects",(cell(p) for p in (*PLACES[:ORIGINAL],*CHESTS,*MINERAL,
                                          *(z["position"] for z in SHOPS))))
    lut("seal_strength",(sum(UNITS[k].hp+3*UNITS[k].damage for k,j in row) for row in ENEMIES))
    lut("seal_bag_value",(sum(gear.ITEMS[k].get("sell_price",0)*v for k,v in site["items"].items())
                          +40*len(site["scrolls"]) for site in SITES))
    rows = {int(r["id"][-4:]): r for r in march_magic.CATALOG["factions"]["mountain_clans"]
            if r["level"]<=MAX_SPELL}
    lut("clan_research",(rows[i]["research_mana"][3] for i in range(21,30)))
    lut("clan_cast_cost",(rows[i]["cast"]["cast_mana"][3] for i in range(21,30)))
    return ("#define BROKEN_SEAL 1\n" + f"constexpr int YOLAN_MASK={book.trade};\n"
            f"constexpr unsigned long long SEAL_CLANS={CLAN}ull;\n")


def metrics(a,n,book):
    if not (a["seal_start"]==n and a["wins"]==a[f"defeat_{GYMNER}"]+a["ritual_kill"]<=n
            and a[f"defeat_{GYMNER}"]<=a["gymner_contact"]<=n
            and a["defeated"]==sum(a[f"defeat_{i}"] for i in range(len(IDS)))
            and a["ritual_fail"]<=a["ritual_started"]<=a["march_order"]<=n
            and a["hero_levels"]<=MAX_HERO*n and not a["low_tier_errors"]
            and not a["quest_errors"] and not a["plan_errors"]
            and a["goals"]<=a["nav_choices"]<=a["map"]
            and a["quest_win_episodes"]<=a["quest_episodes"]<=a["gymner_seen"]<=n
            and a["quest_episodes"]<=a["goal_1"]<=a["quest_offers"]<=a["goals"]
            and a["quest_win_episodes"]<=a["quest_win_orders"]<=a["goal_1"]
            and 285*n<=a["explored"]<=(WIDTH-2)**2*n
            and a["skill_picks"]+a["skill_pending"]==a["hero_levels"]-n
            and not any(a[f"built_{i}"] for i,b in enumerate(ACADEMY.buildings) if b["level"]>MAX_BUILD)
            and a["town_transfers"]<=a["town_hires"]<=a["reserve_hires"]
            and a["town_transfers"]<=a["reserve_transfers"]
            and a["town_losses"]<=a["town_defenses"]<=a["garrison_battles"]
            and not a["illegal_service"] and not a["gear_failures"]
            and a["baroness"]==a["baroness_dead"]+a["baroness_survived"]<=a["baroness_dead"]+n
            and a["rod_cost"]==a["baroness"]*BARONESS_COST+a["rod_count"]*ROD_COST
            and a["rod_count"]==sum(a[f"rod_{j}"] for j in range(len(MINES)))==a["rod_held"]+a["rod_lost"]
            and a["rod_replaced"]<=min(a["rods_removed"],a["rod_count"])
            and a["walks"]==sum(a["walk_"+k] for k in terrain.KINDS)
            and a["gold_start"]+a["gold_income"]+a["gold_ruins"]+a["gear_sale"]+a["scroll_sales"]==
            a["final_gold"]+a["spent"]+a["gold_overflow"]):
        raise RuntimeError(f"S100 accounting failed: {a}")
    return dict(gymner_rate=a["gymner_contact"]/n,days_to_win=a["won_days"]/max(1,a["wins"]),
                fog=dict(mapped=a["explored"]/n,seen_rate=a["gymner_seen"]/n,
                         first_day=a["gymner_first_day"]/max(1,a["gymner_seen"]),
                         exploration_orders=a["scout_orders"]/n,quest_available=a["quest_offers"]/n,
                         quest_rate=a["quest_episodes"]/n,quest_orders=a["goal_1"]/n,
                         quest_win_rate=a["quest_win_episodes"]/max(1,a["wins"]),
                         quest_win_orders=a["quest_win_orders"]/max(1,a["wins"])),
                ritual_rate=a["ritual_started"]/n,ritual_loss_rate=a["ritual_fail"]/n,
                messenger_rate=a["messenger_arrived"]/n,messenger_kill_rate=a["messenger_killed"]/n,
                messenger_day=a["messenger_day"]/max(1,a["messenger_arrived"]),
                ritual_day=a["ritual_day"]/max(1,a["ritual_started"]),hero_level=a["hero_levels"]/n,
                neutral_wins=a["neutral_wins"]/n,duke_wins=a["duke_wins"]/n,
                defenses=a["garrison_battles"]/n,capital_loss_rate=a["capital_losses"]/n,
                upgrades=a["upgrades"]/n,houses=a["houses"]/n,hires=a["hires"]/n,
                transfers=a["reserve_transfers"]/n,town_transfers=a["town_transfers"]/n,
                town_hires=a["town_hires"]/n,town_defenses=a["town_defenses"]/n,town_losses=a["town_losses"]/n,
                first_load=a["first_party_load"]/max(1,a["first_party"]),
                ruins=a["ruins_cleared"]/n,cities=a["town_captures"]/n,chests=a["bags_opened"]/n,
                clans={k[6:]:a[k]/n for k in COUNTERS if k.startswith("clans_")},
                rods=dict(hire_rate=a["baroness_episodes"]/n,hires=a["baroness"]/n,
                          deaths=a["baroness_dead"]/n,encounters=a["baroness_fights"]/n,
                          steps=a["baroness_steps"]/n,blocked_days=a["baroness_blocks"]/n,
                          waiting_gold=a["baroness_wait_gold"]/n,planted=a["rod_count"]/n,
                          replaced=a["rod_replaced"]/n,held=a["rod_held"]/n,
                          removed=a["rods_removed"]/n,lost=a["rod_lost"]/n,
                          gold=a["rod_cost"]/n,extra_income=a["rod_income"]/n,
                          planted_rate=a["rod_episodes"]/n),
                events={k:a[k]/n for k in ("march_order","giants_released","blizzard","valkyrie","stone_rain","ambush")},
                territory=dict(tiles=a["land_tiles"]/n,foreign_tiles=a["foreign_tiles"]/n,
                               gold=a["final_gold"]/n,mine_gold=a["mine_gold"]/n,
                               owned={k:a["owned_"+k]/n for k in land.RESOURCE_KINDS},
                               mana={k:a["mana_"+k]/n for k in land.MANA_KINDS}),
                settlements=dict(temple_rate=a["temple_built"]/n,upgrades=a["town_upgrades"]/n,
                                 upgrade_gold=a["town_cost"]/n,heal=a["temple_heal"]/n,revive=a["temple_revive"]/n),
                sales=dict(count=a["sale_count"]/n,gold=a["sale_gold"]/n),
                magic=book.metrics(a,n))
