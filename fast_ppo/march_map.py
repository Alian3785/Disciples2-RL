"""48x48 faction campaign with compiled terrain variants and reserved event armies."""
from functools import lru_cache
import numpy as np
import march_roster as roster
import march_land as land
from frontier_map import (HOME, EMPIRE, EMPIRE_ARMOR, EMPIRE_GATE, CAPITAL, CHESTS as ORIGINAL_CHESTS,
    MERCHANT, TRAINER, SHOP, COUNTER, CAMP, LESSONS, site, cell, pack,
    WIDTH, HEIGHT, N, MOVES, TURN, ARTIFACT, CITIES, BLOCKED as BASE_WALLS,
    LOOT as BASE_LOOT, INITIAL as BASE_INITIAL, POTIONS as BASE_POTIONS)
from march_roster import (PLAYABLE, GUARDIAN_KEY, UNITS, NUM, ID, ACADEMIES, FACTIONS,
    KINDS, VARIANTS, GAME, LOWER, NEXT_RANK, TRAINING_PRICES, MAX_HOUSES,
    source, squad, PATROLS, DRAGON_ROWS, MASTER_ROW, ELITE_ROW,
    CITY_GUARDS, GARRISONS, RUIN_ROWS, _data)

from stoix.envs import number_grid_terrain_data as terrain
import march_terrain as paths
from stoix.envs.number_grid_potion_catalog import POTION_BY_KEY

TERRAIN = "mixed"
EVENTS = None

def start_metadata():
    a=ACADEMY
    u=UNITS[a.hero]
    return dict(name=u.name, key=u.key, game_id=source(u.number)["game_id"],
                choice=roster.hero_name(u.number),slot=a.slot, hp=u.hp,
                movement=a.movement, flying=a.flying, at_yx=HOME,
                formation=[u.key if i==a.slot else None for i in range(6)],
                skills=a.skills.metadata())

def select_faction(faction,lord="warrior",hero="auto",ground="mixed"):
    """Select the active player catalogue without changing any enemy."""
    global FACTION, ACADEMY, OFFERS, PRICES, TRANSITIONS, BUILDINGS, REQUIRES, BLOCKS
    global TERRAIN
    if ground not in ("mixed","flat"):
        raise ValueError(f"Unknown terrain {ground}")
    spec=roster.academy(faction,lord,hero)
    if "geography" in globals() and (TERRAIN!=ground or spec.flying!=ACADEMY.flying or
                                     spec.skills.forest!=ACADEMY.skills.forest):
        geography.cache_clear()
    TERRAIN=ground
    ACADEMY=spec
    FACTION=faction
    OFFERS,PRICES=ACADEMY.offers,ACADEMY.prices
    TRANSITIONS=ACADEMY.transitions
    BUILDINGS,REQUIRES,BLOCKS=ACADEMY.buildings,ACADEMY.requires,ACADEMY.blocks

select_faction("legions")

def travel_terrain(stage=0):
    # A future spawn must never move a river, a road or an existing patrol at reset.
    if TERRAIN=="flat":
        layer = np.zeros(N,np.uint8)
    else:
        sites=frozenset(GEAR_CHESTS+sum(ENTRANCES,())+RUIN_GATE)|frozenset(CAPITAL)|frozenset(EMPIRE)
        boss=PLACES[MIZRAEL]
        layer=paths.landscape(WIDTH,HOME,tuple(c.gate for c in CITIES),COUNTER[-1],LESSONS[-1],
                              HIRES[0],boss,frozenset(BLOCKED),sites-{HOME,boss},
                              frozenset(_ORIGINAL_PLACES[:-1]+(boss,)))
    return EVENTS.layer(stage,layer) if stage else layer


def walls(stage=0):
    return BLOCKED - EVENTS.opened(stage) if stage else BLOCKED


def stages():
    return range(1 << len(EVENTS.patches) if EVENTS else 1)


def terrain_metadata():
    layer=travel_terrain()
    walk=N-len(BLOCKED)
    values=np.bincount(layer,minlength=4)
    values[0]-=len(BLOCKED)
    if sum(values)!=walk or (TERRAIN=="mixed" and min(values)<=0):
        raise ValueError("Invalid campaign terrain")
    return dict(order=terrain.KINDS, walkable=walk, tiles=dict(zip(terrain.KINDS,map(int,values))),
                walking=paths.PROFILES[1], flight=paths.PROFILES[0], fallen=paths.PROFILES[5])

POTIONS = BASE_POTIONS+("swiftness","vigor","iron_skin","protection","bark","striking",
                        "celerity","might","highfather","fortune","quicksilver","titan",
                        "fire_ward","water_ward","earth_ward","air_ward")
INITIAL = BASE_INITIAL+(0,)*(len(POTIONS)-len(BASE_INITIAL))
# The two caches occupy clear ground in the existing patrol and road layout.
# They are separate map goals and do not replace equipment or carry potions.
GEAR_CHESTS = ORIGINAL_CHESTS[:4]+ORIGINAL_CHESTS[6:7]+ORIGINAL_CHESTS[5:6]+ORIGINAL_CHESTS[7:]
TREASURE_CHESTS = ((23,19), (35,30))
CHESTS = GEAR_CHESTS+TREASURE_CHESTS
EXTRA_DOSES=(("protection","striking"),("bark","celerity"),(),("might","titan"),
             ("highfather","fortune"),("quicksilver","earth_ward","fire_ward"),
             ("water_ward","air_ward"))
LOOT = tuple(tuple(sum(BASE_LOOT[k][i] for k in group) for i in range(len(BASE_POTIONS)))+
             tuple(int(key in extra) for key in POTIONS[len(BASE_POTIONS):])
             for group,extra in zip(((0,), (1,), (2,), (3,), (4,6), (5,), (7,)),EXTRA_DOSES,strict=True))
LOOT += ((0,)*len(POTIONS),)*len(TREASURE_CHESTS)
WARES = ("healing","invulnerability","restoration","ointment","life","protection",
         "bark","accuracy","striking","swiftness","speed","celerity",
         "vigor","strength","might","iron_skin","highfather","titan",
         "fortune","quicksilver","fire_ward","water_ward","earth_ward","air_ward")
STOCK = (10,3)+(1,)*22
COSTS = tuple(POTION_BY_KEY[k]["price"] for k in WARES)
# Stable inventory bits, compact context menus (5 families of 4 effects).
TONICS = ("protection","bark","invulnerability","iron_skin",
          "striking","accuracy","vigor","strength",
          "swiftness","speed","celerity","might",
          "highfather","fortune","quicksilver","titan",
          "fire_ward","water_ward","earth_ward","air_ward")
assert len(POTIONS)==len(WARES)==24 and set(POTIONS)==set(WARES)==set(POTION_BY_KEY)
assert len(TONICS)==20 and set(TONICS)==set(POTIONS[4:])

def tonic_mask(row):
    return sum((n>0)<<i for i,n in enumerate(row[4:]))

def potion_factors(stat):
    # Identical multiplication order and double rounding to the JAX table.
    entries=[p for p in POTION_BY_KEY.values() if p["effect"]==stat and p["duration"]=="temporary"]
    for mask in range(1<<len(entries)):
        multiplier=1.
        for j,p in enumerate(entries):
            if mask&(1<<j):
                multiplier*=1+p["amount"]/100.
        yield multiplier

def shop_stock():
    return pack(STOCK[:2],4)+sum(n<<(6+i) for i,n in enumerate(STOCK[2:],2))
MERC = (30,23)
TENT, HIRES = site(MERC)
RUINS = ((9,29),(35,11))
RUIN_AREAS, ENTRANCES = zip(*(site(o) for o in RUINS))
RUIN_GATE = tuple((y+2,x+2) for y,x in RUINS)
RELICS = ((300,8),(450,9))
# Entrance tiles are action targets, never walkable after looting.
RESERVED = set(HIRES+COUNTER+LESSONS+sum(ENTRANCES,())+ORIGINAL_CHESTS+RUIN_GATE)
PATROL_WALLS = frozenset((BASE_WALLS | TENT | RUIN_AREAS[0] | RUIN_AREAS[1]) - RESERVED)
assert len(RESERVED)==len(HIRES+COUNTER+LESSONS+sum(ENTRANCES,())+ORIGINAL_CHESTS+RUIN_GATE)
assert not ((set(COUNTER+LESSONS+HIRES+CHESTS+sum(ENTRANCES,())) & (TENT|CAMP|SHOP|EMPIRE|CAPITAL|RUIN_AREAS[0]|RUIN_AREAS[1])))

def danger(row):
    # A difficulty ordering for distributing patrols from the capital
    # outwards. No campaign action, reward or combat roll uses the score.
    total = 0.
    for n in row:
        v=source(n)
        d=v["damage"]
        if v["attack_class"] in (3,7,9,17,20,22):
            d=max(d,40 if v["attack_reach"]!=1 else 67)
        hits=3.0 if v["attack_reach"]==1 else 1.12 if v["attack_reach"]==2 else 1.
        total += v["max_hp"]/(1-v["armor"]/100) + d*2.35*hits*(1+v["double_attack"])
        total += 270*("weapon" in v["immunities"])+55*bool(v["secondary_attack_class"])
    return total

def cheb(p,q):
    return max(abs(p[0]-q[0]),abs(p[1]-q[1]))

def locations():
    fixed=((45,45),(45,2),(2,2),(2,45),(45,25),(6,8),(44,41))
    keep=set(RESERVED)|{HOME,EMPIRE_GATE,*(c.gate for c in CITIES)}
    # Pack non-overlapping zones, leaving a ring of safe access at every
    # trading position and at least one adjacent tile for every treasure.
    candidates=[(y,x) for y in range(1,HEIGHT-1) for x in range(1,WIDTH-1)
                if (y,x) not in PATROL_WALLS and not any(cheb((y,x),t)<=1 for t in keep)
                and cheb((y,x),HOME)>=3 and min(cheb((y,x),g) for g in fixed)>=3]
    rng=np.random.default_rng(20261228)
    best=[]
    for _ in range(72):
        used=set()
        found=[]
        rng.shuffle(candidates)
        for p in candidates:
            if p in used:
                continue
            y,x=p
            used.update((y+i,x+j) for i in range(-2,3) for j in range(-2,3))
            found.append(p)
        if len(found)>len(best):
            best=found
        if len(best)>=len(PATROLS)+5:
            break
    if len(best)<len(PATROLS):
        raise ValueError(f"Only {len(best)} spatially disjoint sites")
    def radius(p):
        return sum((c-h)**2 for c,h in zip(p,HOME))
    # Spatial jitter avoids rings of identical opponents.
    keep=sorted(best[:len(PATROLS)],key=lambda p: radius(p)**.5+rng.uniform(-1.3,1.3))
    return tuple(keep)+fixed+tuple(c.gate for c in CITIES)+RUIN_GATE+(EMPIRE_GATE,)

PLACES=locations()
# Assign crystals *after* placing patrols. They block the walking fields
# without changing the order of the scenario's 80 encounters.
MINES = dict(gold=(25,24), infernal=(21,27), life=(14,19),
             death=(17,14), runes=(32,33), elves=(35,34))
MINE_TILES = frozenset(MINES.values())
if (tuple(MINES) != land.RESOURCE_KINDS or len(MINE_TILES) != len(MINES)
        or MINE_TILES & (PATROL_WALLS | RESERVED | {HOME} | set(PLACES))
        or any(not (0 < r < HEIGHT-1 and 0 < c < WIDTH-1) for r,c in MINE_TILES)):
    raise ValueError("Invalid resource locations")
BLOCKED = PATROL_WALLS | MINE_TILES
# Buildings stop movement. Only the cliffs, mines and non-neutral forts
# stop a land front. The Imperial fort exists on the Mizrael map only.
CLIFFS = PATROL_WALLS - CAPITAL - EMPIRE - SHOP - CAMP - TENT - RUIN_AREAS[0] - RUIN_AREAS[1]


def land_layout(stage=0):
    return land.landscape(WIDTH, HOME, CAPITAL, EMPIRE, CLIFFS & walls(stage),
                       tuple((city.gate, city.level) for city in CITIES), tuple(MINES.values()),
                       frozenset(divmod(int(k),WIDTH) for k in np.flatnonzero(travel_terrain(stage)==terrain.WATER)),
                       PLACES)


def territory():
    if EVENTS and EVENTS.patches:
        return land.variants(tuple(land_layout(i) for i in stages()), EVENTS.schedule)
    return land_layout().buffers


def territory_metadata():
    return dict(mines_yx=MINES, resource_order=land.RESOURCE_KINDS,
                base_income=land.base_income(FACTION), mine_income=land.MINE_INCOME,
                resource_cap=land.MAX_RESOURCE, capital_growth=land.CAPITAL_GROWTH,
                enemy_territory_sources=[dict(position=PLACES[MIZRAEL],footprint=sorted(EMPIRE),
                                                  growth=land.CAPITAL_GROWTH)] if EMPIRE else [],
                starting_foreign_land=len(EMPIRE), city_growth=[land.CITY_GROWTH[c.level] for c in CITIES],
                starting_land=len(CAPITAL), land_orders=land_layout().buffers["land_counts"].tolist(),
                city_levels=[c.level for c in CITIES],city_growth_by_level=land.CITY_GROWTH,
                city_bonus_by_level=land.CITY_BONUS, city_costs=city_prices(), temple_cost=ACADEMY.temple)


def city_prices():
    divisor=roster.LORDS[ACADEMY.lord]["city_cost_divisor"]
    return tuple(g//divisor for g in land.CITY_COST)


DRAGONS=len(PATROLS)
MASTER=DRAGONS+len(DRAGON_ROWS)
ELITE=MASTER+1
CITY_FIRST=ELITE+1
RUIN_FIRST=CITY_FIRST+2
MIZRAEL=RUIN_FIRST+2
assert len(PLACES)==MIZRAEL+1
SQUADS=tuple(sorted(PATROLS,key=danger))+DRAGON_ROWS+(MASTER_ROW,ELITE_ROW)+CITY_GUARDS+RUIN_ROWS+((3001,),)+GARRISONS
CAMPS=tuple((*p,r) for p,r in zip(PLACES,SQUADS))
ENEMIES=tuple(squad(q) for q in SQUADS)
assert {n for i,row in enumerate(SQUADS) if i!=MIZRAEL for n in row}==KINDS
REGIONS=((0,12),(12,30),(30,48),(48,DRAGONS),(DRAGONS,MASTER))
VETERAN_LEVEL=3
GOALS=PLACES+CHESTS+(HOME,COUNTER[-1],LESSONS[-1],HIRES[-1])
GOAL_COUNT=len(GOALS)
RANK_GROUPS=(*REGIONS,(len(CAMPS),len(CAMPS)+2),(len(CAMPS)+3,len(CAMPS)+5))
assert all(0<b-a<=32 for a,b in RANK_GROUPS) and len(PLACES)<128


def destination_ranks(dist, preferences=None):
    """Rank the visible destinations for each compass input.

    The default policy uses distance only. An optional learned additive cost
    for each patrol adjusts priorities within that same sector. Paths through
    obstacles, action masks, chests and all encounter stats stay identical.
    """
    if preferences is not None:
        bias=np.asarray(preferences,np.float32)
        if bias.shape!=(REGIONS[-1][1],) or not np.isfinite(bias).all():
            raise ValueError("Invalid patrol preference vector")
    ranks=np.zeros((N,len(RANK_GROUPS),5),np.uint32)
    for j,(a,b) in enumerate(RANK_GROUPS):
        cost=dist[a:b,:N].T
        if preferences is not None and j<len(REGIONS):
            cost=cost+bias[a:b]
        order=np.argsort(cost,axis=1,kind="stable")
        rank=np.argsort(order,axis=1)
        for i in range(5):
            ranks[:,j,i]=(((rank&(16>>i))==0)*(1<<np.arange(b-a))).sum(1)
    return ranks
# Includes the approved one-cell and two-cell summoning tables for each caster.
SUMMONERS=tuple(v.number for v in UNITS if v.number and v.level==source(v.number)["level"]
                and source(v.number)["attack_class"]==17)
SUMMONS={n:tuple(ID[k] for k in source(n)["summon_pool"]) for n in SUMMONERS}

# Keep the original patrol layout fixed. Removing the capital before
# locations() would reshuffle the random placement of every other army.
MAP_NAMES = {"mizrael": "Mizrael", "beast": "Beast Map"}
MAP = "mizrael"
_ORIGINAL_PLACES, _ORIGINAL_SQUADS = PLACES, SQUADS
_ORIGINAL_WALLS, _IMPERIAL_AREA, _CAPITAL_BONUS = BLOCKED, EMPIRE, EMPIRE_ARMOR
BEAST_SITE = (12, 41)

def select_map(name, events=None):
    """Reserve new field slots before the dragons. The original patrols never move."""
    global EVENTS, DRAGONS, MASTER, ELITE, CITY_FIRST, RUIN_FIRST, MIZRAEL
    global REGIONS, RANK_GROUPS, GOAL_COUNT
    global MAP, PLACES, SQUADS, CAMPS, ENEMIES, GOALS, BLOCKED, EMPIRE, EMPIRE_ARMOR
    global GUARDIAN_KEY, UNITS, NUM, ID
    if name not in MAP_NAMES:
        raise ValueError(f"Unknown campaign map: {name}")
    if name == MAP and EVENTS is events:
        return
    PLACES, SQUADS = _ORIGINAL_PLACES, _ORIGINAL_SQUADS
    BLOCKED, EMPIRE, EMPIRE_ARMOR = _ORIGINAL_WALLS, _IMPERIAL_AREA, _CAPITAL_BONUS
    UNITS, NUM, ID, GUARDIAN_KEY = roster.UNITS, roster.NUM, roster.ID, roster.GUARDIAN_KEY
    if name == "beast":
        BLOCKED = BLOCKED - EMPIRE
        EMPIRE, EMPIRE_ARMOR = frozenset(), 0
        PLACES = PLACES[:-1] + (BEAST_SITE,)
        SQUADS = SQUADS[:-3] + ((8004,),) + SQUADS[-2:]
        # The two mission opponents are mutually exclusive. Reuse the
        # dedicated catalogue slot so all playable rank IDs remain stable.
        NUM, ID = NUM.copy(), ID.copy()
        slot = NUM.pop(3001)
        del ID[GUARDIAN_KEY]
        GUARDIAN_KEY = GAME[8004]
        NUM[8004] = ID[GUARDIAN_KEY] = slot
        beast = roster.stat(8004, source(8004)["level"], slot)
        UNITS = UNITS[:slot] + (beast,) + UNITS[slot+1:]
    EVENTS = events
    base = len(PATROLS)
    if events:
        PLACES = PLACES[:base] + tuple(s["at"] for s in events.stacks) + PLACES[base:]
        SQUADS = SQUADS[:base] + tuple(s["units"] for s in events.stacks) + SQUADS[base:]
    DRAGONS = base + (len(events.stacks) if events else 0)
    MASTER = DRAGONS + len(DRAGON_ROWS)
    ELITE, CITY_FIRST, RUIN_FIRST, MIZRAEL = MASTER+1, MASTER+2, MASTER+4, MASTER+6
    CAMPS = tuple((*p, row) for p, row in zip(PLACES, SQUADS))
    REGIONS = ((0,12),(12,30),(30,48),(48,DRAGONS),(DRAGONS,MASTER))
    RANK_GROUPS = (*REGIONS,(len(CAMPS),len(CAMPS)+2),(len(CAMPS)+3,len(CAMPS)+5))
    ENEMIES = tuple(squad(q, UNITS, NUM) for q in SQUADS)
    GOALS = PLACES + CHESTS + (HOME, COUNTER[-1], LESSONS[-1], HIRES[-1])
    GOAL_COUNT = len(GOALS)
    MAP = name
    geography.cache_clear()

@lru_cache(maxsize=8)
def geography(stage=0):
    """Compute one local compass hint per (target, cell, movement profile).
    Camps and bags use radius one. City and capital gates require direct entry.
    Merchant and trainer fields terminate at the nearest of five interaction tiles.
    The compass never issues a move and never consults future battles or randomness.
    """
    blocked = walls(stage)
    layer = travel_terrain(stage)
    # Dynamically positioned stacks are checked by the episode, never baked
    # into the initial zones of control or the safe-detour costs.
    mobile = set(EVENTS.mobile) if EVENTS else set()
    static = [v for j,v in enumerate(GOALS) if j not in mobile]
    if not (len(CAMPS)==MIZRAEL+1<=94 and len(set(static))==len(static)):
        raise ValueError("Invalid camp / goal count")
    if MAP == "beast":
        if (EMPIRE or EMPIRE_ARMOR or BLOCKED & _IMPERIAL_AREA or 3001 in NUM
                or SQUADS[MIZRAEL] != (8004,) or PLACES[MIZRAEL] != BEAST_SITE):
            raise ValueError("Invalid Beast Map boss or terrain")
    elif len(EMPIRE)!=25 or EMPIRE.intersection(CAPITAL|SHOP|CAMP|set(COUNTER+LESSONS)):
        raise ValueError("Invalid Imperial capital footprint")
    if blocked.intersection(static) or any(not(0<=y<HEIGHT and 0<=x<WIDTH) for y,x in blocked):
        raise ValueError("Overlap with terrain")
    if len(CHESTS)!=len(LOOT) or len(CHESTS)!=9 or set(COUNTER+LESSONS)&BLOCKED:
        raise ValueError("Invalid pickups or inaccessible shop")
    if any(layer[cell(p)]==terrain.WATER for p in CHESTS):
        raise ValueError("A chest cannot be submerged")
    supplies=np.array(INITIAL)+np.sum(LOOT,axis=0)
    for name,q in zip(WARES,STOCK,strict=True):
        supplies[POTIONS.index(name)]+=q
    for gold,idx in RELICS:
        supplies[idx]+=1
    if np.max(supplies)>15 or len(POTIONS)>24:
        raise ValueError("Inventory overflow")
    walk = np.ones(N,bool)
    walk[[cell(p) for p in blocked]]=False
    y,x = np.divmod(np.arange(N), WIDTH)
    near = np.full((N,8),N,dtype=np.int32)
    for d,(dy,dx) in enumerate(MOVES[:8]):
        dst=(y+dy)*WIDTH+x+dx
        ok=(y+dy>=0)&(y+dy<HEIGHT)&(x+dx>=0)&(x+dx<WIDTH)&walk
        ok[ok]=walk[dst[ok]]
        near[ok,d]=dst[ok]
    for i,gate in enumerate(RUIN_GATE):
        incoming=np.isin(np.arange(N), [cell(p) for p in ENTRANCES[i]])
        assert not np.any((near==cell(gate))&~incoming[:,None])
    legal = ((near!=N)*(1<<np.arange(8))).sum(1).astype(np.uint8)
    zone=np.full(N,255,np.uint8)
    site=np.full(N,255,np.uint8)
    bags=np.zeros(N,np.uint16)
    shop_access=np.zeros(N,np.uint8)
    shop_access[[cell(p) for p in COUNTER]]=1
    trainer_access=np.zeros(N,np.uint8)
    trainer_access[[cell(p) for p in LESSONS]]=1
    merc_access=np.zeros(N,np.uint8)
    merc_access[[cell(p) for p in HIRES]]=1
    sources=np.zeros((GOAL_COUNT,N),bool)
    for j,(r,c) in enumerate(GOALS):
        src=(np.maximum(abs(r-y),abs(c-x))<=1)&walk
        if j in mobile:
            # There is no action to select an inactive template. A mountain
            # can still cover the entire destination zone in this variant.
            if not src.any():
                src = np.arange(N)==cell(HOME)
        elif j==GOAL_COUNT-1:
            src=merc_access.astype(bool)
        elif j==GOAL_COUNT-2:
            src=trainer_access.astype(bool)
        elif j==GOAL_COUNT-3:
            src=shop_access.astype(bool)
        elif j==GOAL_COUNT-4:
            src=(y==r)&(x==c)
        elif CITY_FIRST<=j<len(CAMPS) and not (MAP=="beast" and j==MIZRAEL):
            src=(y==r)&(x==c)
            site[cell((r,c))]=j
            if np.any(zone[src]!=255):
                raise ValueError("Settlement gate in a field zone")
            zone[src]=j  # direct attack only, including the Imperial capital
        elif j<len(CAMPS):
            if np.any(zone[src]!=255):
                raise ValueError("Overlapping zones")
            site[cell((r,c))]=j
            zone[src]=j
        else:
            bags[src]|=1<<(j-len(CAMPS))
        sources[j]=src
    if zone[cell(HOME)]!=255 or not all(np.any(row&(zone==255)) for row in sources[len(CAMPS):]):
        raise ValueError("No safe pickup cell")
    if any(np.any(row & ((zone!=255) | ((bags & (bags-1))!=0)))
           for row in sources[len(CAMPS)+len(GEAR_CHESTS):len(CAMPS)+len(CHESTS)]):
        raise ValueError("Treasure cache overlaps a patrol or another pickup")
    sites=shop_access|trainer_access|merc_access
    if np.any(sites & (zone!=255)) or np.any(sites & (bags!=0)) or np.any(shop_access&trainer_access):
        raise ValueError("Service site overlaps another site, battle or pickup")
    masks=np.arange(256)
    relative=np.asarray([[sum(((int(m)>>a)&1)<<i for i,a in enumerate(row)) for m in masks]
                         for row in TURN],dtype=np.uint8)
    fields,distances=paths.atlas(near,sources,zone,tuple(map(cell,RUIN_GATE)),layer,
                                legal,relative,TURN,GOALS,MOVES,WIDTH,TERRAIN=="mixed" or
                                bool(EVENTS and EVENTS.changes_costs))
    home_profile=0 if ACADEMY.flying or len(fields)==1 else 1+int(ACADEMY.skills.forest)
    field=fields[home_profile]
    bearing=((field>>13)&7).astype(np.uint8)
    dist=distances[home_profile]
    # Five bitsets encode the ranks of <=20 destinations. Filter the actual
    # remaining units from most significant bit to least. No scanning long
    # lists in a GPU thread. Stable sorting preserves all distance tie breaks.
    ranks=destination_ranks(dist)
    # Every active settlement or ruin requires a living hero.
    contacts=np.where(near==N,255,zone[np.minimum(near,N-1)])
    gates=(((contacts>=CITY_FIRST)&(contacts<=MIZRAEL))<<np.arange(8)).sum(1).astype(np.uint8)
    # A decision window just before stepping into a special encounter's
    # zone lets the player use a potion when it actually matters.
    danger=np.full(N,255,np.uint8)
    for i in (MASTER,ELITE,MIZRAEL):
        danger[(contacts==i).any(1)&(zone!=i)]=i
    return dict(blocked=~walk, legal=legal, relative=relative, near=near, zone=zone, site=site, bags=bags,
                shop=shop_access,trainer=trainer_access,merc=merc_access,gates=gates,danger=danger,
                bearing=bearing, distance=dist, field=field, traffic=fields, ranks=ranks)
