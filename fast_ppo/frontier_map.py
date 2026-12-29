"""Static data for the 48x48 field. Coordinates are (row, column), zero based.

Only the project's unit data is read. No game code, JAX or ML frameworks are imported.
The CUDA simulator receives integer records and a distance field, never an action script.
"""
from functools import lru_cache
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scenario import MOVES

WIDTH = HEIGHT = 48
N = WIDTH * HEIGHT
HOME = (23, 23)
EMPIRE_GATE = (14, 41)
EMPIRE = frozenset((EMPIRE_GATE[0]-i, EMPIRE_GATE[1]+j) for i in range(5) for j in range(-2,3))
EMPIRE_ARMOR = 50  # number_grid_territory.CAPITAL_ARMOR
GUARDIAN_KEY = "g000uu3001"
CAPITAL = frozenset((y, x) for y in range(19,24) for x in range(21,26))
# One nibble per item. The maximal combined supply of each kind fits in 15.
POTIONS = ("healing","restoration","ointment","life","invulnerability","accuracy","strength","speed")
INITIAL = (3, 3, 1, 3, 0, 0, 0, 0)
CHESTS = ((10,25), (37,18), (26,15), (7,5), (40,43), (30,8), (9,37), (24,30))
LOOT = (
    (1,2,1,2,0,0,0,0), (0,1,3,2,0,0,0,0), (0,0,0,0,0,0,0,0),
    (0,0,0,0,1,0,0,0), (0,0,0,0,1,0,0,0), (0,0,0,0,0,1,0,0),
    (0,0,0,0,0,0,1,0), (0,0,0,0,0,0,0,1),
)
def site(anchor):
    y,x=anchor
    footprint=frozenset((y+i,x+j) for i in range(3) for j in range(3))
    access=tuple((y+i,x+j) for i,j in ((1,3),(2,3),(3,1),(3,2),(3,3)))
    return footprint,access

MERCHANT, TRAINER = (17,6), (17,15)
SHOP, COUNTER = site(MERCHANT)
CAMP, LESSONS = site(TRAINER)
WARES = ("healing","invulnerability","accuracy")
STOCK = (10,3,1)
COSTS = (150,700,450)
ARTIFACT = "bethrezens_claw"
CATALOGUE = Path(__file__).resolve().parents[1] / "stoix/envs/data/units.json"

_data = json.loads(CATALOGUE.read_text(encoding="utf-8-sig"))
MASTER_POOL = tuple(_data["occultmaster"]["summon_pool"])

# Compact indices shared with frontier.cu. Units 1..7 are the Duke's levels.
KEYS = (
    "possessed","berserker","dark_paladin","infernal_knight",
    "cultist","warlock","witch","demonologist","doppelganger","sorceress",
    "pandemoneus","incubus","succubus","modeus",
    "g000uu0055","g000uu0056","g000uu0167",
    "reference_g000uu0057","reference_g000uu0058","reference_g000uu0059","reference_g000uu0061",
    "g000uu0069","goblin","squire","orc","goblin_archer","knight","titan","g000uu0038",
    "g000uu5040","g000uu5132","g000uu6012","g000uu5116","g000uu5123","paladin",
    "defender_of_faith","g000uu5012","g000uu5014","g000uu6015","g000uu5358","g000uu5295",
    "g000uu0181","g000uu8039","g000uu6005","g000uu5120","g000uu5121","g000uu5122","g000uu5119",
    "occultmaster","archer","acolyte",
    *(key for key in MASTER_POOL if key!="g000uu0181"),  # dracolich is already in the roster
    GUARDIAN_KEY,
)
OFFERS = (8,12,22,29,25)
PRICES = (50,60,80,300,100)
GLYPHS = dict(zip("gs oak tvbcwTDpFOKHEdlUhWBLR".replace(" ", ""),range(30,56),strict=True),
              G=22, M=23, X=24, Q=56, A=57, C=58, Z=8+KEYS.index(GUARDIAN_KEY))

class Unit(NamedTuple):
    key: str
    name: str
    level: int
    hp: int
    damage: int
    accuracy: int
    armor: int
    initiative: int
    role: int  # 0 sword, 1 ranged, 2 area, 3 healer
    size: int
    exp: int
    threshold: int
    heal: int
    revive: int
    regen: int
    fire: bool
    fire_immune: bool
    fire_ward: bool
    mind_ward: bool

def catalogue():
    data = _data
    units = [Unit("", "—", *([0]*17))]
    for key in ["duke"]*7 + list(KEYS):
        v = data[key]
        unit = Unit(key, v["name"], v["level"], v["max_hp"], v["damage"], v["accuracy"],
                    v["armor"], v["initiative"], {"melee":0,"ranged":1,"area":2,"healer":3}[v["role"]],
                    v["size"], v["exp_kill"], v["exp_required"], v["heal_gold_per_hp"],
                    v["revive_gold"], v["regeneration"], v["attack_type"]=="fire",
                    "fire" in v["immunities"], "fire" in v["protections"], "mind" in v["protections"])
        if key == "duke":
            n = len(units)-1
            unit = unit._replace(level=n+1, hp=unit.hp+15*n, damage=unit.damage+10*n+22*(n>=4),
                                 accuracy=unit.accuracy+n, armor=20*(n>=3), exp=unit.exp+6*n,
                                 threshold=unit.threshold+500*n)
        units.append(unit)
    for i, cost in zip(OFFERS, PRICES, strict=True):
        if int(data[units[i].key]["recruit_cost"][1:5]) != cost:
            raise ValueError(f"Recruitment cost changed for {units[i].name}")
    return tuple(units)

UNITS = catalogue()
ID = {u.key:i for i,u in enumerate(UNITS)}
SMALL_POOL, LARGE_POOL = (tuple(ID[key] for key in MASTER_POOL if _data[key]["size"]==size)
                          for size in (1,2))
# Temporary level loss from a Wight uses the target's previous form.
LOWER = tuple(ID.get(_data[u.key]["lower_form"],0) if u.key else 0 for u in UNITS)

def training_prices():
    prices=json.loads(CATALOGUE.with_name("training_prices.json").read_text(encoding="utf-8-sig"))
    result=[0]
    for v in UNITS[1:]:
        native,bound,base,early,late=prices[_data[v.key]["game_id"].lower()]
        first=max(0,min(v.level,bound)-native)
        last=max(0,v.level-max(native,bound))
        result.append(base+first*early+last*late)
    if not all(4<=cost<=7 for cost in result[1:30]):
        raise ValueError("Trainer prices no longer fit the party observation")
    return tuple(result)

TRAINING_PRICES=training_prices()

# Guards and garrison occupy the same gate. Each row is a separate fight.
class City(NamedTuple):
    name: str
    gate: tuple[int,int]
    level: int
    guard: str
    garrison: str

CITIES = (City("Пепельный дозор",(14,16),1,"-s-/-A-","-s-"),
          City("Каменная застава",(32,31),3,"ks-/-C-","s-s/-A-"))

# Front slots 0..2, rear slots 3..5. A large unit has a single anchor.
# A slash introduces an optional rear row. Compact target ids refer to
# actual fighters, not to the sprite's physical width.
CAMPS = (
    # New recruits and local patrols
    (26,21,"-o-"),(26,26,"-o-"),(22,17,"gsg"),(22,29,"ss-"),
    (30,17,"-o-"),(30,29,"-o-"),(16,19,"-o-"),(16,27,"-o-"),
    # Veterans and giants
    (16,13,"-v-"),(16,33,"gt-"),(21,11,"-b-"),(21,35,"-w-"),
    (27,10,"-c-"),(27,36,"gvg"),(32,11,"-v-"),(32,35,"-w-"),
    (35,16,"gbg"),(35,23,"gc-"),(35,30,"-w-"),(11,13,"-v-"),
    (11,19,"gcg"),(11,30,"gw-"),(11,35,"-c-"),
    # Heavy patrols, including armored front lines and rear archers
    (6,14,"gTg"),(6,20,"vkg"),(6,27,"gOg"),(6,33,"-p-/-a-"),
    (13,7,"-O-/-a-"),(22,6,"-T-"),(31,6,"-F-"),(39,11,"-K-"),
    (40,23,"-G-"),(39,34,"-H-"),(29,41,"-M-"),(17,41,"-d-"),
    # Outer border
    (3,7,"-E-"),(3,38,"-X-"),(8,40,"-l-"),(13,45,"gEg"),
    (19,45,"-U-"),(25,45,"-l-/a--"),(31,45,"gX-"),
    (37,42,"-E-"),(42,38,"-d-/--a"),
    (45,31,"-l-"),(45,24,"-h-"),(45,16,"d-g"),(44,9,"-X-"),
    (39,5,"-l-"),(34,2,"-E-"),(27,2,"-U-"),(19,2,"-d-"),(11,2,"-l-"),
    (2,18,"-l-"),(2,29,"-E-"),
    # Four corner guardians. Green dragon in the south-east.
    (45,45,"-D-"),(45,2,"-W-"),(2,2,"-B-"),(2,45,"-L-"),
    # A lone summoner, the elite squad, then the two city gates.
    (6,8,"---/-Q-"), (44,41,"vHv/-h-"),
    *((*city.gate,city.guard) for city in CITIES),
    (*EMPIRE_GATE,"-Z-"),  # lone Imperial guardian, center of the front row
)
REGIONS = ((0,8), (8,23), (23,35), (35,55), (55,59))
DRAGONS, MASTER = REGIONS[-1]
# Reporting threshold only. Any party may initiate the elite fight.
VETERAN_LEVEL = 3
ELITE, CITY_FIRST = MASTER+1, MASTER+2
MIZRAEL = CITY_FIRST+len(CITIES)
SQUADS = tuple(c[2] for c in CAMPS)+tuple(city.garrison for city in CITIES)
PLACES = tuple(c[:2] for c in CAMPS)
GOALS = PLACES + CHESTS + (HOME,COUNTER[-1],LESSONS[-1])
GOAL_COUNT = len(GOALS)
RANK_GROUPS = (*REGIONS,(len(CAMPS),len(CAMPS)+2),(len(CAMPS)+3,len(CAMPS)+5),
               (len(CAMPS)+6,len(CAMPS)+8))

def squad(glyphs):
    front, _, back = glyphs.partition("/")
    back = back or "---"
    if len(front)!=3 or len(back)!=3:
        raise ValueError(glyphs)
    result = []
    for pos, letter in enumerate(front+back):
        if letter=="-":
            continue
        idx = GLYPHS[letter]
        if UNITS[idx].size==2 and (pos>=3 or back[pos]!="-"):
            raise ValueError(f"Occupied second cell in {glyphs}")
        result.append((idx,pos))
    if not 1<=len(result)<=6:
        raise ValueError(glyphs)
    return tuple(result)

ENEMIES = tuple(squad(q) for q in SQUADS)

def obstacles():
    # Cliffs and ruins leave gaps for crossing the river valleys. The gate
    # at HOME is the only walkable tile of the 5x5 capital.
    out = set(CAPITAL-{HOME}) | set(EMPIRE-{EMPIRE_GATE}) | set(SHOP) | set(CAMP)
    for y,x,length,dy,dx in (
        (4,10,6,1,0),(8,15,7,0,1),(4,24,4,1,0),(8,29,6,0,1),(4,42,5,1,0),
        (16,4,6,0,1),(10,9,4,1,0),(13,15,4,0,1),(13,21,6,0,1),
        (15,23,3,1,0),(13,31,5,0,1),(11,38,7,1,0),(15,43,4,0,1),
        (18,14,4,1,0),(19,31,5,1,0),(24,4,6,0,1),(24,12,4,0,1),
        (25,19,4,1,0),(25,28,4,1,0),(24,33,5,0,1),(22,39,5,1,0),
        (28,4,3,1,0),(30,12,3,0,1),(30,20,7,0,1),(28,33,3,1,0),
        (32,38,5,0,1),(34,8,7,0,1),(35,20,4,1,0),(34,27,5,1,0),
        (36,34,6,0,1),(39,7,4,1,0),(40,14,5,0,1),(42,21,6,0,1),
        (40,28,5,0,1),(41,41,5,0,1),(43,35,3,1,0)
    ):
        out.update((y+dy*i,x+dx*i) for i in range(length))
    return frozenset(out)

BLOCKED = obstacles()

def cell(p):
    return p[0]*WIDTH+p[1]

def pack(values, bits):
    return sum(int(a)<<(i*bits) for i,a in enumerate(values))

# Each world action is a turn relative to the compass (0 = forward,
# 1 = clockwise 45 degrees, etc.). This is a permutation of all eight
# real directions, so a detour or a reversal is always selectable.
RING = (1, 2, 4, 7, 6, 5, 3, 0)
TURN = tuple(tuple(RING[(RING.index(d)+t)%8] for t in range(8)) for d in range(8))

@lru_cache(maxsize=1)
def geography():
    """Compute one local compass hint per (target, cell) with multi-source BFS.
    Camps and bags use radius one. City and capital gates require direct entry.
    Merchant and trainer fields terminate at the nearest of five interaction tiles.
    The compass never issues a move and never consults future battles or randomness.
    """
    if not (len(CAMPS)==MIZRAEL+1<=64 and len(set(GOALS))==GOAL_COUNT):
        raise ValueError("Invalid camp / goal count")
    if len(EMPIRE)!=25 or EMPIRE.intersection(CAPITAL|SHOP|CAMP|set(COUNTER+LESSONS)):
        raise ValueError("Invalid Imperial capital footprint")
    if BLOCKED.intersection(GOALS) or any(not(0<=y<HEIGHT and 0<=x<WIDTH) for y,x in BLOCKED):
        raise ValueError("Overlap with terrain")
    if len(CHESTS)!=len(LOOT) or len(CHESTS)>8 or set(COUNTER+LESSONS)&BLOCKED:
        raise ValueError("Invalid pickups or inaccessible shop")
    supplies=np.array(INITIAL)+np.sum(LOOT,axis=0)
    for name,q in zip(WARES,STOCK,strict=True):
        supplies[POTIONS.index(name)]+=q
    if np.max(supplies)>15 or len(POTIONS)!=8:
        raise ValueError("Inventory overflow")
    walk = np.ones(N,bool)
    walk[[cell(p) for p in BLOCKED]]=False
    y,x = np.divmod(np.arange(N), WIDTH)
    near = np.full((N,8),N,dtype=np.int32)
    for d,(dy,dx) in enumerate(MOVES[:8]):
        dst=(y+dy)*WIDTH+x+dx
        ok=(y+dy>=0)&(y+dy<HEIGHT)&(x+dx>=0)&(x+dx<WIDTH)&walk
        ok[ok]=walk[dst[ok]]
        near[ok,d]=dst[ok]
    legal = ((near!=N)*(1<<np.arange(8))).sum(1).astype(np.uint8)
    zone=np.full(N,255,np.uint8)
    site=np.full(N,255,np.uint8)
    bags=np.zeros(N,np.uint8)
    shop_access=np.zeros(N,np.uint8)
    shop_access[[cell(p) for p in COUNTER]]=1
    trainer_access=np.zeros(N,np.uint8)
    trainer_access[[cell(p) for p in LESSONS]]=1
    sources=np.zeros((GOAL_COUNT,N),bool)
    for j,(r,c) in enumerate(GOALS):
        src=(np.maximum(abs(r-y),abs(c-x))<=1)&walk
        if j==GOAL_COUNT-1:
            src=trainer_access.astype(bool)
        elif j==GOAL_COUNT-2:
            src=shop_access.astype(bool)
        elif j==GOAL_COUNT-3:
            src=(y==r)&(x==c)
        elif CITY_FIRST<=j<len(CAMPS):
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
    sites=shop_access|trainer_access
    if np.any(sites & (zone!=255)) or np.any(sites & (bags!=0)) or np.any(shop_access&trainer_access):
        raise ValueError("Service site overlaps another site, battle or pickup")
    # Each field is computed once on the CPU. BFS over the reverse adjacency
    # is vectorized across cells, including all targets at the same depth.
    dist=np.full((GOAL_COUNT,N+1),255,np.uint8)
    dist[:,:N][sources]=0
    queue=np.flatnonzero(sources)
    adj=np.where(near==N,0,near)
    for depth in range(1,WIDTH+HEIGHT):
        if queue.size==0:
            break
        which, pos = np.divmod(queue,N)
        nei=adj[pos]
        valid=(near[pos]!=N)&(dist[which[:,None],nei]==255)
        new=(which[:,None]*N+nei)[valid]
        queue=np.unique(new)
        a,b=np.divmod(queue,N)
        dist[a,b]=depth
    if np.any(dist[:,:N][:,walk]==255):
        raise ValueError("Disconnected map")
    bearing=np.full((GOAL_COUNT,N),255,np.uint8)
    # Break shortest-path ties by geometric proximity, not by an absolute
    # north/west bias. Ignore units in this static field; actual ZOC is dynamic.
    goals=np.array(GOALS,dtype=np.int32)
    best=np.full((GOAL_COUNT,N),1<<30,np.int32)
    for d,(dy,dx) in enumerate(MOVES[:8]):
        geo=(goals[:,0,None]-y-dy)**2+(goals[:,1,None]-x-dx)**2
        value=dist[:,near[:,d]].astype(np.int32)*4096+geo
        better=(near[:,d]!=N)&((bearing==255)|(value<best))
        best[better]=value[better]
        bearing[better]=d
    if np.any((bearing[:,walk]==255)):
        raise ValueError("Stranded cells")
    masks=np.arange(256)
    relative=np.asarray([[sum(((int(m)>>a)&1)<<i for i,a in enumerate(row)) for m in masks]
                         for row in TURN],dtype=np.uint8)
    # One packed read supplies the static part of the movement observation.
    # Bit 0 of every relative mask is 1 (the compass points to a legal tile).
    # Contact uses the full zone byte at the forward cell. With 64 goals,
    # a six-bit value would alias an empty step with the Imperial guardian.
    field=(relative[np.minimum(7,bearing),legal]>>1).astype(np.uint32)
    field |= bearing.astype(np.uint32)<<13
    for d in range(8):
        diff=1+dist[:,near[:,d]].astype(np.int32)-dist[:,:N]
        field |= (diff.astype(np.uint32)&3)<<(16+2*d)
    # Five bitsets encode the ranks of <=20 destinations. Filter the actual
    # remaining units from most significant bit to least. No scanning long
    # lists in a GPU thread. Stable sorting preserves all distance tie breaks.
    ranks=np.zeros((N,len(RANK_GROUPS),5),np.uint32)
    for j,(a,b) in enumerate(RANK_GROUPS):
        order=np.argsort(dist[a:b,:N].T,axis=1,kind="stable")
        rank=np.argsort(order,axis=1)
        for i in range(5):
            ranks[:,j,i]=(((rank&(16>>i))==0)*(1<<np.arange(b-a))).sum(1)
    # Two bits encode no gate, each of two cities, or the Imperial gate.
    contacts=np.where(near==N,255,zone[np.minimum(near,N-1)])
    gates=((contacts==CITY_FIRST)+2*(contacts==CITY_FIRST+1)+3*(contacts==MIZRAEL)).astype(np.uint32)
    gates=(gates<<(2*np.arange(8))).sum(1).astype(np.uint16)
    # A decision window just before stepping into a special encounter's
    # zone lets the player use a potion when it actually matters.
    danger=np.full(N,255,np.uint8)
    for i in (MASTER,ELITE,MIZRAEL):
        danger[(contacts==i).any(1)&(zone!=i)]=i
    return dict(blocked=~walk, legal=legal, relative=relative, zone=zone, site=site, bags=bags,
                shop=shop_access,trainer=trainer_access,gates=gates,danger=danger,
                bearing=bearing, distance=dist[:,:N].copy(), field=field, ranks=ranks)
