"""48x48 faction campaign. The map is fixed for the full training budget.
All enemy positions are assigned before sampling a single episode.
"""
from functools import lru_cache
import numpy as np
from frontier_map import (HOME, EMPIRE, EMPIRE_ARMOR, EMPIRE_GATE, CAPITAL, CHESTS,
    MERCHANT, TRAINER, SHOP, COUNTER, CAMP, LESSONS, site, cell, pack,
    WIDTH, HEIGHT, N, MOVES, TURN, ARTIFACT, CITIES, BLOCKED as BASE_WALLS,
    LOOT as BASE_LOOT, INITIAL as BASE_INITIAL, POTIONS as BASE_POTIONS)
from march_roster import (PLAYABLE, GUARDIAN_KEY, UNITS, NUM, ID, ACADEMIES, FACTIONS,
    KINDS, VARIANTS, GAME, LOWER, NEXT_RANK, TRAINING_PRICES, MAX_HOUSES,
    source, squad, PATROLS, DRAGON_ROWS, MASTER_ROW, ELITE_ROW,
    CITY_GUARDS, GARRISONS, RUIN_ROWS, _data)

def select_faction(faction):
    """Select the active player catalogue without changing any enemy."""
    global FACTION, ACADEMY, OFFERS, PRICES, TRANSITIONS, BUILDINGS, REQUIRES, BLOCKS
    ACADEMY=ACADEMIES[faction]
    FACTION=faction
    OFFERS,PRICES=ACADEMY.offers,ACADEMY.prices
    TRANSITIONS=ACADEMY.transitions
    BUILDINGS,REQUIRES,BLOCKS=ACADEMY.buildings,ACADEMY.requires,ACADEMY.blocks

select_faction("legions")
POTIONS = BASE_POTIONS+("swiftness","vigor","iron_skin")
INITIAL = BASE_INITIAL+(0,0,0)
LOOT = tuple(q+(0,0,0) for q in BASE_LOOT)
WARES = ("healing","invulnerability","accuracy","strength","iron_skin")
STOCK = (10,3,1,1,1)
COSTS = (150,700,450,450,800)
MERC = (30,23)
TENT, HIRES = site(MERC)
RUINS = ((9,29),(35,11))
RUIN_AREAS, ENTRANCES = zip(*(site(o) for o in RUINS))
RUIN_GATE = tuple((y+2,x+2) for y,x in RUINS)
RELICS = ((300,8),(450,9))
# Entrance tiles are action targets, never walkable after looting.
RESERVED = set(HIRES+COUNTER+LESSONS+sum(ENTRANCES,())+CHESTS+RUIN_GATE)
BLOCKED = frozenset((BASE_WALLS | TENT | RUIN_AREAS[0] | RUIN_AREAS[1]) - RESERVED)
assert len(RESERVED)==len(HIRES+COUNTER+LESSONS+sum(ENTRANCES,())+CHESTS+RUIN_GATE)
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
                if (y,x) not in BLOCKED and not any(cheb((y,x),t)<=1 for t in keep)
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
RANK_GROUPS=(*REGIONS,(len(CAMPS),len(CAMPS)+2),(len(CAMPS)+3,len(CAMPS)+5),
             (len(CAMPS)+6,len(CAMPS)+8))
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

@lru_cache(maxsize=1)
def geography():
    """Compute one local compass hint per (target, cell) with multi-source BFS.
    Camps and bags use radius one. City and capital gates require direct entry.
    Merchant and trainer fields terminate at the nearest of five interaction tiles.
    The compass never issues a move and never consults future battles or randomness.
    """
    if not (len(CAMPS)==MIZRAEL+1<192 and len(set(GOALS))==GOAL_COUNT):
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
    for gold,idx in RELICS:
        supplies[idx]+=1
    if np.max(supplies)>15 or len(POTIONS)>16:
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
    for i,gate in enumerate(RUIN_GATE):
        incoming=np.isin(np.arange(N), [cell(p) for p in ENTRANCES[i]])
        assert not np.any((near==cell(gate))&~incoming[:,None])
    legal = ((near!=N)*(1<<np.arange(8))).sum(1).astype(np.uint8)
    zone=np.full(N,255,np.uint8)
    site=np.full(N,255,np.uint8)
    bags=np.zeros(N,np.uint8)
    shop_access=np.zeros(N,np.uint8)
    shop_access[[cell(p) for p in COUNTER]]=1
    trainer_access=np.zeros(N,np.uint8)
    trainer_access[[cell(p) for p in LESSONS]]=1
    merc_access=np.zeros(N,np.uint8)
    merc_access[[cell(p) for p in HIRES]]=1
    sources=np.zeros((GOAL_COUNT,N),bool)
    for j,(r,c) in enumerate(GOALS):
        src=(np.maximum(abs(r-y),abs(c-x))<=1)&walk
        if j==GOAL_COUNT-1:
            src=merc_access.astype(bool)
        elif j==GOAL_COUNT-2:
            src=trainer_access.astype(bool)
        elif j==GOAL_COUNT-3:
            src=shop_access.astype(bool)
        elif j==GOAL_COUNT-4:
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
    sites=shop_access|trainer_access|merc_access
    if np.any(sites & (zone!=255)) or np.any(sites & (bags!=0)) or np.any(shop_access&trainer_access):
        raise ValueError("Service site overlaps another site, battle or pickup")
    # Each field is computed once on the CPU. BFS over the reverse adjacency
    # is vectorized across cells, including all targets at the same depth.
    # A ruin is a dead end for pathfinding. Reverse BFS may start on a
    # ruin, but must never plan a shortcut through a looted building.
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
        for gate in RUIN_GATE:
            valid &= near[pos]!=cell(gate)
        new=(which[:,None]*N+nei)[valid]
        queue=np.unique(new)
        a,b=np.divmod(queue,N)
        dist[a,b]=depth
    transit=walk.copy()
    transit[[cell(g) for g in RUIN_GATE]]=False
    if np.any(dist[:,:N][:,transit]==255):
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
    # The contact field is a byte, including the empty-tile sentinel 255.
    field=(relative[np.minimum(7,bearing),legal]>>1).astype(np.uint32)
    field |= bearing.astype(np.uint32)<<13
    for d in range(8):
        diff=1+dist[:,near[:,d]].astype(np.int32)-dist[:,:N]
        field |= (diff.astype(np.uint32)&3)<<(16+2*d)
    # A second bearing, with a cost for crossing a patrol footprint. This
    # static atlas does not know which camps have already been cleared.
    # It only suggests a direction. The network still chooses every step.
    # Use reverse Dijkstra with small integer edge costs, one queue per cost.
    path=np.full((GOAL_COUNT,N+1),65535,np.int32)
    path[:,:N][sources]=0
    frontier={0:np.flatnonzero(sources)}
    while frontier:
        depth=min(frontier)
        work=frontier.pop(depth)
        g,p=np.divmod(work,N)
        current=path[g,p]==depth
        for weight in (1,9):
            use=current & (((zone[p]!=255)&(zone[p]!=g))==(weight==9))
            if not np.any(use): continue
            cost=depth+weight
            src=g[use]
            to=near[p[use]]
            ok=(to!=N)&(path[src[:,None],to]>cost)
            for gate in RUIN_GATE:
                ok &= to!=cell(gate)
            new=np.unique((src[:,None]*N+to)[ok])
            if not len(new): continue
            path[new//N,new%N]=cost
            frontier[cost]=np.concatenate((frontier[cost],new)) if cost in frontier else new
    # Store the relative direction in three of the six unused field bits.
    # Prefer the ordinary compass whenever it is tied for best.
    safer=bearing.copy()
    low=np.full_like(best,1<<30)
    for d,(dy,dx) in enumerate(MOVES[:8]):
        dst=near[:,d]
        z=zone[np.minimum(dst,N-1)]
        risk=(z!=255)&(z!=np.arange(GOAL_COUNT)[:,None])
        score=(path[:,dst]+8*risk)*8192+((goals[:,0,None]-y-dy)**2+
              (goals[:,1,None]-x-dx)**2)+4096*(d!=bearing)
        take=(dst!=N)&(score<low)
        safer[take]=d
        low[take]=score[take]
    reverse=np.argsort(np.asarray(TURN),axis=1)
    alt=reverse[np.minimum(7,bearing),np.minimum(7,safer)]
    field |= alt.astype(np.uint32)<<7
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
    return dict(blocked=~walk, legal=legal, relative=relative, zone=zone, site=site, bags=bags,
                shop=shop_access,trainer=trainer_access,merc=merc_access,gates=gates,danger=danger,
                bearing=bearing, distance=dist[:,:N].copy(), field=field, ranks=ranks)
