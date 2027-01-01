"""Common S103/S143 catalogue and static eight-direction campaign geometry."""
import numpy as np

import march_land as land
import march_roster as roster
from march_events import hop_distances
from march_map import _data, terrain

MOVES = tuple((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x)
APPROACH = ((1, 3), (2, 3), (3, 1), (3, 2), (3, 3))


def number(key):
    return int(_data[key]["game_id"][-4:])


def units(scenario, *, overrides=False, mercenaries=(), field_levels=()):
    squads = scenario["enemy_rosters"]
    defender = scenario["capital_defender"]["unit"]
    labels = scenario["reference_enemy_ids"]
    wards = {}
    # Keep March's base IDs stable. Enemy IDs must fit 10 bits, so append
    # their scenario variants before the player-only numerical promotions.
    base = max(roster.NUM.values()) + 1
    rows = list(roster.UNITS[:base])
    ids = dict(roster.ID)
    for k in sorted({k for row in squads for k in row if k} | {defender, *mercenaries}):
        if k not in ids:
            ids[k] = len(rows)
            rows.append(roster.stat(number(k), _data[k]["level"], len(rows)))
    fields = {"max_hp":"hp", "damage":"damage", "initiative":"initiative", "accuracy":"accuracy", "armor":"armor"}
    def edited(v, edits):
        return v._replace(**{field:edits[k] for k,field in fields.items() if k in edits})
    if overrides:
        rows[ids[defender]] = edited(rows[ids[defender]], scenario["capital_defender"]["combat_stats"])
    enemies = []
    for i, (keys, levels, edits) in enumerate(zip(
            squads, scenario["enemy_initial_levels"], scenario["enemy_combat_stats"], strict=True)):
        army = []
        for slot, (key, level) in enumerate(zip(keys, levels, strict=True)):
            if not key:
                continue
            idx = ids[key]
            edit = edits[len(army)]
            change = overrides and ("protections" in edit or not fields.keys().isdisjoint(edit))
            if level != rows[idx].level or "max_hp" in edit or change:
                v = roster.stat(number(key), level, idx)
                if change:
                    v = edited(v, edit)
                    if "protections" in edit:
                        wards[len(rows)] = tuple(edit["protections"])
                elif "max_hp" in edit:
                    v = v._replace(hp=edit["max_hp"], damage=edit["damage"], initiative=edit["initiative"])
                idx = len(rows)
                rows.append(v)
            if rows[idx].size == 2 and (slot >= 3 or keys[slot+3]):
                raise ValueError(f"Invalid large unit in {labels[i]}")
            army.append((idx, slot))
        if not army or len(army) != len(edits):
            raise ValueError(f"Invalid formation {labels[i]}")
        enemies.append(tuple(army))
    # Field commanders who can gain levels still use 10-bit combat lanes.
    # Player-only promotions use a separate 16-bit catalogue below.
    for num, level in field_levels:
        rows.append(roster.stat(num, level, roster.NUM[num]))
    if len(rows) > 1024:
        raise ValueError("Campaign enemy catalogue exceeds the packed format")
    # Enemy-specific alterations must never become player promotions.
    variants = len(rows)
    rows.extend(roster.UNITS[base:])
    terminal = set(roster.TERMINAL)
    for key in mercenaries:
        num, idx = number(key), ids[key]
        if num in terminal:
            continue
        # A foreign mercenary has no available native evolution in this
        # academy. Keep his form, with numeric levels and the trainer tariff.
        terminal.add(num)
        level = rows[idx].level
        rows[idx] = roster.stat(num,level,idx,mercenary=True)
        rows.extend(roster.stat(num,lv,idx,mercenary=True) for lv in range(level+1,100))
    if len(rows)>65535:
        raise ValueError("Campaign unit catalogue exceeds the party format")
    lookup = {(v.number,v.level): i for i,v in enumerate(rows) if v.number in terminal and not base <= i < variants}
    for key in mercenaries:
        lookup[number(key),rows[ids[key]].level]=ids[key]
    def next_id(v):
        if v.number == 70 and v.level >= scenario["max_hero_level"]:
            return 0
        return lookup.get((v.number,v.level+1), 0)
    return (tuple(rows), ids, tuple(enemies), tuple(next_id(v) for v in rows),
            tuple(ids.get(_data[v.key]["lower_form"], 0) if v.key else 0 for v in rows), wards)


def route_directions(near, distance, routes, width, moves):
    """First distance-decreasing direction, using the original MOVES tie order.

    The value 8 means no path, 9 means the destination has been reached.
    Rows are indexed by the same tile/site IDs as salt_target on the GPU.
    """
    N=len(near)
    steps=np.full((len(distance)+len(routes),N),8,np.uint8)
    for offset,rows in ((0,distance),(len(distance),routes)):
        # Compare contiguous row slices in small batches. The edge mask also
        # filters any shifts across walls and the ends of the map rows.
        for start in range(0,len(rows),128):
            cost=rows[start:start+128]
            out=steps[offset+start:offset+start+len(cost)]
            # Lower directions overwrite later ties in MOVES order.
            for d in reversed(range(8)):
                dy,dx=moves[d]
                delta=dy*width+dx
                here=slice(max(0,-delta),min(N,N-delta))
                there=slice(max(0,delta),min(N,N+delta))
                closer=cost[:,there]<cost[:,here]
                np.copyto(out[:,here],d,where=closer & (near[here,d]<N))
            out[cost==255]=8
            out[cost==0]=9
    return steps


def field_ranks(distance, cell, places, fort, ruin_first):
    """Bit-sliced nearest-first ordering of original field stacks, 32 per word."""
    groups=(ruin_first+31)//32
    table=np.zeros((len(distance),groups,6),np.uint32)
    for j in range(groups):
        ids=[i for i in range(32*j,min(32*j+32,ruin_first)) if fort[i]<0]
        if not ids:
            continue
        values=distance[[cell(places[i]) for i in ids]].T
        # Stable ties choose the lower scenario index. Never target the same
        # tile or an inaccessible stack (including the prisoner).
        ranks=values.argsort(axis=1,kind="stable").argsort(axis=1)
        bits=np.left_shift(np.uint32(1),np.asarray(ids,np.uint32)%32)
        table[:,j,0]=((values>0)&(values<255))@bits
        for k in range(5):
            table[:,j,1+k]=((ranks & (16>>k))==0)@bits
    return table


def geography(scenario, shops_spec, *, finish=(), triggers=()):
    """Compile movement, interactions, and distance fields from the actual layout."""
    from types import SimpleNamespace
    WIDTH = HEIGHT = scenario["size"]
    N = WIDTH*HEIGHT
    def cell(pos):
        return pos[0]*WIDTH+pos[1]
    HOME = tuple(scenario["capital_position"])
    RUINS = scenario["ruins"]
    RUIN_GATE = tuple(tuple(d["entrance"]) for d in RUINS)
    RUIN_FIRST = scenario["reference_enemy_ids"].index(RUINS[0]["source_id"])
    PLACES = list(map(tuple,scenario["opponent_positions"]))
    FORTS = [tuple(c["position"]) for c in scenario["cities"]+scenario["enemy_capitals"]]
    FORT = [FORTS.index(p) if p in FORTS and i<RUIN_FIRST else -1 for i,p in enumerate(PLACES)]
    CHESTS = [c["position"] for c in scenario["chests"]]
    barriers = set(map(tuple,scenario["obstacles"])) | {tuple(m["position"]) for m in scenario["mines"]}
    barriers.update((s["position"][0]+i,s["position"][1]+j)
                    for s in (*RUINS,*shops_spec) for i in range(3) for j in range(3))

    def walkable(y,x):
        return 0<y<HEIGHT-1 and 0<x<WIDTH-1 and (y,x) not in barriers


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


    near=np.full((N,8),N,np.int32)
    movable=np.zeros(N,np.uint16)
    ground=np.zeros(N,np.uint8)
    for k,tiles in scenario["terrain"].items():
        ground[list(map(cell,tiles))]=terrain.KINDS.index(k)
    for i in range(N):
        y,x = divmod(i,WIDTH)
        if walkable(y,x):
            for d,(dy,dx) in enumerate(MOVES):
                if walkable(y+dy,x+dx):
                    near[i,d]=cell((y+dy,x+dx))
                    movable[i] |= (1<<d)
    distance = hop_distances(near, SimpleNamespace(cell=cell,RUIN_GATE=RUIN_GATE))
    origin=distance[cell(HOME)]
    # Walking stops in front of a ruin. Only the matching attack direction
    # crosses its footprint. Keep enemy pathfinding on passable cells.
    gates=np.zeros((N,8),np.uint8)
    routes=[]
    for i,s in enumerate((*RUINS,*shops_spec)):
        tiles = approaches(s)
        if not tiles or min(origin[cell(p)] for p in tiles)==255:
            raise ValueError(f"Blocked site {s['name']}")
        routes.append(distance[list(map(cell,tiles))].min(axis=0))
        if i<len(RUINS):
            y,x = RUIN_GATE[i]
            for r,c in tiles:
                gates[cell((r,c)),MOVES.index((y-r,x-c))]=1+i
    if finish:
        routes.append(distance[list(map(cell,finish))].min(axis=0))
    routes=np.stack(routes)
    position = np.zeros(N,np.uint16)
    for i,p in enumerate(PLACES[:RUIN_FIRST]):
        tile=cell(p)
        if position[tile]>>8:
            raise ValueError("More than two stacks at a starting location")
        position[tile]|=(i+1)<<(8 if position[tile] else 0)
    shops=np.zeros(N,np.uint8)
    for i,s in enumerate(shops_spec):
        shops[list(map(cell,approaches(s)))]=i+1
    forts=np.zeros(N,np.uint8)
    forts[list(map(cell,(*FORTS,HOME)))]=np.arange(1,len(FORTS)+2)
    # A mobile stack counts here only until its first movement order.
    zones=np.zeros(N,np.uint8)
    for tile in np.flatnonzero((position!=0)&(forts==0)):
        for d,(dy,dx) in enumerate(MOVES):
            zones[tile-dy*WIDTH-dx]|=1<<d
    bags=np.zeros((N,(len(CHESTS)+31)//32),np.uint32)
    for i,p in enumerate(CHESTS):
        bags[list(map(cell,region(p,1))),i//32]|=1<<(i%32)
    events=triggers
    triggers=np.zeros(N,np.uint8)
    for i,e in enumerate(events):
        c,=e["conditions"]
        if c["kind"]=="LOCATION":
            triggers[list(map(cell,region(c["position"],c["radius"])))] |= 1<<i
    return dict(salt_hops=distance,salt_routes=routes,salt_movable=movable,
                salt_next=route_directions(near,distance,routes,WIDTH,MOVES),salt_ranks=field_ranks(distance,cell,PLACES,FORT,RUIN_FIRST),
                salt_zones=zones,
                salt_entrance=gates,salt_at=position,salt_fort=forts,salt_bag=bags,
                salt_shop=shops,salt_trigger=triggers,travel_terrain=ground,
                shop_access=(shops>0).astype(np.uint8),
                trainer_access=np.zeros(N,np.uint8),merc_access=np.zeros(N,np.uint8))


def territory(scenario):
    """Initial foreign layer, one growth cursor for each owned fort."""
    WIDTH = scenario["size"]
    N = WIDTH*WIDTH
    HOME = tuple(scenario["capital_position"])
    MINES = scenario["mines"]
    MINERAL = tuple(tuple(m["position"]) for m in MINES)
    CITIES = scenario["cities"]
    dtype = np.uint32 if len(MINES)>16 else np.uint16
    water=set(map(tuple,scenario["terrain"]["water"]))
    orders,owners=land.land_layout(scenario,HOME,set(MINERAL),water)
    touch,paint = land.mine_masks(WIDTH,MINERAL,water)
    dual = bool(scenario.get("enemy_territory_sources"))
    if len(orders)!=1+len(CITIES)+int(dual) or len(MINES)>31:
        raise ValueError("Unexpected number of territory sources or mines")
    patches=[[i for i,v in enumerate(paint) if v&(1<<k)] for k in range(len(MINES))]
    claimable=orders if dual else [[i for i in order if owners[i]!=1] for order in orders]
    which=np.zeros(N,dtype)
    for i,p in enumerate(MINERAL):
        which[p[0]*WIDTH+p[1]]=1<<i
    return dict(salt_owner=np.array(owners,np.uint8),salt_mine=which,
                salt_touch=np.array(touch,dtype),
                salt_order=np.concatenate(claimable).astype(np.uint16),
                salt_cursor=np.cumsum([0,*map(len,claimable)],dtype=np.int32),
                salt_paint=np.concatenate(patches).astype(np.uint16),
                salt_patch=np.cumsum([0,*map(len,patches)],dtype=np.int32))


def route_inputs(x,legal,goal,landmark):
    """Reuse the navigation banks for the Duke. Nine outputs per choice."""
    def rows(start,size):
        f=x[start:start+size]
        f.fill(0.)
        f[:,0]=1.
        return f,np.arange(size),legal[start:start+size]

    def flags(f,col,values,n):
        f[:,col:col+n]=(values[:,None]>>np.arange(n))&1

    # REST is already available in the route menu. Never give it a second,
    # cheaper path via STEP. Keep a valid fallback for enclosed cells.
    f,q,m=rows(0,goal)
    m[:]=np.where(q&255,q&255,256)
    flags(f,1,q,8)
    f[q,9+q//256%4]=1
    flags(f,13,q>>10,3)
    # A click selects a reachable route. The route can be interrupted by
    # contact, zone control, an event, arrival or lack of movement points.
    f,q,m=rows(goal,8192)
    routes=(q&31)+32*(q&1)+2*(q&32)+128
    m[:]=1+2*routes
    flags(f,1,routes,8)
    f[q,9+q//64%4]=1
    flags(f,13,q>>8,3)  # party size, stalled, temple
    f[q,16+q//2048]=1
    f[:,20:28]=1-f[:,1:9]
    # The garrison has its own tactical head. No withdrawal in these rows.
    f,q,m=rows(landmark,2048)
    m[:]=(q&63)|64|(128*(1-((q>>6)&1)))
    flags(f,1,q,6)
    flags(f,7,q>>6,5)
    f[:,12]=(m&63)!=0
    f[:,13]=(m&63)==0
    # Remote hiring / treatment / transfer / formation, then a slot menu.
    f,q,m=rows(landmark+2048,2048)
    m[:]=1+2*(q&255)
    flags(f,1,q,8)
    flags(f,9,q>>8,3)
    f,q,m=rows(landmark+4096,2048)
    m[:]=1+2*(q&63)
    flags(f,1,q,6)
    flags(f,7,q>>6,5)
    # Merchant stock, spell shop and destination selection.
    f,q,m=rows(landmark+6144,2048)
    m[:]=1+2*(q&255)
    flags(f,1,q,8)
    f[q,9+q//256]=1.
