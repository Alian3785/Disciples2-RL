"""Spatial fields for the six DBF scenarios, including both sides of a mountain event."""
from pathlib import Path
import hashlib
from types import SimpleNamespace
import numpy as np
from campaign_map import MOVES, APPROACH
from march_events import hop_distances
from march_map import terrain
from rod_land import fort_tables, rod_tables
from stoix.envs.number_grid_land import mine_masks


def footprint(f):
    r,c=f["pos"]
    size=f.get("span", 5 if f["capital"] else 4)
    return {(r+y,c+x) for y in range(size) for x in range(size)}


def movement_tables(geo, width, moves, profiles):
    """First static steps and possible interceptors for each map stage."""
    n = width * width
    walk, distances, regions = (geo[k] for k in ("sg_walk", "sg_dist", "sg_routes"))
    terrain = geo["travel_terrain"]
    prices = np.asarray(profiles[1], dtype=np.uint8)[terrain]
    assert len(set(profiles[0])) == 1 and int(prices.max()) - int(prices.min()) < 12
    assert prices.max() < 30 and len(moves) == 8
    assert list(moves) == [(y,x) for y in (-1,0,1) for x in (-1,0,1) if y or x]
    steps = np.empty((len(walk), n + regions.shape[1], n), np.uint8)
    zones = np.zeros((len(walk), n, 8), np.uint8)
    offsets = np.array([y*width+x for y,x in moves], dtype=np.int32)
    for stage, edges in enumerate(walk):
        # A step from a to b intersects only their common neighbours.
        # Bits retain the order of the original walk(b), including ties.
        plain = geo["sg_fort"] == 0
        nearby = edges.copy()
        for i, delta in enumerate(offsets):
            ids = np.flatnonzero(edges & (1 << i))
            blocked = ids[~plain[ids + delta]]
            nearby[blocked] &= 255 ^ (1 << i)
        for i, (dy,dx) in enumerate(moves):
            common = sum(1 << k for k,(y,x) in enumerate(moves)
                         if max(abs(dy+y), abs(dx+x)) == 1)
            ids = np.flatnonzero(((edges & (1 << i)) != 0) & plain)
            dest = ids + offsets[i]
            zones[stage, ids, i] = np.where(plain[dest], nearby[dest] & common, 0)

        # Low nibble = first decreasing direction. High = least terrain
        # cost among decreasing neighbours, then the original direction.
        # Both refer to static distances only; dynamic filters run in CUDA.
        for base, matrix in ((0, distances[stage]), (n, regions[stage])):
            for start in range(0, len(matrix), 128):
                d = matrix[start:start+128]
                first = np.full(d.shape, 8, np.uint8)
                cheapest = np.full(d.shape, 255, np.uint8)
                for i, delta in enumerate(offsets):
                    here = slice(max(0, -delta), min(n, n-delta))
                    there = slice(max(0, delta), min(n, n+delta))
                    mask = (d[:, there] < d[:, here]) & ((edges[here] & (1<<i)) != 0)
                    np.minimum(first[:,here], i, out=first[:,here], where=mask)
                    np.minimum(cheapest[:,here], prices[there]*8+i, out=cheapest[:,here], where=mask)
                next_dir = first | ((cheapest & 7) << 4)
                next_dir[d == 255] = 0x88
                next_dir[d == 0] = 0x99
                steps[stage, base+start:base+start+len(d)] = next_dir
    return dict(sg_walk_next=steps, sg_crossing=zones)


def candidate_masks(board, watch):
    """Unmoved stacks use their scenario coordinates. The CUDA pass adds
    all displaced stacks, then applies the original filters in ID order.
    """
    words = (board.G + 63) // 64
    width = board.WIDTH
    cells = np.zeros((3, width, width, words), dtype=np.uint64)
    posts = np.zeros((len(board.FORTS), 2, words), dtype=np.uint64)
    for g, tile in enumerate(board.REG[:, 0]):
        if tile < 0 or board.RUIN_FIRST <= g < board.FIRST:
            continue
        y, x = divmod(int(tile), width)
        key = np.uint64(1 << (g % 64))
        for i, radius in enumerate((2, 6, 10)):
            cells[i, max(y-radius,0):y+radius+1, max(x-radius,0):x+radius+1, g//64] |= key
        for f in range(len(board.FORTS)):
            for mode in (0, 1):
                if watch[tile,mode] & (1 << f):
                    posts[f,mode,g//64] |= key
    return dict(sg_base_near=cells, sg_base_posts=posts)


def geometry(s):
    w=s["size"]
    n=w*w
    cell=lambda p:p[0]*w+p[1]
    hard=set(map(tuple,s["obstacles"]))
    hills=set(map(tuple,s["mountains"]))
    mines=[tuple(v["pos"]) for v in s["mines"]]
    removed=set()
    for e in s["events"]:
        for v in e["effects"]:
            if v["kind"]==14:
                y,x,r=s["locations"][v["loc"]]
                removed.update((a,b) for a,b in hills if max(abs(a-y),abs(b-x))<=r)
    if bool(removed)!=(s["mission"] in (4,5)):
        raise ValueError(f"{s['name']}: unexpected mountain event")
    ground=np.zeros((w,w),np.uint8)
    ownership=np.zeros((w,w),np.uint8)
    if "starting_land" in s:
        # Default supplies sparse terrain and explicit initial ownership,
        # including foreign land underneath some of the neutral towns.
        for kind,tiles in s["terrain"].items():
            for pos in tiles:
                ground[tuple(pos)]=terrain.KINDS.index(kind)
        for side,key in enumerate(("starting_land","foreign_land"),1):
            for pos in s[key]:
                ownership[tuple(pos)]=side
    else:
        row=np.array(s["terrain"],np.uint8)
        base=(row>>3)&7
        ground[1:-1,1:-1]=np.select([base==1,base==3],[terrain.FOREST,terrain.WATER],default=terrain.PLAIN)
        for z in s["roads"]:
            ground[tuple(z)]=terrain.ROAD
        ownership[1:-1,1:-1]=np.array([0,2,3,1,4,0,0,0],np.uint8)[row&7]
    forts=s["forts"]
    fields=[footprint(f) for f in forts]
    water={tuple(p) for p in np.argwhere(ground==terrain.WATER)}
    centers=[]
    fort_at=np.zeros(n,np.uint8)
    watch=np.zeros((n,2),np.uint16)
    for j,f in enumerate(forts):
        fort_at[cell(f["gate"])]=j+1
        if "starting_land" not in s:
            for p in fields[j]:
                ownership[p]=f["owner"]
        y,x=f["pos"]
        size=f.get("span", 4+int(f["capital"]))
        centers.append((y+size//2,x+size//2))
        for mode in range(2):
            radius=6 if f["capital"] else 5+mode
            for a in range(max(y-radius,1),min(y+size+radius,w-1)):
                for b in range(max(x-radius,1),min(x+size+radius,w-1)):
                    if a in (y-radius,y+size+radius-1) and b in (x-radius,x+size+radius-1):
                        continue
                    watch[a*w+b,mode]|=1<<j
    touch,paint=mine_masks(w,mines,water)
    centers_mask=np.zeros(n,np.uint32)
    # Enemy parties share discovered mine sites, never the player's chart.
    # Index masks by the actual scouting range, including recruited planters.
    radius=max(5,max(g["sight"] for g in s["groups"]))
    sight=np.zeros((radius+1,w,w),np.uint32)
    yy,xx=np.indices((w,w))
    for j,p in enumerate(mines):
        centers_mask[cell(p)]=1<<j
        y,x=abs(yy-p[0]),abs(xx-p[1])
        first=np.maximum(y,x)+((y==x)&(x>0))
        for r in range(radius+1):
            sight[r,first<=r]|=1<<j
    patches=[[i for i,v in enumerate(paint) if v&(1<<k)] for k in range(len(mines))]
    bags=np.zeros((n,3),np.uint32)
    for j,bag in enumerate(s["bags"]):
        y,x=bag["pos"]
        for a in range(y-1,y+2):
            for b in range(x-1,x+2):
                bags[a*w+b,j//32]|=1<<(j%32)
    out=dict(travel_terrain=ground.ravel(),sg_owner=ownership.ravel(),sg_watch=watch,sg_fort=fort_at,
             sg_bags=bags,sg_mine_bit=centers_mask,sg_mine_view=sight,sg_touch=np.asarray(touch,np.uint32),
             sg_paint=np.concatenate(patches).astype(np.uint16) if patches else np.zeros(1,np.uint16),
             sg_patch=np.cumsum([0,*map(len,patches)],dtype=np.int32))
    # One row per tile, followed by area objectives. Distance fields depend
    # only on public terrain, never on a hidden unit's position or strength.
    walks,matrices,nearby=[],[],[]
    occupied=set().union(*(area for area,f in zip(fields,forts) if f["owner"]))
    zones=list(s["locations"].values())
    shops=np.zeros(n,np.uint8)
    ruin_at=np.zeros(n,np.uint16)
    for stage in range(1+bool(removed)):
        mountains=hills-removed if stage else hills
        blocked=hard | mountains
        # A pass opened by a scenario event opens all land fronts too.
        soil_blocks=set(map(tuple,s["land_blocked"])) if "land_blocked" in s else mountains
        barriers=soil_blocks|water|set(mines)
        fronts=rod_tables(w,mines,soil_blocks,water,occupied)
        fronts.update(fort_tables(w,mines,centers,[barriers|(occupied-area) for area in fields]))
        can_plant=fronts["rod_base"]>=0
        if not stage:
            out.update(fronts)
        else:
            for prefix in ("rod","fort"):
                out[prefix+"_reach"] |= fronts[prefix+"_reach"]
                base,mask,start,soil=(prefix+"_"+name for name in ("base","mask","start","soil"))
                offsets=np.where(fronts[base]<0,-1,fronts[base]+len(out[start])-1)
                out[base]=np.concatenate([out[base],offsets])
                out[mask]=np.concatenate([out[mask],fronts[mask]])
                out[start]=np.concatenate([out[start],fronts[start][1:]+len(out[soil])])
                out[soil]=np.concatenate([out[soil],fronts[soil]])
        ok=np.zeros((w,w),np.bool_)
        ok[1:-1,1:-1]=True
        for p in blocked:
            ok[p]=False
        near=np.full((n,8),n,np.int32)
        walk=np.zeros(n,np.uint8)
        for y,x in np.argwhere(ok):
            p=int(y)*w+int(x)
            for k,(a,b) in enumerate(MOVES):
                if ok[y+a,x+b]:
                    near[p,k]=p+a*w+b
                    walk[p]|=1<<k
        for g in s["groups"]:
            if g["pos"] and g['id'].startswith("KC") and not ok[tuple(g['pos'])]:
                raise ValueError((s["id"],g["id"],g["pos"]))
        digest=hashlib.sha256(near.tobytes()).hexdigest()[:20]
        cache=Path(__file__).parent/".cache"/"saga"/(digest+".npy")
        if cache.exists():
            dist=np.load(cache,allow_pickle=False)
            if dist.shape!=(n,n) or dist.dtype!=np.uint8:
                raise ValueError("Invalid cached saga distances")
        else:
            dist=hop_distances(near, SimpleNamespace(cell=cell,RUIN_GATE=[]))
            cache.parent.mkdir(parents=True,exist_ok=True)
            with cache.with_suffix(".tmp").open("wb") as file:
                np.save(file,dist,allow_pickle=False)
            cache.with_suffix(".tmp").replace(cache)
        goals=[]
        def region(tiles, ok=ok, goals=goals, dist=dist):
            rows=[cell(p) for p in tiles if 0<p[0]<w-1 and 0<p[1]<w-1 and ok[p]]
            goals.append(dist[rows].min(axis=0) if rows else np.full(n,255,np.uint8))
            return rows
        for y,x,r in zones:
            region((a,b) for a in range(y-r,y+r+1) for b in range(x-r,x+r+1))
        for j,o in enumerate(s["ruins"]):
            y,x=o["pos"]
            approach=APPROACH if o["gate"]==[y+2,x+2] else ((3,0),(3,1),(3,2))
            for p in region((y+a,x+b) for a,b in approach):
                ruin_at[p]|=1<<j
        for j,o in enumerate(s["shops"]):
            y,x=o["pos"]
            for p in region((y+a,x+b) for a,b in APPROACH):
                shops[p]=j+1
        for y,x in mines:
            region((y+a,x+b) for a,b in MOVES if can_plant[(y+a)*w+x+b])
        walks.append(walk)
        matrices.append(dist)
        nearby.append(np.stack(goals))
    # Keep index products within signed int32 even on the two-layer maps.
    out.update(sg_walk=np.stack(walks),sg_dist=np.stack(matrices),sg_routes=np.stack(nearby),
               sg_shop=shops,sg_ruin=ruin_at,shop_access=(shops>0).astype(np.uint8),
               trainer_access=np.isin(shops,[j+1 for j,k in enumerate(s["shops"]) if k["kind"]=="trainer"]).astype(np.uint8),
               merc_access=np.isin(shops,[j+1 for j,k in enumerate(s["shops"]) if k["kind"]=="mercs"]).astype(np.uint8))
    return out, sorted(removed)
