"""Authored March landscape and cost-aware compass fields for CUDA."""
from functools import lru_cache
import heapq
import numpy as np

from stoix.envs.number_grid_terrain_data import PLAIN, ROAD, FOREST, WATER, COSTS

# Index 0 is flight. The next four prices are on foot, then without the
# leader. Bit 0/1 of an offset within either group means clear woods/water.
def prices():
    yield (2,)*4
    for dead in (False,True):
        for clear in range(4):
            p=list(COSTS)
            if clear&1: p[FOREST]=2
            if clear&2: p[WATER]=2
            if dead:
                p[ROAD]=p[PLAIN]
                p=[v*2 for v in p]
            yield tuple(p)

PROFILES=tuple(prices())


def road(start,end,blocked,size):
    """Eight-way route between two authored junctions, avoiding walled sites."""
    queue=[(0,start)]
    distance={start:0}
    prev={}
    while queue:
        total,p=heapq.heappop(queue)
        if p==end:
            while p!=start:
                yield p
                p=prev[p]
            yield start
            return
        if total!=distance[p]:
            continue
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                y,x=n=p[0]+dy,p[1]+dx
                if n in blocked or min(y,x)<=0 or max(y,x)>=size-1:
                    continue
                # A small off-axis penalty keeps long diagonal avenues straight.
                cross=abs((x-start[1])*(end[0]-start[0])-(y-start[0])*(end[1]-start[1]))
                new=total+(14 if dx and dy else 10)+cross//4
                if new<distance.get(n,1<<30):
                    distance[n]=new
                    prev[n]=p
                    heapq.heappush(queue,(new,n))
    raise ValueError(f"No road from {start} to {end}")


@lru_cache(maxsize=2)
def landscape(size,home,cities,shop,trainer,merc,imperial,blocked,sites,armies):
    """Draw the two river valleys, woodland belts and the road network."""
    y,x=np.indices((size,size))
    layer=np.zeros((size,size),np.uint8)
    def oval(r,c,h,w):
        return ((y-r)/h)**2+((x-c)/w)**2<=1+.15*np.sin(1.7*x+.8*y)
    for grove in ((7,15,4,6),(15,10,5,6),(7,32,3,7),(18,28,5,5),(21,42,6,4),
                  (27,13,4,6),(26,35,3,6),(31,31,5,4),(40,23,6,5),(40,6,4,4),
                  (40,41,4,6),(34,21,3,4),(5,5,3,3)):
        layer[oval(*grove)]=FOREST
    rivers=(abs(x-(32.5-2.7*np.sin(y*.30)))<1.12)&(y<28)
    rivers|=(abs(y-(32+2.35*np.sin(x*.29)))<1.13)&(x<22)
    for lake in ((6,28,3,4),(18,34,4,3),(30,14,3,4),(37,19,4,3),(35,40,3,5)):
        rivers|=oval(*lake)
    layer[rivers]=WATER
    layer[[0,-1],:]=0
    layer[:,[0,-1]]=0
    for p in armies:
        if layer[p]==WATER:
            layer[p]=PLAIN
    avoid=blocked|sites
    northwest,southeast=cities
    for path in ((home,trainer,northwest,(10,16),(7,12)),(trainer,shop,(22,5)),
                 (home,(24,27),(22,30),(18,34),imperial),
                 (home,(27,25),merc,southeast,(37,33),(40,38)),
                 ((27,25),(29,19),(31,15),(35,16),(39,14)),
                 (northwest,(11,22),(11,27)),(southeast,(29,31),(25,31),(22,30))):
        for a,b in zip(path,path[1:]):
            if a in avoid or b in avoid:
                raise ValueError(f"Road endpoint inside obstacle {a} -> {b}")
            for p in road(a,b,avoid,size):
                layer[p]=ROAD
    for p in avoid|{home,imperial,*cities,shop,trainer,merc}:
        layer[p]=PLAIN
    layer.flags.writeable=False
    return layer.ravel()


def potential(near,sources,zone,gates,weights,risk):
    """Reverse Dijkstra. Entering p costs weights[p], even in reverse."""
    count,n=sources.shape
    dist=np.full((count,n+1),65535,np.int32)
    dist[:,:n][sources]=0
    frontier={0:np.flatnonzero(sources)}
    while frontier:
        depth=min(frontier)
        g,p=np.divmod(frontier.pop(depth),n)
        current=dist[g,p]==depth
        cost=weights[p]+risk*((zone[p]!=255)&(zone[p]!=g))
        for step in np.unique(cost[current]):
            use=current&(cost==step)
            value=depth+int(step)
            src=g[use]
            to=near[p[use]]
            ok=(to!=n)&(dist[src[:,None],to]>value)
            for gate in gates:
                ok &= to!=gate
            new=np.unique((src[:,None]*n+to)[ok])
            if not len(new): continue
            dist[new//n,new%n]=value
            frontier[value]=np.concatenate((frontier[value],new)) if value in frontier else new
    return dist


def atlas(near,sources,zone,gates,layer,legal,relative,turn,goals,moves,size,mixed):
    """A hint and a safer detour, both minimizing real travel points.
    No mask depends on the hint; the actor can still pick any legal step.
    """
    count,n=sources.shape
    targets=np.arange(count)[:,None]
    y,x=np.divmod(np.arange(n),size)
    goals=np.asarray(goals,np.int32)
    geometry=[]
    for dy,dx in moves[:8]:
        geometry.append((goals[:,0,None]-y-dy)**2+(goals[:,1,None]-x-dx)**2)
    reverse=np.argsort(np.asarray(turn),axis=1)
    profiles=PROFILES if mixed else PROFILES[:1]
    fields=np.zeros((len(profiles),count,n),np.uint32)
    normal=[]
    for i,prices in enumerate(profiles):
        # Remove a common divisor so the flat and flying metrics are in steps.
        scale=int(np.gcd.reduce(prices))
        weights=np.asarray(prices,np.int32)[layer]//scale
        dist=potential(near,sources,zone,gates,weights,0)
        if i<=2: normal.append(dist[:,:n].copy())
        walk=(legal!=0).copy()
        walk[list(gates)]=False
        if np.any(dist[:,:n][:,walk]==65535):
            raise ValueError("Disconnected map")
        bearing=np.zeros((count,n),np.uint8)
        best=np.full((count,n),1<<30,np.int32)
        field=fields[i]
        for d,dst in enumerate(near.T):
            score=dist[:,dst]+weights[np.minimum(dst,n-1)]
            value=score*8192+geometry[d]
            better=(dst!=n)&(value<best)
            best[better]=value[better]
            bearing[better]=d
            # 0 optimal, 1 lateral, 2 moving away. Never grant a larger
            # reward just because a single step happened to cross water.
            diff=np.where(score==dist[:,:n],0,1+(dist[:,dst]>dist[:,:n]))
            field|=diff.astype(np.uint32)<<(16+2*d)
        field|=(relative[bearing,legal]>>1).astype(np.uint32)
        field|=bearing.astype(np.uint32)<<13
        risk=8*int(prices[0])//scale
        path=potential(near,sources,zone,gates,weights,risk)
        safer=bearing.copy()
        best.fill(1<<30)
        for d,dst in enumerate(near.T):
            valid=np.minimum(dst,n-1)
            z=zone[valid]
            cost=path[:,dst]+weights[valid]+risk*((z!=255)&(z!=targets))
            score=cost*16384+geometry[d]+8192*(d!=bearing)
            better=(dst!=n)&(score<best)
            best[better]=score[better]
            safer[better]=d
        field|=reverse[bearing,safer].astype(np.uint32)<<7
    return fields,normal
