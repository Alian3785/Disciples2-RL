"""An optional population search over navigation and opening preferences.

The patrol layer has one trainable additive cost per field squad. Higher
costs push a squad down the list within its sector. The terrain, eight
direction actions, legality, combat, and the victory condition are shared
with the distance-only policy. No parameters are loaded from earlier runs.
"""
import ctypes as C
from time import perf_counter as clock

import numpy as np

import march as m
import march_priors
import march_screen
from march_proposals import boost


def initial(faction):
    """Opening families for the native hire slots. All entries can mutate."""
    if faction=="empire":
        return dict(first="41010",forks=(1,1,0,1,1),lead=1,
                    reserve=11,cap=4,lesson=(1,),armor=5,strength=(1,0),speed=1,
                    before=(1,1,1),after=((2,7),)*6,market=0,opening=6,
                    relic=14,medicine=10.6,detour=0,rest=10,heal=12,cure=6,
                    field=1,save=True,hands=0)
    if faction=="elves":
        return dict(first="12010",forks=(1,1,0,0,1,1),lead=2,
                    reserve=13,cap=4,lesson=(1,4,0),armor=5,strength=(3,5),speed=1,
                    before=(1,1,(1,2)),after=((2,7),(2,7),(3,7),(7,),(7,),(7,)),
                    market=3,opening=0,relic=14,medicine=10.6,detour=14,
                    rest=10,heal=12,cure=16,field=2,save=True,hands=0)
    if faction=="mountain_clans":
        return dict(first="11221",forks=(0,1,0,0,1,1),lead=2,
                    reserve=6,cap=3,lesson=(0,1,4),armor=0,strength=(0,1),speed=1,
                    before=((6,1),1,(1,2)),
                    after=((4,2,7),(4,2,3),(2,4,7),(3,2,7),(7,),(7,)),
                    market=1,opening=6,relic=9.7,medicine=11.3,detour=14,
                    rest=10,heal=12,cure=16,field=1,save=True,hands=2)
    if faction=="undead_hordes":
        return dict(first="00111",forks=(0,0,0,0,0),lead=2,
                    reserve=11,cap=4,lesson=(1,3),armor=1,strength=(1,0),
                    accuracy=(3,4),speed=1,before=(1,1,(4,1)),
                    after=((4,2,7),(2,7),(2,7),(7,),(7,),(7,)),
                    market=3,opening=0,relic=14,medicine=10.6,detour=14,
                    rest=10,heal=12,cure=12,field=0,save=False,hands=0)
    return dict(first="01101",forks=(0,0,0,0,0),lead=1,
                reserve=9,cap=4,lesson=(1,3),armor=1,strength=(1,0),speed=1,
                before=(1,1,(1,4)),after=((4,7),)*6,
                market=1,opening=0,relic=11.2,medicine=10.6,
                detour=14,rest=10,heal=12,cure=12,field=0,save=False,hands=0)


# Additional campaign inputs. The search learns which progress category to
# expose after a given number of wins. It has no access to the combat RNG.
# A category is one input to GOAL, not a sector number or a movement order.
_BUDGET=("study_start","lesson_gold","shop_start","study_level","shop_gold")


def contexts(p):
    seq=p["progress"]
    n=len(m.board.SQUADS)
    if len(seq)>n:
        raise ValueError("Too many navigation contexts")
    return np.array((*seq,*(10,)*(n-len(seq)),*(p[k] for k in _BUDGET)),np.int32)


def planning_opening(faction):
    p=initial(faction)
    p.update(study_start=10,lesson_gold=2300,shop_start=31,study_level=5,shop_gold=2200)
    if faction=="elves":
        # Try two support units and a water archer. Start by interleaving
        # several easier encounters with each of the harder encounter types.
        p.update(first="12101",forks=(1,1,1,0,1,1),lead=2,reserve=14,cap=3,
                 lesson=(3,1,4),armor=5,strength=(3,5),speed=1,
                 before=((6,1),(5,1),(1,2)),
                 after=((2,7),(3,7),(4,2,7),(7,),(1,2,7),(2,1,7)),
                 market=4,opening=0,relic=14,medicine=10.6,detour=14,rest=6,
                 heal=12,cure=10,field=2,save=False,hands=0,iron_first=True)
        p["progress"]=((0,)*12+(1,)+(2,)*4+(3,)*9+(6,)+(3,)*4+(4,)*4+
                       (6,)+(4,)*3+(6,)+(5,)*2+(4,)*4)
    else:
        p["progress"]=tuple(i for i,k in enumerate((12,6,6,6,3,5,6,5,5,5)) for _ in range(k))
    return p


def patrol_proposal(faction):
    # Hand-set proposal distribution for the 48x48 map. The unbiased
    # distance ordering is also evaluated. Units in these groups remain
    # optional, including dragons, immunity encounters and elite patrols.
    v=np.zeros(m.board.REGIONS[-1][1],np.float32)
    if faction=="elves":
        # Begin with small formations, defer lethal back-row attacks,
        # prefer the Hugin and vampire groups in the upper sector.
        v[[0,3,1]]=(-60,-30,-15)
        v[[4,5,8,10]]=35
        v[[20,21,23]]=-30
        v[[13,15,16,18,22,24,27]]=26
        v[[30,32,34,37,39,41]]=-25
        v[[31,40,43,45,46,47]]=45
        v[[63,49,55]]=(-100,-55,-15)
        v[m.board.DRAGONS:m.board.MASTER]=(-60,-30,0,45,45)
    elif faction=="mountain_clans":
        # Distribute XP among three fighters, with the giant in training.
        # Avoid early paralysis and transformations. Favor the high-XP
        # formations in the final sector once the party has gained levels.
        v[[0,3,9,4,10,2,8,1,5]]=(-24,-20,-11,-6,-6,16,24,-1,6)
        v[[13,26,27]]=25
        v[[14,15,19,28,16]]=(-10,-10,-10,-12,-12)
        v[[30,39,41]]=-14
        v[[40,45,47]]=32
        v[[49,50,53,58,63]]=(-38,-29,-22,-12,-6)
        v[[m.board.DRAGONS,m.board.DRAGONS+2]]=(-18,40)
    return v


def plan_variation(p,rank,rng):
    """Evolve the progress encoder, budget, party, and patrol preferences."""
    def pick(*values):
        return values[rng.integers(len(values))]
    if rng.random()<.08:
        q,rank=variation(p,rank,rng)
    else:
        q=dict(p)
    rank=rank.copy()
    if rng.random()<.78:
        idx=rng.choice(len(rank),size=pick(1,2,3,4,7,12,16),replace=False)
        rank[idx]+=rng.normal(0,pick(3,5,9,16,28),len(idx))
        np.clip(rank,-110,110,out=rank)
    if rng.random()<.59:
        s=list(q["progress"])
        for _ in range(1+min(4,int(rng.exponential(.9)))):
            j=int(rng.integers(10,len(s)))
            tag=pick(2,3,3,4,4,4,5,6,8,9)
            x=rng.random()
            if x<.2 and len(s)>34:
                s.pop(j)
            elif x<.42 and len(s)<60:
                s.insert(j,tag)
            elif x<.66:
                k=int(rng.integers(max(10,j-6),min(len(s),j+7)))
                s[j],s[k]=s[k],s[j]
            else:
                s[j]=tag
        q["progress"]=tuple(s)
    if rng.random()<.5:
        changes=dict(lesson_gold=(1150,1500,1800,2100,2150,2400,2800),
                     shop_gold=(1500,1700,1800,2100,2200,2400,2650),
                     study_start=(5,10,20,25,30,34,36,39),
                     shop_start=(12,20,25,28,30,32,34,37,40,42),
                     reserve=(11,12,13,14),field=(0,1,2),detour=(12,14,16,19),
                     rest=(6,10,14),heal=(0,10,12,19),market=(4,5),
                     iron_first=(False,True),study_level=(4,5,6))
        for _ in range(1+min(3,int(rng.exponential(.9)))):
            name=pick(*changes)
            q[name]=pick(*changes[name])
    return q,rank


def propose(base, p, scale=2.):
    """Convert candidate hyperparameters to ordinary trainable actor weights."""
    first=tuple(map(int,p["first"]))
    core=dict(first=first,reserve=p["reserve"],wait=p["rest"],refill=19,
              medic=p["medicine"],relic=p["relic"],shop=16,lesson=p["lesson"][0],
              guard=p["detour"],weight=1,supply=19,hands=1,heal=p["heal"],
              cure=p["cure"],defend=0,building=12.)
    if m.board.FACTION!="legions":
        core.update(lines=sorted({j+1 for j in first}),lead_line=p["lead"],forks=p["forks"])
    w=march_priors.propose(base,core,scale=scale)

    def prior(bank,terms,retain=.0001):
        scaled=[(j,{k:scale*v for k,v in changes.items()}) for j,changes in terms]
        boost(w,bank,scaled,retain)

    # Goal contexts are observations, not a series of actions to replay:
    # recovery, study, early movement, shopping, vacancy, then win bands.
    scores={0:12,1:10,2:7,3:5,4:6,5:p["medicine"],6:p["relic"],7:15,8:1}
    goals=[(1,scores),(17,{7:45}),(18,{8:29}),(19,{p["opening"]:17,7:-26}),
           (20,{8:22}),(21,{7:29}),(22,{7:-32})]
    for j,group in enumerate((*p["before"],*p["after"])):
        group=(group,) if isinstance(group,int) else group
        prefs={7:-32}
        prefs.update({a:(55 if a!=7 else 42)-16*pos for pos,a in enumerate(group)})
        goals.append((23+j,prefs))
    prior(1,goals)
    funded,stock,study=((12,9,23),(4,13,9),(3,22,28),(14,13,10),
                        (14,22,11),(14,18,9))[p["market"]]
    landmarks=[(2,{1:3,2:2,5:19,6:16,7:17,8:4}),
               (17,{0:funded}),(18,{0:stock}),(19,{8:study})]
    if "progress" in p:
        prior(1,[(21,{7:-65,8:63})],.999)
        landmarks.extend([(20,{8:27}),(17,{0:53})])
        if "iron_first" in p:
            prior(7,[(7,{4:23,1:19,3:15 if p["iron_first"] else 20,2:14,0:-3})])
    prior(2,landmarks)
    # Discourage spending more leadership only at recruiting locations.
    if p["cap"]<5:
        prior(3,[(27+p["cap"],{7:-42})],.9999)
    if p["field"]:
        prior(3,[(20,{p["field"]:22})],.999)
    if p["hands"]:
        prior(3,[(3,{3:-35})],.9999)
    if p["save"]:
        prior(3,[(3,{2:-30})],.9999)

    def prefer(slots):
        if isinstance(slots,int):
            return {slots:34}
        return {v:40-j*7 for j,v in enumerate(slots)}

    prior(4,[(15+j,{j:9}) for j in range(6)]+[
        (30,prefer(p["armor"])),(25,prefer(p["armor"])),
        (26,prefer(p.get("accuracy",p["strength"]))),(27,prefer(p["strength"])),
        (28,prefer(p["speed"])),(29,{3:6,4:5,5:4}),(22,{1:4})])
    prior(8,[(0,prefer(p["lesson"]))])
    if p["hands"]:
        prior(13,[(5,{3:17,2:14,0:7})])
        prior(14,[(6,{0:22}),(20,{1:7,2:7}),(21,{1:5,2:5}),
                  (23,{1:22+p["hands"],2:20+p["hands"]})])
    return w


# Build the same five bit planes as destination_ranks without a Python sort
# for each candidate. Only the five patrol sectors have learnable weights.
RANKER=r"""
API void rerank(const unsigned short *dist,const float *bias) {
    for(int stage=0;stage<MAP_STAGES;stage++) for(int cell=0;cell<NCELLS;cell++) {
        for(int j=0;j<5;j++) {
            int start=j?region_end[j-1]:0, len=region_end[j]-start;
            float cost[32];
            for(int i=0;i<len;i++)
                cost[i]=float(dist[stage*FIELD_STRIDE+(start+i)*NCELLS+cell])+bias[start+i];
            unsigned planes[5]={};
            for(int i=0;i<len;i++) {
                int rank=0;
                for(int q=0;q<len;q++)
                    rank+=cost[q]<cost[i] || (q<i && cost[q]==cost[i]);
                for(int k=0;k<5;k++)
                    planes[k]|=unsigned(!(rank&(16>>k)))<<i;
            }
            for(int k=0;k<5;k++)
                ranks[RANK_STRIDE*(stage*NCELLS+cell)+j*5+k]=planes[k];
        }
    }
}
"""


def prepare():
    lib=march_screen.binary(RANKER)
    lib.rerank.argtypes=[C.c_void_p,C.c_void_p]
    lib.rerank.restype=None
    return lib


def variation(p,rank,rng):
    """Propose correlated shifts in macro preferences and individual costs."""
    def pick(*values):
        return values[rng.integers(len(values))]
    q=dict(p)
    rank=rank.copy()
    if rng.random()<.85:
        ids=rng.choice(len(rank),size=pick(1,2,4,6,9,16,24),replace=False)
        rank[ids]+=rng.normal(0,pick(3,6,12,22,32),len(ids))
        np.clip(rank,-72,72,out=rank)
    if rng.random()<.66:
        changes=dict(heal=(0,12,19),cure=(6,10,16),rest=(6,10,14),
                     market=(0,1,2,3),opening=(0,5,6),relic=(9.7,11.2,14),
                     medicine=(8.7,10.6,11.3,14),field=(0,1,2),
                     lead=(1,2,3),save=(False,True),detour=(0,14,16,19),
                     reserve=(max(5,p["reserve"]-1),min(15,p["reserve"]+1)),
                     cap=(3,4,5),lesson=((1,),(3,),(4,),(0,1,4),(1,4,0)),
                     hands=(0,2,3),armor=(0,1,3,4,5),speed=(1,3,4),
                     strength=((1,0),(0,1),(3,5),(4,5)))
        for _ in range(1+min(4,int(rng.exponential(1.3)))):
            key=pick(*changes)
            q[key]=pick(*changes[key])
    if rng.random()<.25:
        x=list(p["after"])
        x[rng.integers(len(x))]=pick((2,7),(3,2,7),(4,2,7),(3,7),(7,))
        q["after"]=tuple(x)
    if rng.random()<.12:
        x=list(p["before"])
        x[rng.integers(len(x))]=pick(1,(1,2),(1,3),(5,1),(6,1),2)
        q["before"]=tuple(x)
    if rng.random()<.12:
        key=pick("first","forks")
        values=list(p[key])
        k=rng.integers(len(values))
        if key=="first":
            values[k]=str(rng.integers(5))
            q[key]="".join(values)
        else:
            values[k]=1-values[k]
            q[key]=tuple(values)
    return q,rank


def train_routes(lib,seed,deadline,record,start):
    """Fit the navigation layer before PPO, on the same wall clock.

    Generation peers share a set of battles. Re-score finalists on fresh
    episodes before fixing one ordering for all the GPU policies. No holdout
    seeds or data from other runs are used here.
    """
    from collections import OrderedDict
    rng=np.random.default_rng(seed)
    faction=m.board.FACTION
    dist=np.ascontiguousarray([m.board.geography(t)["distance"] for t in m.board.stages()],dtype=np.uint16)
    base=rng.normal(0,.05,(m.BANKS,1536)).astype(np.float32)
    count=m.board.REGIONS[-1][1]
    planning=m.OBSERVATIONS=="planning"
    opening=planning_opening(faction) if planning else initial(faction)
    pool=[(opening,np.zeros(count,np.float32))]
    hint=patrol_proposal(faction)
    if np.any(hint):
        pool.append((opening,hint))
    if planning:
        ctx_ptr=lib.array(list(m.buffers()).index("goal_contexts"))
    mutate=plan_variation if planning else variation
    archive=[]
    cache=OrderedDict()
    steps=episodes=trials=0
    ref=march_screen.REF
    ix_wins=ref.index("wins")
    ix_damage=ref.index("mizrael_peak_damage")
    ix_arrival=ref.index("mizrael_episodes")
    ix_entry=ref.index("mizrael_first_wins")
    ix_fights=ref.index("defeated")
    ix_level=ref.index("guardian_party_levels")

    def evaluate(pair,n,key):
        nonlocal steps,episodes,trials
        p,bias=pair
        if planning:
            ctx=contexts(p)
            C.memmove(ctx_ptr,ctx.ctypes.data,ctx.nbytes)
        # Reuse the network when only the navigation input table changes.
        code=tuple((k,v) for k,v in sorted(p.items()) if k!="progress" and k not in _BUDGET)
        if code not in cache:
            if len(cache)>=100:
                cache.popitem(last=False)
            cache[code]=march_screen.actor(propose(base,p))
        lib.rerank(dist.ctypes.data,bias.ctypes.data)
        x=march_screen.samples(lib,cache[code],n,key)
        trials+=1
        steps+=int(x[:,:2].sum())
        episodes+=n
        rate=float(x[:,ix_wins].mean())
        reach=float(x[:,ix_arrival].mean())
        damage=x[:,ix_damage]
        # Search scores affect competition only, not the PPO game rewards.
        # Give partial credit to high-damage attempts before the first win.
        shape=4*reach+.18*x[:,ix_fights].mean()+.02*damage.mean()
        if faction=="mountain_clans":
            shape+=.14*np.maximum(0,damage-550).mean()+.28*np.maximum(0,damage-710).mean()
        elif faction=="elves":
            shape+=.6*x[:,ix_level].mean()+4*np.maximum(0,x[:,ix_entry]-43).mean()
            shape+=.25*np.maximum(0,damage-175).mean()
        return (float(1200*rate+shape),rate,reach,pair)

    def compare(pairs,n):
        key=int(rng.integers(1<<31))
        return sorted([evaluate(z,n,key) for z in pairs],key=lambda item:-item[0])

    gen=0
    first=clock()
    work_until=deadline-min(6.,(deadline-first)*.12)
    while gen==0 or clock()<work_until:
        gen+=1
        top=pool+[(a[3]) for a in archive[:2]]
        for _ in range(48):
            top.append(mutate(*pool[rng.integers(len(pool))],rng))
        n=16 if gen<=15 else (24 if gen<=36 else 32)
        filtered=compare(top,n)
        best=compare([a[3] for a in filtered[:10]]+pool[:2],4*n)
        pool=[a[3] for a in best[:7]]
        if gen%4==1:
            # Periodically compare on a larger sample to suppress regression.
            archive=compare([a[3] for a in archive[:3]]+pool[:3],256)[:4]
            merit,rate,reach,_=archive[0]
            print("Route",gen,"t",round(clock()-start,1),"CPU wins/arrival",
                  round(100*rate,2),round(100*reach,2),flush=True)
            record(dict(phase="routes",iteration=gen,elapsed=clock()-start,score=merit,
                        cpu_wins=rate,cpu_arrival=reach,cpu_episodes=episodes,cpu_steps=steps))
    finalists=compare([a[3] for a in archive]+pool[:4],1024)
    best=max(finalists,key=lambda row:(row[1],row[0]))
    plan,bias=best[3]
    m.set_patrol_preferences(bias)
    if planning:
        m.set_goal_contexts(contexts(plan))
    # The compact CPU update and the GPU's vectorized rank generator must
    # produce identical bit planes, down to stable distance ties.
    lib.rerank(dist.ctypes.data,bias.ctypes.data)
    expected=m.buffers()["ranks"]
    ptr=lib.array(list(m.buffers()).index("ranks"))
    if C.string_at(ptr,expected.nbytes)!=expected.tobytes():
        raise ValueError("CPU and GPU patrol preferences disagree")
    elapsed=clock()-first
    result=dict(patrol_preferences=bias.tolist(),route_plan=plan,route_seconds=elapsed,
                route_episodes=episodes,route_steps=steps,route_candidates=trials,
                route_generations=gen,route_selection_rate=best[1])
    if planning:
        result["goal_contexts"]=contexts(plan).tolist()
    record(dict(phase="route_fit",elapsed=clock()-start,seconds=elapsed,
                cpu_wins=best[1],cpu_arrival=best[2],cpu_episodes=episodes,cpu_steps=steps))
    print("Selected route",gen,"generations",round(elapsed,2),"s",round(best[1]*100,2),"%",flush=True)
    return result,base
