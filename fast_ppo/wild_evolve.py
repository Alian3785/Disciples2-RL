"""Population search on S143. No demonstrations, old policy, or saved game states."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from wild_solve import Device, Host, initial, summary, genome, WIDTH, LIMIT, DAYS

# The route is a priority list of still undefeated stacks. The simulator makes
# every step and handles contacts, ambushes, city guards, spells and sieges.
ROUTE = 64
OPENINGS = [
    [28, 21, 29, 27, 24, 25, 22, 23, 26, 66, 54, 51, 52],
    [28, 21, 29, 27, 18, 16, 17, 26, 24, 25, 22, 23, 52, 51, 54],
    [26, 24, 29, 28, 21, 27, 18, 16, 17, 19, 20, 25, 22, 23],
    [29, 28, 21, 27, 18, 24, 25, 26, 52, 54, 51, 22, 23, 62],
    [28, 21, 27, 18, 29, 30, 109, 62, 61, 25, 24, 26, 52, 54],
]
MIDGAME = [
    [61, 62, 66, 114, 94, 131, 68, 64, 70],
    [54, 55, 50, 63, 150, 56, 114, 66, 68, 131, 70],
    [30, 109, 11, 14, 144, 136, 8, 1, 68, 64, 70],
]
POOL = sorted({i for route in OPENINGS+MIDGAME for i in route})
DOMAINS = [
    range(42,101,4), range(17,52), range(58,162,4), range(3,8), range(1,13), [0,1,2],
    range(450,1301,50), range(15,86,5), range(200,1901,100), [100,200,400,900,2000],
    range(0,601,50), range(0,601,50), [0,1,2], [0,1], [0,1], [3,4,5,6,7],
    [0,0,0,40,55,80,105,135,175], [0,0,0,1,2,4], [0,1,2], range(6,19), [0,1], [0,1],
    [4,5,6,7,8], [0,1,2],
    [0,0,0,0,3,6,9,12,18,24,44], [0,0,0,0,0,0,2,3], [0,1,2,3,4], [0,0,15,30,40],
    [0,1], [0,0,0,1], [0,0,20,35,50], [0,1],
    [0,600,900,1200,1550,1900],[0,1],[0,200,400,700],[0,1,3],[0,1],[0,1],[0,1],[0,100,500,2000],
    [0,1],[0,1,2],[0,1],[0,0,0,4,5],range(0,2000,250),range(300,1300,100),[0,1],[0,18,20,22],
    [0,9,13,16,22],[0,1,2],[0,1],[0,900,1650,2400],[0,1],[0,600,1200,1800],[0,1],range(16),
    [0,300,700],[0,25,40,55],[0,1,2,3],[0,650,1100],range(16),[0,1],[0,1],[0,1],
]


def set_route(x, route):
    path = list(dict.fromkeys(route))[:WIDTH-ROUTE]
    x[ROUTE:] = -1
    x[ROUTE:ROUTE+len(path)] = path


def random_member(rng):
    x = initial()
    for i, choices in enumerate(DOMAINS):
        if rng.random()<.76:
            x[i] = rng.choice(choices)
    set_route(x, OPENINGS[rng.integers(len(OPENINGS))]+MIDGAME[rng.integers(len(MIDGAME))])
    return x


def child(a, b, rng, refine=False):
    x = a.copy()
    if rng.random()<.45:
        x[:ROUTE] = np.where(rng.random(ROUTE)<.3, b[:ROUTE], a[:ROUTE])
    for _ in range(1+rng.poisson(.55 if refine else 1.65)):
        i = rng.integers(32 if refine and rng.random()<.45 else 0, ROUTE)
        x[i] = rng.choice(DOMAINS[i])
    route = [int(g) for g in x[ROUTE:] if g>=0]
    if rng.random()<.20:
        cut = rng.integers(len(route)+1)
        route = list(dict.fromkeys(route[:cut]+[int(g) for g in b[ROUTE:] if g>=0]+route[cut:]))
    for _ in range(rng.poisson(.35 if refine else 1.5)):
        k = rng.integers(5)
        if k==0 or len(route)<3:
            route.insert(rng.integers(len(route)+1), int(rng.choice(POOL)))
        else:
            i,j = rng.integers(len(route),size=2)
            if k==1:
                del route[i]
            elif k==2:
                route[i],route[j] = route[j],route[i]
            else:
                route.insert(j,route.pop(i))
    set_route(x,route)
    return x


def fitness(y, names):
    def get(key):
        return y[...,names.index(key)].astype(np.float64)
    won = get("wins")
    near = 70-get("closest")
    army = get("peak_strength")+get("hero_levels")*2+.38*np.minimum(get("field_wins"),48)
    readiness = (1.5*army+.25*near+2*np.maximum(near-45,0)
                 +12*get("defeat_177")+6*get("defeat_178")+9*get("defeat_189")
                 +6*get("defeat_188")+12*get("hero_level_4")
                 +np.minimum(get("hero_experience")/140,35)
                 +2*np.maximum(get("peak_strength")-14,0))
    progress = (35*get("shornhelm_contact")+160*get("defeat_5")
                +340*get("defeat_74")+475*get("shornhelm"))
    bosses = 180*(get("allemon_killed")+get("gumtik_killed"))
    # Wilson lower bound. Prefer a repeated successful finish over an isolated
    # win in a small batch. Progress still discriminates zero-win openings.
    n = won.shape[-1]
    rate = won.mean(axis=-1)
    lower = (rate+.5/n-np.sqrt((rate*(1-rate)+.25/n)/n))/(1+1/n)
    return (.3*readiness+.60*progress+bosses-.20*get("nights")*won).mean(axis=-1)+4200*lower


def record(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def evolve(args):
    folder = args.output
    folder.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(args.seed)
    pop = np.stack([initial()]+[random_member(rng) for _ in range(args.population-1)])
    if args.parent:
        parent = genome(json.loads(args.parent.read_text(encoding="utf-8"))["x"])
        pop[0] = parent
        for i in range(1,len(pop)*3//4):
            pop[i] = child(parent,parent,rng,args.refine)
        if args.refine:
            # Compare the parent against variants of its movement and
            # spell reserves before mutating other strategic decisions.
            for i,(spells,travel) in enumerate(((9,10),(1,10),(3,10),(9,14)),1):
                pop[i]=parent
                pop[i,[55,60]]=spells,travel
    cap = max(args.population*args.trials,4*args.validate)
    print("S143",vars(args),flush=True)
    sim = Host() if args.host else Device(cap)
    record(folder/"config.json",dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
           days=DAYS,limit=LIMIT,build="cpu" if args.host else sim.gpu.build_id))
    names = sim.names
    def run(x, n, seed):
        if args.host:
            y = np.stack([sim.play(z,n,seed) for z in x])
        else:
            y = sim.play(x,n,seed)
        if y[...,names.index("invalid")].any() or y[...,names.index("illegal_service")].any():
            raise RuntimeError("Attempted illegal action")
        return y
    start = time.perf_counter()
    total = victories = episodes = 0
    leader = None
    best = -np.inf
    for g in range(args.generations):
        if args.incubus:
            pop[:,5]=1
        seed = int(rng.integers(1<<30))
        y = run(pop,args.trials,seed)
        f = fitness(y,names)
        keep = max(4,args.population//8)
        elite = np.argsort(-f,kind="stable")[:keep]
        total += int(y[...,:2].sum())
        victories += int(y[...,3].sum())
        episodes += int(y[...,3].size)
        if y[...,3].any() and not (folder/"first-win.json").exists():
            i,j = np.argwhere(y[...,3])[0]
            record(folder/"first-win.json",dict(x=pop[i].tolist(),seed=seed,index=int(j),generation=g))
        if args.recheck:
            trial_seed = seed ^ 0x40000000
            confirm = run(pop[elite],2*args.trials,trial_seed)
            joint = np.concatenate((y[elite],confirm),axis=1)
            f[elite] = fitness(joint,names)
            total += int(confirm[...,:2].sum())
            victories += int(confirm[...,3].sum())
            episodes += int(confirm[...,3].size)
            elite = elite[np.argsort(-f[elite],kind="stable")[:max(4,keep//2)]]
        if g%args.interval==0 or g==args.generations-1:
            finalists = pop[elite[:4]].copy()
            if leader is not None:
                finalists[-1] = leader
            check = run(finalists,args.validate,args.seed+1200000000)
            if check[...,3].any() and not (folder/"validation-win.json").exists():
                i,j = np.argwhere(check[...,3])[0]
                record(folder/"validation-win.json",dict(x=finalists[i].tolist(),seed=args.seed+1200000000,
                                                        index=int(j),generation=g))
            vf = fitness(check,names)
            idx = np.argmax(vf)
            if vf[idx]>best:
                best = float(vf[idx])
                leader = finalists[idx].copy()
                rec = dict(x=leader.tolist(),generation=g,score=best,validation=summary(check[idx],names),
                           days=DAYS,limit=LIMIT,seed=args.seed,device="cpu" if args.host else sim.gpu.name,
                           validation_seed=args.seed+1200000000,validation_size=args.validate)
                record(folder/"elite.json",rec)
                record(folder/f"gen-{g:04d}.json",rec)
            v = rec["validation"]
            print(f"{g:4} {total/1e6:.2f}M {time.perf_counter()-start:.1f}s"
                  f" score={best:.1f} duke={v['field_wins']} lvl={v['hero_levels']} day={v['day']}"
                  f" dist={v['closest']}/{v['best']} city={v['shornhelm']} bosses={v['allemon_killed']}/{v['gumtik_killed']}"
                  f" wins={v['wins']} cumulative={victories}",flush=True)
        line = dict(generation=g,seed=seed,seconds=time.perf_counter()-start,decisions=total,
                    victories=victories,episodes=episodes,top_score=float(f[elite[0]]),
                    best_validation=best,validation=rec["validation"])
        with (folder/"progress.jsonl").open("a",encoding="utf-8") as file:
            print(json.dumps(line),file=file)
        next_pop = [leader]+list(pop[elite])
        while len(next_pop)<args.population:
            if rng.random()<.06:
                next_pop.append(random_member(rng))
            else:
                a,b = rng.choice(elite,size=2)
                next_pop.append(child(pop[a],pop[b],rng,args.refine))
        pop = np.stack(next_pop)
    record(folder/"result.json",dict(**rec,training=line))
    if not args.host:
        sim.gpu.close()


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--parent",type=Path)
    p.add_argument("--seed",type=int,default=173)
    p.add_argument("--population",type=int,default=64)
    p.add_argument("--trials",type=int,default=32)
    p.add_argument("--validate",type=int,default=256)
    p.add_argument("--interval",type=int,default=5)
    p.add_argument("--generations",type=int,default=120)
    p.add_argument("--host",action="store_true")
    p.add_argument("--incubus",action="store_true",help="Search the Incubus branch")
    p.add_argument("--recheck",action="store_true",help="Play two extra batches before breeding elites")
    p.add_argument("--refine",action="store_true",help="Fewer mutations around an established route")
    args = p.parse_args()
    if args.population<8 or min(args.trials,args.validate,args.interval,args.generations)<1:
        p.error("Need a population of at least eight and positive budgets")
    if not args.host and (args.trials%32 or args.validate%32):
        p.error("Use full warps for both batches")
    evolve(args)


if __name__=="__main__":
    cli()
