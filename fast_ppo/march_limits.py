"""Paired CPU comparison of episode limits. Frozen weights; no learner updates."""
from pathlib import Path
import argparse, json, math, hashlib
import numpy as np
from march_screen import m, actor, binary, samples, read, REF


def build(days,limit):
    m.MAX_DAYS=days
    m.LIMIT=m.MAX_MAP_STEPS=m.MAX_BATTLE_STEPS=limit
    return binary()


def summarize(x):
    wins=x[:,3]
    counts=x[:,REF.index("decision_limit")].sum()
    return dict(n=len(x),wins=int(wins.sum()),rate=float(wins.mean()),
                losses=int(x[:,4].sum()),turn_cap=int(counts),
                day_cap=int(len(x)-wins.sum()-x[:,4].sum()-counts),
                mean_defeated=float(x[:,2].mean()),others=int(x[:,REF.index("other_clear")].sum()),
                mizrael=int(x[:,REF.index("mizrael_wins")].sum()),
                days=float(x[:,5].mean()),decisions=float(x[:,:2].sum()/len(x)))


def compare(run,parent,n,seed):
    short=build(245,6200)
    long=build(360,9600)
    policy=actor(read(run,parent))
    def batch(lib):
        return samples(lib,policy,n,seed)
    x,y=batch(short),batch(long)
    d=y[:,3]-x[:,3]
    delta=float(d.mean())
    width=float(1.96*d.std(ddof=1)/math.sqrt(n))
    more=int(np.count_nonzero(d>0))
    less=int(np.count_nonzero(d<0))
    pair=dict(weights=parent,seed=seed,mode="greedy",short=summarize(x),long=summarize(y),
              gained=more,lost=less,delta=delta,ci95=[delta-width,delta+width],
              wins_after_245=int(np.sum((y[:,3]==1)&(y[:,5]>=245))),
              wins_over_6200=int(np.sum((y[:,3]==1)&(y[:,:2].sum(1)>6200))),
              matches_early=bool(np.all(x[x[:,5]<165,2:6]==y[x[:,5]<165,2:6])),
              sha256=hashlib.sha256((run/(parent+".npz")).read_bytes()).hexdigest())
    (run/f"limits_{parent}_{seed}.json").write_text(json.dumps(pair,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(pair),flush=True)



def factorial(run,n,seed):
    """Separate the two effects with common draws and the frozen final policy."""
    checkpoint=run/"agent.npz"
    meta=json.loads((run/"final.json").read_text(encoding="utf-8"))
    if n<2 or seed==meta["holdout_seed"]:
        raise ValueError("Use a new paired sample, separate from the final GPU holdout")
    policy=actor(read(run,"agent"))
    cache=Path(__file__).parent.resolve()/".cache"/run.name/"gpu_policy.npz"
    check={"source":"numpy","episodes":0}
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if (str(z["sha"])!=hashlib.sha256(checkpoint.read_bytes()).hexdigest() or
                str(z["signature"])!=meta["arena_signature"] or int(z["seed"])!=meta["holdout_seed"]):
                raise ValueError("The GPU policy cache is from a different model")
            gpu=np.ascontiguousarray(z["policy"],dtype=np.int32)
            counters=z["counts"]
        if gpu.shape!=policy.shape:
            raise ValueError("Wrong length of GPU policy")
        check.update(source="cuda",different_argmax_rows=int((policy!=gpu).sum()))
        policy=gpu
        base=samples(build(360,9600),policy,len(counters),meta["holdout_seed"])
        if not np.array_equal(base[:,:len(REF)],counters):
            raise ValueError("The CPU comparisons disagree with the recorded GPU episodes")
        check.update(episodes=len(counters),counters=len(REF))
    variants={}
    for days,limit in ((245,6200),(245,9600),(360,6200),(360,9600)):
        variants[f"{days}_{limit}"]=samples(build(days,limit),policy,n,seed)

    def paired(first,second):
        a,b=variants[first],variants[second]
        diff=b[:,3]-a[:,3]
        delta=float(diff.mean())
        width=1.96*float(diff.std(ddof=1))/math.sqrt(n)
        return dict(first=first,second=second,gained=int((diff>0).sum()),lost=int((diff<0).sum()),
                    delta=delta,ci95=[delta-width,delta+width] if width else None,
                    changed_episodes=int(np.any(a!=b,axis=1).sum()))

    x=variants["360_9600"]
    cleared=x[x[:,3]==1]
    result=dict(weights="agent",seed=seed,mode="greedy",n=n,
        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        variants={k:summarize(z) for k,z in variants.items()},
        days_only=paired("245_6200","360_6200"),actions_only=paired("245_6200","245_9600"),
        actions_at_360=paired("360_6200","360_9600"),both=paired("245_6200","360_9600"),
        wins_after_245=int((cleared[:,5]>=245).sum()),
        wins_over_6200=int((cleared[:,:2].sum(1)>6200).sum()),
        maximum_win_steps=int(cleared[:,:2].sum(1).max(initial=0)),
        median_win_day=float(np.median(cleared[:,5]+1)) if len(cleared) else None)
    defeats=np.bincount(x[:,REF.index("last_loss")], minlength=len(m.SQUADS)+1)[1:]
    if int(defeats.sum())!=int(x[:,4].sum()):
        raise RuntimeError("The loss distribution does not sum to the number of defeats")
    result["defeats"]=defeats.tolist()
    result["win_means"]={}
    if len(cleared):
        fields=("duke_levels","hire_0","hire_1","hire_2","hire_3","hire_4","hire_5",
                "nights","deaths","upgrades","rankups","end_incubi","end_knights",
                "combat_50","combat_100","combat_200","combat_life","temple_revive",
                "use_iron_skin","use_invulnerability","use_accuracy","mizrael_first_wins",
                "mizrael_first_incubi","mizrael_first_armored_incubi","mizrael_first_protected_pair")
        result["win_means"]={k:float(cleared[:,REF.index(k)].mean()) for k in fields}
        result["win_incubi"]=np.bincount(cleared[:,REF.index("end_incubi")],minlength=6).tolist()
        result["win_hero_levels"]=np.bincount(cleared[:,REF.index("duke_levels")]).tolist()
        result["win_combat_revive"]=int(np.count_nonzero(cleared[:,REF.index("combat_life")]))
    result["visits"]=int(x[:,REF.index("mizrael_episodes")].sum())
    result["agreement"]=check
    (run/'horizon_final.json').write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path)
    cli.add_argument("parent")
    cli.add_argument("n",type=int)
    cli.add_argument("seed",type=int)
    cli.add_argument("--factorial",action="store_true",help="Compare all four limit pairs with saved final weights")
    args=cli.parse_args()
    if args.factorial:
        if args.parent!="agent": cli.error("The factorial comparison uses agent.npz")
        factorial(args.run,args.n,args.seed)
    else:
        compare(args.run,args.parent,args.n,args.seed)
