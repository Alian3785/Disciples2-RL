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
    m.configure_run(run)
    policy=actor(read(run,parent))
    def batch(lib):
        return samples(lib,policy,n,seed)
    # Each call uploads the mission into the shared DLL. Finish the first
    # rollout before loading the settings for the second one.
    x=batch(build(245,6200))
    y=batch(build(360,9600))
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
    m.configure_run(run)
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
        base=samples(build(meta.get("days",360),meta.get("limit",9600)),policy,len(counters),meta["holdout_seed"])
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

def sweep(run, n, seed):
    """Measure the gate and the deadline with frozen weights and paired random streams."""
    import train
    settings=m.configure_run(run)
    meta=json.loads((run/"final.json").read_text(encoding="utf-8"))
    sig=m.signature(train.cuda_source(m))
    if (m.OBJECTIVE!="mizrael" or not m.MIN_WINS or n<2 or seed==meta["holdout_seed"]
            or sig!=settings["signature"] or sig!=meta["arena_signature"]):
        raise ValueError("Use a matching gated run, n >= 2 and a fresh evaluation seed")
    weights=run/"agent.npz"
    policy=actor(read(run,"agent"))
    table=run/"actions.npy"
    if table.exists():
        saved=np.load(table,allow_pickle=False)
        if saved.shape!=policy.shape or saved.dtype!=np.int32 or not saved.flags.c_contiguous:
            raise ValueError("Malformed action table")
        policy=saved
    if np.any((policy<0)|(policy>=9)) or not m.action_mask()[np.arange(m.STATES),policy].all():
        raise ValueError("Illegal action in policy table")
    days,limit,gate=m.MAX_DAYS,m.LIMIT,m.MIN_WINS
    horizons=sorted(set((210,225,230,235,240,245,250,255,260,265,270,275,280,285,290,295,300,305,310,320,330,360,days)))
    gates=sorted(set((20,24,26,28,29,30,31,32,33,34,35,36,37,38,40,44,48,gate)))
    result=dict(run=run.name,episodes=n,seed=seed,mode="greedy",limit=limit,
                original_gate=gate,original_days=days,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                horizons=horizons,gates=gates,rows=[])
    # In the guardian task the limit is not an input, and only terminates
    # play. A victory on day d also wins with any later deadline. Check
    # the projection against a complete rollout at the regular budget.
    reference=samples(binary(),policy,n,seed)[:,3].copy()
    try:
        for threshold in gates:
            m.configure_mission("mizrael",max(horizons),limit,threshold,m.OBSERVATIONS)
            m.restore_navigation(settings)
            data=samples(binary(),policy,n,seed)
            reached=data[:,REF.index("mizrael_episodes")]>0
            won=data[:,3]==1
            if (np.any(won & ~reached) or np.any(data[:,REF.index("mizrael_first_wins")][reached]<threshold)
                    or not np.array_equal(data[:,3],data[:,REF.index("mizrael_wins")])):
                raise ValueError("Win or gate mismatch")
            win=won[:,None] & (data[:,5,None]<np.array(horizons))
            if threshold==gate and not np.array_equal(win[:,horizons.index(days)],reference):
                raise ValueError("The shorter time budget changed an early decision")
            result["rows"].append(dict(threshold=threshold,reached=int(reached.sum()),
                wins=win.sum(0).tolist(),gained=(win & (reference==0)[:,None]).sum(0).tolist(),
                lost=(~win & (reference==1)[:,None]).sum(0).tolist()))
    finally:
        m.configure_mission("mizrael",days,limit,gate,m.OBSERVATIONS)
        m.restore_navigation(settings)
    path=run/f"gates_{seed}.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(path,flush=True)


def confirm(run, n, seed):
    """Check milestone and final policies on one new, paired GPU sample."""
    import train
    from march_search import load, opts
    settings=m.configure_run(run)
    meta=json.loads((run/"final.json").read_text(encoding="utf-8"))
    signature=m.signature(train.cuda_source(m))
    if (signature!=settings["signature"] or signature!=meta["arena_signature"]
            or not 2**31<=seed<2**32 or seed==meta['holdout_seed'] or n<=0 or n%2048):
        raise ValueError("Use matching weights, a new high-bit seed and a multiple of 2048 episodes")
    out=dict(run=run.name,n=n,seed=seed,signature=signature,policies={})
    extra="\n"+Path(__file__).with_name("march_search.cu").read_text(encoding="utf-8")
    gpu=train.Run(opts("--control 2048"),arena=m,extra_cuda=extra)
    try:
        # Keep individual dispatches short on Windows. The action sampler
        # and the random battles both use the absolute episode index.
        for stem in ("first80","first90","agent"):
            path=run/(stem+".npz")
            if not path.is_file() and stem!="agent": continue
            w=read(run,stem)
            if w.shape!=(m.BANKS,1536) or w.dtype!=np.float32 or not np.isfinite(w).all():
                raise ValueError("Invalid checkpoint")
            load(gpu,w)
            result={"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
            for label,mode in (("greedy",1),("sampled",0)):
                totals=[gpu.control(mode,seed,first=i)["totals"] for i in range(0,n,2048)]
                result[label]={name:sum(int(d[name]) for d in totals)
                               for name in ("wins","mizrael_episodes","mizrael_wins","lost","decision_limit")}
            out["policies"][stem]=result
            print(run.name,stem,*[round(100*result[label]['wins']/n,3)
                  for label in ("greedy","sampled")],flush=True)
    finally:
        gpu.close()
    (run/f"confirmation_{seed}.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path)
    cli.add_argument("parent")
    cli.add_argument("n",type=int)
    cli.add_argument("seed",type=int)
    switches=cli.add_mutually_exclusive_group()
    switches.add_argument("--sweep",action="store_true",help="Paired comparison of admission thresholds and days")
    switches.add_argument("--factorial",action="store_true",help="Compare all four limit pairs with saved final weights")
    switches.add_argument("--confirm",action="store_true",help="Re-score milestone and final weights on the GPU")
    args=cli.parse_args()
    if args.confirm:
        if args.parent!="agent": cli.error("Use agent to confirm the final and milestone checkpoints")
        confirm(args.run,args.n,args.seed)
    elif args.sweep:
        if args.parent!="agent": cli.error("The gate sweep uses agent.npz")
        sweep(args.run,args.n,args.seed)
    elif args.factorial:
        if args.parent!="agent": cli.error("The factorial comparison uses agent.npz")
        factorial(args.run,args.n,args.seed)
    else:
        compare(args.run,args.parent,args.n,args.seed)
