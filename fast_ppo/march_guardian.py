"""Explore correlated, trainable actor priors for the Mizrael mission.
Weights are derived only from this run. No simulator state or action is set.
"""
from pathlib import Path
import argparse, json, time
from datetime import datetime
import numpy as np
from march_screen import m, actor, binary, read, samples, push, soften, summary, REF, mutation
from march_proposals import boost


def draw(w,r):
    w=w.copy()
    pick=lambda seq:seq[r.integers(len(seq))]
    def tilt(bank,entries):
        boost(w,bank,entries,float(pick([.01,.04,.14,.5])))
    # Exploration spans the choice of branch, army size, combat, and
    # thresholds for healing, replacing losses and visiting landmarks.
    army=pick([(0,1,1,0,1),(0,0,1,1,1),(1,0,0,1,1),(0,1,1,1,0),(2,0,1,1,1),(1,1,1,0,0)])
    tilt(5,[(15+j,{a:15.}) for j,a in enumerate(army)]+[(14,{1:19.})])
    tilt(9,[(0,{1:10.,2:r.uniform(8.5,12.),0:6.,5:9.5 if army[0]==2 else -1.}),
            (22,{pick([2,3,3,3]):21.}),(19,{2:r.uniform(-3.,6.)}),(20,{2:r.uniform(-2.,6.)})])
    tilt(1,[(1,{0:12.,1:10.,2:8.,3:6.,4:4.,5:r.uniform(-1.,15.),6:r.uniform(9.,16.),7:-3.,8:r.uniform(-2.,6.)}),
            (17,{7:r.uniform(9.,22.)}),(18,{7:r.uniform(15.,25.)}),
            (19,{7:r.uniform(9.,23.),8:r.uniform(0.,19.)}),
            (20,{7:r.uniform(2.,16.),8:r.uniform(-4.,12.)})])
    tilt(11,[(3,{0:9.}),(9,{0:r.uniform(2.,14.)}),(14,{1:r.uniform(4.,15.)}),
             (15,{1:r.uniform(4.,19.)}),(12,{1:r.uniform(0.,10.)})])
    tilt(2,[(2,{0:r.uniform(4.,17.),5:r.uniform(3.,16.),6:4.,7:5.,1:2.,2:2.})])
    tilt(3,[(3,{0:8.,4:13.,6:-3.,8:-5.}),(19,{4:9.,5:7.}),(21,{5:17.,7:18.}),
            (22,{7:17.}),(25,{6:28.}),(17,{1:pick([1.,10.])}),(18,{2:12.,3:13.}),
            (23,{7:pick([-3.,12.])})])
    tilt(0,[(0,{0:10.}),(17,{8:pick([5.,12.])}),(18,{8:14.}),(19,{8:17.})])
    tilt(4,[(15+j,{j:13.}) for j in range(6)]+[(29,{3:7.,4:6.,5:5.})])
    tilt(7,[(7,{1:14.,2:11.,3:8.,4:6.})])
    tilt(6,[(18,{0:12.,1:10.})])
    tilt(12,[(j+15,{j:18.}) for j in range(6)]+[(27,{6:-15.,7:-16.,8:-20.}),(28,{6:9.})])
    if r.random()<.7:
        tilt(13,[(5,{0:10.,4:pick([6.,14.]),2:pick([4.,13.])})])
        tilt(14,[(6,{0:10.}),(21,{1:5.,2:5.}),(25,{1:13.}),(26,{2:13.})])
    return w


def screen(run,seed,seconds):
    start=time.time()
    cfg=m.configure_run(run)
    assert m.OBJECTIVE=="mizrael"
    deadline=min(start+seconds,datetime.fromisoformat(cfg['start_utc']).timestamp()+cfg['duration']-19)
    lib=binary()
    rng=np.random.default_rng(seed)
    library=[soften(read(run,p.stem)) for p in sorted(run.glob('initial_*_best.npz'))]
    library.append(soften(read(run,'current')))
    pool=library.copy()
    best=-1e9
    calls=steps=sent=gen=0
    def measure(w,n,k):
        nonlocal calls,steps
        x=samples(lib,actor(w),n,k)
        calls+=n
        steps+=int(x[:,:2].sum())
        a=dict(zip(REF,x.mean(0)))
        v=(a['wins']*1500 + a['mizrael_peak_damage']*.13 + a['mizrael_first_protected_pair']*6
           + min(a['defeated'],42.)*.52 + a['end_incubi']*6 + a['end_knights']*2
           + a['upgrades']*.84 + a['hero_levels']*.55 - a['deaths']*.62 - a['nights']*.016)
        return float(v),x
    while time.time()<deadline:
        k=int(rng.integers(1<<31))
        batch=pool.copy()
        for i in range(22):
            p=pool[rng.integers(len(pool))]
            if rng.random()<(.48 if best<75 else .08):
                alt=draw(library[rng.integers(len(library))],rng)
            elif rng.random()<.3:
                alt=p.copy()
                other=pool[rng.integers(len(pool))]
                idx=rng.random(m.BANKS)<.32
                alt[idx]=other[idx]
            else:
                alt=mutation(rng,p,library+pool,int(rng.choice([7,8,9,16,19,20])))
            batch.append(alt)
        ranked=sorted([(measure(w,48 if best<140 else 112,k)[0],w) for w in batch],key=lambda t:-t[0])
        pool=[]
        seen=set()
        for v,w in ranked:
            if v not in seen:
                pool.append(w)
                seen.add(v)
            if len(pool)==7: break
        if gen%4==0:
            val,x=measure(pool[0],448,int(rng.integers(1<<31)))
            if val>best or gen%48==0:
                row=dict(seed=seed,style=22,parent='fresh-mixture',generation=gen,relative_s=time.time()-start,
                         episodes=calls,steps=steps,summary=summary(x),score=val)
                with (run/f"screen_{seed}.jsonl").open("a") as log:
                    print(json.dumps(row),file=log)
                print(gen,round(val,2),summary(x),flush=True)
                w=pool[0].copy()
                w[:,1024:].reshape(m.BANKS,32,16)[:,:,:9]*=2.5
                push(run,soften(w,20.),seed,sent,json.dumps(row))
                sent+=1
                best=max(best,val)
        gen+=1
    print("screened",gen,calls,steps,sent,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path)
    cli.add_argument('seed',type=int)
    cli.add_argument('seconds',type=int)
    screen(**vars(cli.parse_args()))
