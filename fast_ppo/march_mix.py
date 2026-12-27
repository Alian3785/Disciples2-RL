"""Cross trained policy heads on the CPU and submit competitive nets to a live run."""
from pathlib import Path
import argparse
import json
import time
from datetime import datetime
import numpy as np
from march_screen import actor, binary, read, samples, push, summary, REF

def mix(run,seed,seconds):
    start=time.time()
    clock=json.loads((run/'clock.json').read_text())
    stop=min(start+seconds,datetime.fromisoformat(clock['start_utc']).timestamp()+clock['duration']-23)
    rng=np.random.default_rng(seed)
    lib=binary()
    best=read(run,'leading')
    groupings=((0,), (1,2,11,15),(3,4,6,7),(4,6,11),(12,), (13,14),(1,2,3,7,11),(3,4,12,13,14))
    total=steps=sent=gen=0
    models={}
    paths={}
    key=lambda:int(rng.integers(1<<31))
    def refresh():
        for name in ('leading','current'):
            try:models[name]=read(run,name)
            except (OSError,ValueError,EOFError):pass
        for logfile in run.glob('screen_*.jsonl'):
            code=int(logfile.stem.split('_')[-1])
            if code==seed:continue
            entries=logfile.read_text().splitlines()
            for j in range(len(entries)-1,max(-1,len(entries)-4),-1):
                file=run/f'seen_challenge_screen_{code:06d}_{j:05d}.npz'
                if file.exists():
                    if paths.get(code)!=file:
                        with np.load(file,allow_pickle=False) as z:models[code]=z["weights"]
                        paths[code]=file
                    break
    def measure(w,n,k):
        nonlocal steps,total
        x=samples(lib,actor(w),n,k)
        total+=len(x)
        steps+=int(x[:,:2].sum())
        score=(x[:,3]+.002*x[:,2]+.01*x[:,REF.index('mizrael_wins')]
               +.04*x[:,REF.index('other_clear')]-.0003*x[:,REF.index('deaths')])
        return score,x
    def submit(score,x):
        nonlocal sent
        row=dict(seed=seed,style=14,parent='mix',generation=gen,relative_s=time.time()-start,
                 episodes=total,steps=steps,summary=summary(x),score=score)
        push(run,best,seed,sent,json.dumps(row))
        with (run/f"screen_{seed}.jsonl").open("a") as fp:print(json.dumps(row),file=fp)
        sent+=1
        print(gen,sent,row['summary'],flush=True)
    while time.time()<stop:
        if gen%7==0:refresh()
        gen+=1
        mixins=list(models.values())
        k=key()
        base,x=measure(best,192,k)
        trials=[]
        for i in range(10):
            w=best.copy()
            other=mixins[int(rng.integers(len(mixins)))]
            if i==0:
                w=other.copy()
            else:
                ids=list(groupings[int(rng.integers(len(groupings)))]) if i<6 else list(np.flatnonzero(rng.random(16)<rng.uniform(.08,.75)))
                w[ids]=other[ids]
            head=w[:,1024:].reshape(16,32,16)[:,:,:9]
            head*=np.maximum(1.,90./np.maximum(1.e-5,np.std(head,(1,2),keepdims=True)))
            if np.array_equal(w,best):continue
            diff=measure(w,len(x),k)[0]-base
            if diff.mean()>0:trials.append((float(diff.mean()-.01*diff.std()),w))
        trials.sort(key=lambda t:-t[0])
        if trials:
            k=key()
            anchor=measure(best,1024,k)[0]
            choices=[(float((measure(w,len(anchor),k)[0]-anchor).mean()),w) for _,w in trials[:2]]
            v,w=max(choices,key=lambda p:p[0])
            if v>.001:
                k=key()
                score,x=measure(w,2304,k)
                delta=score-measure(best,len(x),k)[0]
                if delta.mean()>max(.0003,.012*delta.std()):
                    best=w
                    if delta.mean()>.004 or sent==0:submit(float(delta.mean()),x)
        if gen%45==0:submit(0.,measure(best,3072,key())[1])

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path)
    cli.add_argument("seed",type=int)
    cli.add_argument("seconds",type=int)
    mix(**vars(cli.parse_args()))
