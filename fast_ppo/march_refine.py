"""Local actor refinements with paired rollouts from a running March search.

Only active features are used to pick directions in MLP weight space.
A candidate has to improve on fresh paired draws to replace the CPU parent.
The GPU process makes the final comparison in both modes.
"""
from datetime import datetime
import argparse
import ctypes as C
import json
from pathlib import Path
import time
import numpy as np
from march_proposals import menu_weights
from march_screen import m, actor, inputs, binary, read, samples, push, soften, summary, REF, guardian_values

PROFILE=r"""
API void visits(const int *best,int n,u32 seed,int *cnt) {
    u32 path[TRAJECTORY];
    for(int i=0;i<n;++i){
        Random r(i,seed);
        Agent ag{nullptr,best,1,path,1};
        Episode ep=play<true>(ag,r);
        if(ag.size)path[ag.size-1]=ag.last;
        for(int j=0;j<ag.size;j++){
            int state=path[j]&STATE_MASK;
            cnt[state]++;
            if(!ep.clear && j>=ag.size-90)cnt[state+STATES]++;
        }
    }
}
"""

def refine(run,seconds,seed,parent,focus):
    t0=time.time()
    rng=np.random.default_rng(seed)
    meta=m.configure_run(run)
    lib=binary(PROFILE)
    lib.visits.argtypes=[C.c_void_p,C.c_int,C.c_uint,C.c_void_p]
    lib.visits.restype=None
    # The CPU rollout uses the same objective as the GPU.
    stop=min(t0+seconds,datetime.fromisoformat(meta['start_utc']).timestamp()+meta['duration']-19)
    def key():
        return int(rng.integers(1<<31))
    w=soften(read(run,parent),6.)
    policy=actor(w)
    start=goal=sent=total=steps=0
    refresh=True
    f,legal=inputs()
    multi=legal.sum(1)>1
    banks=np.searchsorted(m.PHASES,np.arange(m.STATES),side='right')-1
    def batch(pol,n,k):
        nonlocal total,steps
        x=samples(lib,pol,n,k)
        total+=n
        steps+=int(x[:,:2].sum())
        return x
    def mark():
        nonlocal total,steps
        visits=np.zeros((2,m.STATES),np.int32)
        lib.visits(policy.ctypes.data,512,key(),visits.ctypes.data)
        total+=512
        steps+=int(visits[0].sum())
        present=np.flatnonzero(multi & (visits[0]>0))
        b=banks[present]
        mass=(visits[0,present]+12.*visits[1,present])**.34
        avg=np.bincount(b,mass,minlength=m.BANKS)
        pl=np.array([.7,3,2,2,1.4,.4,1,1,.1,.35,.05,1.,6,1,2,1])
        if focus=='early':
            pl=np.array([1.5,4.,3.,5.,4.,.1,.1,.2,.1,.5,.1,1.,4.,2.,2.,.7])
        if focus=='tactics':
            pl=np.array([.5,1.2,.7,1.,3.,.1,.3,.2,.1,.1,.1,.4,12.,2.,4.,.1])
        if focus=='capital':
            # Prioritize the two menus that decide when to approach the
            # capital and the economy/targeting choices used on that trip.
            pl=np.array([.15,3.,2.,2.,5.,.1,4.,5.,.01,.10,.01,4.,.6,.6,.35,.4])
        prob=mass/avg[b]*menu_weights(pl, civic=pl[9], town=pl[9])[b]
        if focus=='capital':
            late=((present>=m.SLOT+4*448)&(present<m.SLOT+9*448)) | (
                (present>=m.TONIC)&(present<m.SHOP)&(f[present,16]>0)) | (
                (present>=m.FIELD+5*1536)&(present<m.SLOT))
            prob*=np.where(late,4.,1.)
        return present,prob/prob.sum(),visits[0]
    def outcome(x):
        if m.OBJECTIVE=="mizrael":
            return guardian_values(x, focus=="early")
        if focus=='early':
            return (x[:,3]+.006*x[:,2]+.08*(x[:,2]>=55)+.05*x[:,REF.index('other_clear')]
                    +.025*x[:,REF.index('mizrael_wins')]-.0008*x[:,REF.index('deaths')])
        if focus=='capital':
            return (x[:,3]+.001*x[:,2]+.04*x[:,REF.index('other_clear')]
                    +.09*x[:,REF.index('mizrael_wins')]+.018*x[:,REF.index('mizrael_first_protected_pair')]
                    +.00002*x[:,REF.index('mizrael_peak_damage')])
        return (x[:,3]+.002*x[:,2]+.025*x[:,REF.index('other_clear')]
                +.012*x[:,REF.index('mizrael_wins')]-.0003*x[:,REF.index('deaths')])
    def submit(v,x):
        nonlocal sent
        row=dict(style=dict(mixed=10,early=11,tactics=12,capital=13)[focus],parent=parent,seed=seed,generation=start,episodes=total,
                 steps=steps,relative_s=time.time()-t0,score=v,summary=summary(x))
        out=w.copy()
        out[:,1024:].reshape(m.BANKS,32,16)[:,:,:9]*=float(rng.choice([4.,9.,15.]))
        push(run,out,seed,sent,json.dumps(row))
        sent+=1
        with (run/f"screen_{seed}.jsonl").open("a") as log:
            print(json.dumps(row),file=log)
        print(start,goal,sent,round(time.time()-t0,1),row["summary"],flush=True)

    while time.time()<stop:
        if start%8==0 or refresh:
            present,prob,counts=mark()
        refresh=False
        batchseed=key()
        base=outcome(batch(policy,136,batchseed))
        likely=[]
        for row in rng.choice(present,size=24,p=prob):
            b=int(banks[row])
            x=f[row]
            trial=w.copy()
            u=trial[b,:1024].reshape(32,32)
            v=trial[b,1024:].reshape(32,16)[:,:9]
            top=policy[row]
            others=np.flatnonzero(legal[row] & (np.arange(9)!=top))
            hit=np.tanh(x @ u)
            logits=hit@v
            alt=others[np.argmax(logits[others])] if rng.random()<.30 else rng.choice(others)
            rows=present[(banks[present]==b) & (present!=row)]
            rows=rows[legal[rows,alt]|legal[rows,top]]
            ref=np.tanh(f[rows]@u).astype('d')
            mass=(1.+counts[rows])**.23
            direction=np.linalg.solve(ref.T@(mass[:,None]*ref)+np.eye(32)*10.**rng.uniform(-4,1),hit)
            lift=(logits[top]-logits[alt]+rng.uniform(.7,6.))/max(1e-8,hit@direction)
            ratio=rng.uniform(.35,1.)
            v[:,alt]+=ratio*lift*direction
            v[:,top]-=(1.-ratio)*lift*direction
            if np.max(np.abs(v))>220.:continue
            updated=actor(trial,w,policy)
            if updated[row]==top:continue
            diff=outcome(batch(updated,len(base),batchseed))-base
            if diff.mean()>0.:
                likely.append((diff.mean()-.02*diff.std(),trial,updated))
        start+=1
        likely.sort(key=lambda t:-t[0])
        if likely:
            check=key()
            anchor=outcome(batch(policy,512,check))
            finalists=[]
            for _,trial,pol in likely[:2]:
                d=outcome(batch(pol,len(anchor),check))-anchor
                if d.mean()>.015*d.std():
                    finalists.append((d.mean(),trial,pol))
            if finalists:
                _,trial,pol=max(finalists,key=lambda z:z[0])
                k=key()
                current=outcome(batch(policy,1408,k))
                fres=batch(pol,len(current),k)
                delta=outcome(fres)-current
                if delta.mean()>max(.00025,.012*delta.std()):
                    w,policy=trial,pol
                    refresh=True
                    goal+=1
                    if delta.mean()>.015 or goal%6==1:
                        submit(float(delta.mean()),fres)
        if start%30==0:
            submit(0.,batch(policy,2048,key()))
    print("screened",start,total,steps,sent,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path)
    cli.add_argument("seconds",type=int)
    cli.add_argument("seed",type=int)
    cli.add_argument("--parent",default="current")
    cli.add_argument("--focus",choices=("mixed","early","tactics","capital"),default="mixed")
    refine(**vars(cli.parse_args()))
