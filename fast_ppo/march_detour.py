"""Propose trainable steering biases for the extended movement observation."""
from pathlib import Path
import argparse
import json
import numpy as np
from march_screen import read, actor, inputs, m

def propose(run,parent,tag):
    w=read(run,parent)
    meta=json.loads((run/'clock.json').read_text(encoding="utf-8"))
    present=actor(w)
    # Fit the new, previously idle input weights; all other heads stay
    # identical. Candidates compete in the same rollouts as PPO weights.
    f,legal=inputs()
    start=w[0,:1024].reshape(32,32)
    head=w[0,1024:].reshape(32,16)[:,:9]
    cols=[28,29,30,31]
    templates=[]
    for col in cols:
        ids=np.flatnonzero((f[:m.GOAL,col]==1)&legal[:m.GOAL,1])
        if tag%2==0:
            # Favour a visible escape even when a wounded party would rest.
            a=np.ones(len(ids),np.int32)
        else:
            ids=np.concatenate([ids, np.repeat(ids[(ids&1023)==255],120)])
            a=np.where(present[ids]==8,8,1)
        # A non-saturated temperature here only rescales the fitting loss.
        v=head/max(np.std(head)*.45,.002)
        h=f[ids]@start
        shift=np.zeros(32,dtype=np.float32)
        for i in range(90):
            y=np.tanh(h+shift)
            z=y@v
            z[~legal[ids]]=-1e9
            p=np.exp(z-z.max(1,keepdims=True))
            p/=p.sum(1,keepdims=True)
            p[np.arange(len(ids)),a]-=1
            g=np.mean((p@v.T)*(1-y*y),axis=0)
            shift-=.24*g/max(.025,float(np.linalg.norm(g)))
        templates.append(shift)
    for k,mask in enumerate((15,5,3,1,7,13,2,9,11,10) if tag!=1 else (1,3,5,15,2,7,9,13,11,10)):
        child=w.copy()
        changed=child[0,:1024].reshape(32,32)
        for j,c in enumerate(cols):
            if (mask>>j)&1:changed[c]+=templates[j]
        p=actor(child,w,present)
        if np.array_equal(p,present):continue
        name=f"challenge_detour_{tag:04d}_{k:03d}.npz"
        tmp=run/("proposing_"+name)
        np.savez(tmp,weights=child,seed=meta["seed"],signature=meta["signature"],parent=parent,mask=mask)
        tmp.replace(run/name)
        print(k,mask,int(np.sum(p!=present)),[int(p[j+255]) for j in (2048,3072,4096,5120)])
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path)
    cli.add_argument('parent')
    cli.add_argument('tag',type=int)
    propose(**vars(cli.parse_args()))
