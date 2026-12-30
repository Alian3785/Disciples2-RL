"""Submit finite, competing policy weight proposals to a running March search.
Only weights from this run are used. No environment intervention or hard actions.
"""
from pathlib import Path
import argparse
import numpy as np
import march

# The order in the search priors expresses menu families. Actual weights are
# ordered by observation row and several profiles split a family across heads.
MENUS = (march.MOVE, march.GOAL, march.LANDMARK, march.FIELD, march.SLOT,
         march.HIRE, march.TONIC, march.SHOP, march.TRAINER, march.BUILD,
         march.COPY, march.CAPITAL, march.NAV, march.EQUIP, march.USE,
         march.SPECIAL, march.CIVIC, march.TOWN)


def menu_bank(menu):
    return march.PHASES.index(MENUS[menu])


def menu_weights(scores, *, civic, town):
    """Expand proposal probabilities to the active heads, including split menus."""
    starts = np.asarray(march.PHASES)
    values = np.ones(len(starts), dtype=float)
    ends = dict(zip(march.BASE_PHASES, (*march.BASE_PHASES[1:], march.DURATION)))
    for row, score in zip(MENUS, (*scores, civic, town), strict=True):
        indices = (starts >= row) & (starts < ends[row])
        values[indices] = score / indices.sum()
    return values


def read(run,key):
    with np.load(run/f"{key}.npz",allow_pickle=False) as z:
        return np.concatenate([z[k].reshape(march.BANKS,-1) for k in ("w1","w2")],axis=1)

def boost(w, menu, terms, retain=1.):
    """Use weak actor units to propose additive changes in observed contexts."""
    bank = menu_bank(menu)
    a=w[bank,:1024].reshape(32,32)
    b=w[bank,1024:].reshape(32,16)[:,:9]
    b*=retain
    weak=np.argsort(np.linalg.norm(b,axis=1))
    for j,(feature,changes) in zip(weak,terms):
        a[:,j]=0
        a[feature,j]=1.7
        b[j,:]=0
        for action,value in changes.items():
            b[j,action]=value

def ideas(run,mode,seed,count,parent):
    rng=np.random.default_rng(seed)
    template=read(run,parent)
    for i in range(count):
        w=template.copy()
        gain=rng.uniform(6,13)
        if mode=="growth":
            # Compare investments in warrior, demon and spellcaster branches.
            branch=(3,2,3,3,2,3)[i%6]
            boost(w,9,[(0,{1:gain,2:gain*rng.uniform(.78,1.3),3:gain*.1,
                            4:-2,5:-1,6:gain*(.7 if i%7==6 else .05),7:0}),
                       (22,{branch:gain*1.6}),(20,{2:5}),(19,{2:2})],rng.uniform(.22,.85))
            if i%3==1:
                boost(w,5,[(22,{1:gain}),(21,{0:gain}),(18,{1:gain*1.5}),(19,{1:gain*1.5})],.5)
            if i%3==2:
                boost(w,5,[(22,{1:gain}),(21,{0:gain}),(17,{1:gain*1.3}),(18,{1:gain*1.35})],.5)
            if i%4:
                # A variety of preferences over the five rings. A capital
                # remains selectable, especially to replenish at home.
                boost(w,1,[(1,{0:gain,1:gain*.76,2:gain*.58,3:gain*.4,4:gain*.1,5:gain*.6,6:gain,7:-2}),
                           (17,{7:gain*.4,8:gain*.45}),(18,{7:gain*.65})],rng.uniform(.15,.55))
                boost(w,11,[(3,{0:6}),(14,{1:gain*.6}),(15,{1:gain*1.35})],.25)
            if i%2==0:
                boost(w,0,[(0,{0:gain*.5}),(17,{8:gain*.6}),(18,{8:gain*.83}),(19,{8:gain})],.55)
        elif mode=="earth":
            # Keep a direct-damage earth unit against weapon immunities, or
            # try the other spell branch for lasting direct damage in the back.
            g=gain*1.35
            if i%4!=3:
                early=1 if i%4!=2 else 0
                boost(w,5,[(15,{2:g*1.4}),(16,{2:g*1.4}),(17,{early:g*1.4}),
                           (18,{1-early:g}),(19,{1:g})],.08)
                boost(w,9,[(0,{1:g*.6,2:g,5:g*rng.uniform(.7,1.22),3:-3,0:4}),
                           (22,{3:g*1.7})],.12)
            else:
                boost(w,9,[(0,{1:g,2:g*1.15,3:-4,0:4})],.17)
            if i%2==0:
                boost(w,0,[(0,{0:g*.55}),(17,{8:g*.92}),(18,{8:g*1.1}),(19,{8:g})],.3)
            if (i//2)%2==0:
                boost(w,12,[(15+j,{j:g*.7}) for j in range(6)]+[(27,{8:-4,6:-4,7:-3})],.36)
            if i%5!=1:
                boost(w,1,[(1,{0:g*.76,1:g*.6,2:g*.5,3:g*.3,4:g*.1,5:g*.8,6:g,7:-4,8:3}),
                           (17,{7:g,8:g*.7}),(18,{7:g*1.3}),(21,{8:g*.3})],.16)
                boost(w,11,[(3,{0:9}),(14,{1:g*.56}),(15,{1:g*1.4})],.19)
            if i%3==2:
                boost(w,14,[(6,{0:4}),(21,{1:5,2:5}),(25,{1:g}),(26,{2:g})],.33)
                boost(w,13,[(5,{4:g,3:6,2:4,1:3}),(13,{4:-g*1.2})],.3)
        elif mode=="rings":
            # Avoid alternating between a trainer, a market and occupied cities
            # when field patrols remain. Compare late hires and tactical targets.
            factor=rng.uniform(.36,1.)
            boost(w,1,[(11,{3:gain*1.35,4:gain*.6}),(12,{4:gain*.98}),(18,{7:gain*1.5}),
                       (17,{7:gain*1.38}),(9,{1:gain*.4}),(10,{2:gain*.45}),
                       (21,{0:gain*.45})],factor)
            if i%3==0:
                boost(w,5,[(19,{1:gain*2.6})],.38)
            if i%3==1:
                boost(w,9,[(22,{2:gain*2.5})],.52)
            if i%4<2:
                boost(w,12,[(15+j,{j:gain}) for j in range(6)]+[(27,{8:-4,6:-4,7:-3})],.55)
            if i%5<3:
                boost(w,11,[(3,{0:gain*.7}),(14,{1:gain*.4}),(15,{1:gain*1.36}),(9,{0:gain*.5})],.19)
            if i%4==3:
                boost(w,0,[(0,{0:gain*.5}),(17,{8:gain*.12}),(18,{8:gain}),(19,{8:gain})],.27)
            if i%6==4:
                boost(w,14,[(6,{0:3}),(21,{1:7,2:7}),(25,{1:gain}),(26,{2:gain})],.3)
        else:
            raise ValueError(mode)
        yield w

def submit(run,mode,seed,count,parent):
    meta=march.configure_run(run)
    for i,w in enumerate(ideas(run,mode,seed,count,parent)):
        name=f"challenge_{mode}_{seed:06d}_{i:02d}.npz"
        if (run/name).exists() or (run/("seen_"+name)).exists():
            raise ValueError("This proposal already exists")
        tmp=run/("proposing_"+name)
        np.savez(tmp,weights=w,seed=meta["seed"],signature=meta["signature"],parent=parent)
        tmp.replace(run/name)
    print("Submitted",count,mode,"variants from",parent)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path)
    cli.add_argument("mode")
    cli.add_argument("seed",type=int)
    cli.add_argument("count",type=int)
    cli.add_argument("--parent",default="current")
    submit(**vars(cli.parse_args()))
