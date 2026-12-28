"""Random logit priors for the economy observation ablation in March.

All modifications are to the ordinary hidden and actor weights. Rollouts do
not consult the configuration, including at the capital or against the boss.
"""
import numpy as np
from march_proposals import boost


def draw(rng):
    def pick(*values):
        return values[rng.integers(len(values))]
    return dict(
        first=pick((0,0,1,1,1), (0,1,1,0,1), (1,0,1,0,1), (1,1,1,0,0)),
        reserve=int(rng.integers(5,16)), wait=pick(8,14,16), refill=pick(15,21,30),
        medic=pick(7,11,15), relic=pick(9,11,15), shop=pick(4,12,19),
        lesson=pick(0,1,3,4), building=pick(8,10.5,12), hands=pick(0,1,2,3),
        heal=pick(0,7,10,16), cure=pick(6,10,16), defend=pick(0,0,0,13),
        supply=pick(0,12,16,19), guard=pick(8,15,22), weight=pick(.82,1.,1.18))


def focused(rng):
    """Narrow the exploration ranges after the initial clock and gate survey."""
    def pick(*values):
        return values[rng.integers(len(values))]
    p=draw(rng)
    p.update(first=pick((0,1,1,0,1),(1,0,1,0,1),(0,1,1,0,1),(0,0,1,1,1)),
             reserve=pick(8,9,10,10,11,12,13,14,15),wait=pick(10,12,16),
             refill=pick(19,22,32),medic=pick(8,10.5,11.25),relic=pick(9,10.5,11.25,14),
             shop=pick(4,12,19), lesson=pick(1,3,3,4),guard=pick(14,17,20),
             supply=pick(16,19),hands=pick(0,1,2),defend=0)
    return p


def propose(base, config, *, scale=1., retain=.04):
    """Explore alternative opening budgets, party mix and spending jointly."""
    w=base.copy()
    p=config
    def tilt(bank,entries):
        boost(w,bank,[(j,{k:scale*v for k,v in x.items()}) for j,x in entries],retain)
    tilt(0,[(0,{0:9,8:-1}), (17,{8:p['wait']}),(18,{8:21}),(19,{8:23}),
            (22,{1:p['guard']}),(23,{8:10.7})])
    # A monotone starting preference on observed gold. Actor columns
    # still learn whether to move or rest, and how much to save.
    x=w[0,:1024].reshape(32,32)
    y=w[0,1024:].reshape(32,16)[:,:9]
    j=np.linalg.norm(y,axis=1).argmin()
    x[:,j]=0
    x[23,j]=2*(p['reserve']-.5)
    x[28,j]=-30
    y[j,:]=0
    y[j,8]=16*scale
    tilt(1,[(1,{0:12,1:10,2:8,3:6,4:4,5:p['medic'],6:p['relic'],7:-2,8:1}),
            (17,{7:p['refill']}),(18,{7:40}),(19,{8:22}),(20,{7:34})])
    tilt(2,[(2,{1:3,2:2,5:9,6:4,7:3,8:4}),
            (17,{0:6}),(18,{0:p['shop']}),(19,{8:11})])
    tilt(3,[(3,{0:8,4:15,8:-9}), (19,{4:9,5:7}),(21,{5:17,7:18}),
            (22,{7:p['supply']}),(23,{7:19}),(25,{6:28}),(17,{1:p['heal']}),
            (18,{2:p['cure'],3:13}),(26,{3:3})])
    tilt(4,[(15+j,{j:15}) for j in range(6)]+[(29,{3:6,4:5,5:4}),(22,{1:4}),(25,{1:4})])
    tilt(5,[(15+j,{a:17}) for j,a in enumerate(p['first'])]+[(14,{1:19})])
    tilt(6,[(6,{0:6,1:4,2:3}),(18,{0:9,1:8})])
    tilt(7,[(7,{1:15,2:12,3:10,4:8})])
    tilt(8,[(0,{p['lesson']:15,5:1}),(14,{3:6,4:5})])
    tilt(9,[(0,{1:10,2:p['building'],0:5,5:-1}),
            (22,{3:19}),(19,{2:1.6}),(20,{2:1.5})])
    tilt(11,[(3,{1:15}),(9,{0:20})])
    tilt(12,[(j+15,{j:14*p['weight']}) for j in range(6)]+[(27,{6:-8,7:-10,8:-16}),
        (28,{6:8}),(22,{6:p['defend']})])
    tilt(13,[(5,{0:9,2:14,4:[1,6,12,16][p['hands']]}),(13,{4:-12})])
    tilt(14,[(6,{0:10}),(21,{1:6,2:6}),(20,{2:7}),(25,{1:14}),(26,{2:14}),(23,{0:8})])
    tilt(15,[(7,{0:14,1:-5,2:8,3:6})])
    return w
