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


# Armies on the same board have different hire slots and fork order.
# These are training initializers, never read by the rollout implementation.
def native(p,faction,rng,index):
    from march_roster import ACADEMIES
    pick=lambda *values:values[int(rng.integers(len(values)))]
    if faction=="undead_hordes":
        sequence=pick("01101","01101","00111","10101","01210","01011","21100")
        forks=(0,0,0,0,0)
        lines=[1,2]+([3] if "2" in sequence else [])
    elif faction=="empire":
        sequence=pick("01101","01101","01110","10110","11100","21011","01121","21101")
        forks=(1,1,0,0,1)
        lines=[1,2]+([3] if "2" in sequence else [])
    elif faction=="elves":
        sequence=pick("01111","11100","01101","01121","21111","21120","01110","21101")
        forks=(1,1,1,pick(0,0,1),pick(0,1),pick(0,1))
        lines=[1,2]+([3] if "2" in sequence else [])
    else:
        sequence=pick("10111","10010","10010","11011","10100","01411","10210","10001")
        forks=(0,0,pick(0,1),0,1,1)
        lines=[1,2]+([3] if "2" in sequence else [])+([5] if "4" in sequence else [])
    if index%9==8:
        sequence=pick("01422","20101","21010","00121","44100","10120")
        lines=[1,2,3,5]
        forks=tuple(int(x) for x in rng.integers(2,size=len(forks)))
    assert len(ACADEMIES[faction].forks)==len(forks)
    p.update(faction=faction,first=tuple(map(int,sequence)),forks=forks,
             lines=lines,lead_line=pick(1,2),guard=pick(14,17,20),
             medic=pick(10.5,10.5,11.25,8),relic=pick(11.25,11.25,14),
             shop=pick(4,12,19),supply=19,defend=0,
             lesson=pick(1,3,3,4),hands=pick(1,2,2),reserve=pick(9,10,11,12,13,14,15))
    p['explore']=pick(0,0,1,1,1,2)
    if p['explore']:
        p['reserve']=pick(6,7,8,9,10,11)
    if faction=="undead_hordes" and index%5==1:
        p["first"]=(0,0,1,1,1)
        p["lines"]=[1,2]
        p["explore"]=1
    if faction=="empire" and index%5!=4:
        # Keep a spellcaster line for weapon-immune patrols. Compare melee
        # and healer forks and different orders of buying lessons.
        order=pick("04110","41010","04111","40110","01410")
        p.update(first=tuple(map(int,order)),lines=[1,2,5],lead_line=pick(5,5,1,2),
                 forks=(1,1,0,pick(0,1,1,1),1),reserve=pick(13,14,15),
                 refill=pick(16,21),wait=pick(6,10,14),hands=1,guard=pick(14,17),
                 medic=10.6,relic=11.2,heal=pick(10,12,16),cure=pick(10,12,16),
                 lesson=pick(1,1,3,4),perma=pick(3,5,5),
                 stock=True,region=2,late_region=2,explore=0)
        if index%8==0:
            p.update(first=(0,4,1,1,0),forks=(1,1,0,1,1),lead_line=5,
                     reserve=15,wait=pick(6,6,12),refill=16,guard=14,
                     lesson=1,perma=5,heal=12,cure=12)
    if faction=="elves" and index%5!=4:
        # Keep ranged damage and healing lines represented, including archers
        # using elemental attacks to get past physical immunities.
        order=pick("02110","21210","21101","20211","12010","02220","22021")
        p.update(first=tuple(map(int,order)),lines=sorted({int(j)+1 for j in order}),
                 lead_line=pick(1,2,3),forks=(1,1,pick(0,1),0,pick(0,1),1),
                 reserve=pick(12,13,14,15),wait=pick(6,10,14),refill=pick(8,16,21),
                 hands=1,guard=pick(0,14,16),medic=pick(8.7,10.6,14),relic=pick(11.2,15),
                 heal=pick(10,12,19),cure=pick(6,12,16),lesson=pick(1,3,4,5),
                 perma=pick(1,4,5),stock=True,region=pick(2,2,2,3),
                 late_region=pick(2,2,2,4),explore=0)
        if index%8==0:
            p.update(first=(0,2,2,2,0),forks=(1,1,0,0,0,1),lead_line=3,
                     lines=[1,3],reserve=15,wait=10,refill=21,guard=17,
                     medic=10.6,relic=11.2,lesson=3,perma=1,heal=19,cure=12,
                     region=2,late_region=2)
    if faction=="mountain_clans" and index%5!=4:
        # A giant uses two leadership points. Compare investments in
        # frontline training, two ranged schools and longer campaigns.
        order=pick("11221","21121","21121","11421","21141")
        p.update(first=tuple(map(int,order)),lines=sorted({int(j)+1 for j in order}),
                 lead_line=pick(2,3,3),forks=(0,0,1,1,pick(0,1,1),1),
                 reserve=pick(9,10,11,12,13,14),refill=pick(5,16,19,21),wait=pick(6,10,14),
                 perma=2 if order[0]=="2" else 0,lesson=pick(0,1,2,4,5),
                 medic=pick(8.7,10.6,11.3),relic=pick(9.7,11,11.2),
                 heal=pick(0,12),cure=pick(10,16),stock=True,explore=0,
                 region=pick(2,2,3,4),late_region=4,tail=pick((),(2,),(2,3)),
                 reserve_heal=True)
        if index%8==0:
            p.update(first=(1,1,2,2,1),forks=(0,0,1,1,0,1),lead_line=3,
                     lines=[2,3],reserve=10,wait=6,refill=21,guard=16,
                     medic=8.7,relic=9.7,lesson=1,perma=0,heal=12,cure=16,
                     region=2,late_region=4,tail=(2,))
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
    # Vary route length by changing how the goal head values intermediate
    # regions while the gate is open. All choices remain legal as before.
    priorities={0:12,1:10,2:8,3:6,4:4,5:p['medic'],6:p['relic'],7:-2,8:1}
    after={7:34}
    if p.get("explore"):
        after.update({2:39,7:26})
        if p["explore"]==2: after[3]=36
    # These are finite goal preferences. Actual availability (including the
    # capital threshold) is still computed by the same scenario for all sides.
    if p.get("region") is not None:
        priorities[p["region"]]=9
        after={p["late_region"]:(48 if p.get("tail") else 38),7:26}
        for j,region in enumerate(p.get("tail",())):
            after[region]=40-7*j
    tilt(1,[(1,priorities),
            (17,{7:p['refill']}),(18,{7:40}),(19,{8:22}),(20,after)])
    if p.get("stock"):
        tilt(2,[(2,{1:3,2:2,5:18,6:16,7:17,8:4}),
                (17,{0:7}),(18,{0:16}),(19,{8:9})])
    else:
        tilt(2,[(2,{1:3,2:2,5:9,6:4,7:3,8:4}),
                (17,{0:6}),(18,{0:p['shop']}),(19,{8:11})])
    tilt(3,[(3,{0:8,4:15,8:-9}), (19,{4:9,5:7}),(21,{5:17,7:18}),
            (22,{7:p['supply']}),(23,{7:19}),(25,{6:28}),(17,{1:p['heal']}),
            (18,{2:p['cure'],3:13}),(26,{3:3})])
    tilt(4,[(15+j,{j:15}) for j in range(6)]+[(29,{3:6,4:5,5:4}),(22,{1:4}),(25,{1:4})])
    if "perma" in p:
        tilt_slot=[(25,{p["perma"]:40*scale})]
        boost(w,4,tilt_slot,.94)
    tilt(5,[(15+j,{a:17}) for j,a in enumerate(p['first'])]+[(14,{1:19})])
    tilt(6,[(6,{0:6,1:4,2:3}),(18,{0:9,1:8})])
    tilt(7,[(7,{1:15,2:12,3:10,4:8})])
    tilt(8,[(0,{p['lesson']:15,5:1}),(14,{3:6,4:5})])
    if "forks" in p:
        costs={j:10+2*(j==p["lead_line"]) for j in p["lines"]}
        costs[0]=5
        tilt(9,[(0,costs)]+[(19+i,{6+arm:13}) for i,arm in enumerate(p["forks"])])
    else:
        tilt(9,[(0,{1:10,2:p['building'],0:5,5:-1}),
                (22,{3:19}),(19,{2:1.6}),(20,{2:1.5})])
    tilt(11,[(3,{1:15}),(9,{0:20})])
    tilt(12,[(j+15,{j:14*p['weight']}) for j in range(6)]+[(27,{6:-8,7:-10,8:-16}),
        (28,{6:8}),(22,{6:p['defend']})])
    tilt(13,[(5,{0:9,2:14,4:[1,6,12,16][p['hands']]}),(13,{4:-12})])
    tilt(14,[(6,{0:10}),(21,{1:6,2:6}),(20,{2:7}),(25,{1:14}),(26,{2:14}),(23,{0:8})])
    if p.get("reserve_heal"):
        target=p["perma"]
        boost(w,3,[(3,{3:-35*scale})],.92)
        tilt(4,[(15+j,{j:9}) for j in range(6)]+
             [(30,{target:34}),(25,{target:34}),(26,{target:34}),(27,{target:34}),
              (28,{3:25,4:20}),(29,{target:15,1:12}),(22,{1:4})])
        tilt(13,[(5,{3:17,2:14,0:7})])
        tilt(14,[(6,{0:22}),(20,{1:7,2:7}),(21,{1:5,2:5}),(23,{1:25,2:24})])
    tilt(15,[(7,{0:14,1:-5,2:8,3:6})])
    return w
